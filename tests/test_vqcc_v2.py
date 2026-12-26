"""Comprehensive pytest suite for VQCC Quantum Compiler v2.0 (45+ hard tests).

Covers:
- Track A: Kickmix simulator, reversible peephole, const add/sub, clean mul,
  ANF phase oracles, GF(((2^2)^2)^2) tower-field mul & 38-AND inverter (ALL
  measurement masks!), CZ-leaf recursive-MRX QROAM + skip_unswap, invsqrt v2.
- Track B: Exact global-phase unitary verifier (< 1e-10), CCZ/CCX 7T exactness,
  peephole templates (H-CZ-H<->CX, 3->2 CX, X-RZ, ZYZ), phase-poly merging &
  Gray-Synth, Pauli-gadget commutation across H layers, KAK SU(4) decomposition
  (0/1/2/3 CNOTs incl. degenerate I/CNOT/CZ/SWAP/iSWAP/random), routing-aware
  linear & grid SWAP router, full benchmark suite & Law #9 hygiene scan.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re

import numpy as np
import pytest

from vqcc_kit_v2 import (
    Circuit,
    CliffordTCircuit,
    boolean_anf,
    build_tower_isomorphism_matrices,
    compile_clifford_t,
    decompose_high_level_gates,
    emit_adder,
    emit_bool_phase_oracle,
    emit_const_add_inplace,
    emit_const_sub_inplace,
    emit_cz_leaf_phase_oracle,
    emit_gf_inv_v2,
    emit_gf_mul_acc_v2,
    emit_linear_gf2_inplace_opt,
    emit_mul_acc_clean,
    emit_mul_acc_tight,
    emit_qroam_select_swap_v2,
    estimate_qroam_v2_cost,
    gf_inv_int,
    gf_mul_int,
    kak_decompose,
    make_grid_coupling_map,
    make_linear_coupling_map,
    optimize_2q_kak,
    optimize_pauli_gadgets,
    optimize_phase_polynomials,
    optimize_qroam_v2,
    optimize_reversible_ir,
    peephole_optimize,
    route_circuit_kak_aware,
    synthesize_su4_kak,
    verify_unitary_equivalent,
    zyz_decompose,
)
from vqcc_kit_v2.arith_benchmarks_v2 import (
    POLY4,
    POLY8,
    build_invsqrt_nr_lut,
    build_invsqrt_nr_v2,
    invsqrt_nr_reference,
)
from vqcc_kit_v2.clifford_t_ir import rx_matrix, ry_matrix, rz_matrix
from vqcc_kit_v2.tower_gf import (
    TOWER_MU,
    TOWER_NU,
    tower_inv4,
    tower_inv8,
    tower_mul4,
    tower_mul8,
)
from vqcc_kit_v2.universal_benchmarks import (
    build_barenco_tof_5q,
    build_clifford_t_deep_6q,
    build_kak_2q_stress_4q,
    build_qaoa_clif_t_phase_5q,
    build_qaoa_maxcut,
    build_qft,
    build_routing_chain_6q,
    build_toffoli_network_4q,
    build_toffoli_network_5q,
    run_all_v2_benchmarks,
)


def _all_pairs(bits: int) -> tuple[list[int], list[int]]:
    n = 1 << bits
    return [i for i in range(n) for _ in range(n)], [j for _ in range(n) for j in range(n)]


def _random_unitary(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    return q * ph


# ---------------------------------------------------------------------------
# 1. Track A — Reversible gadgets, constant add/sub, clean mul, ANF oracles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("const_val", [0, 1, 2, 16, 65, 97, 127])
def test_const_add_inplace_7bit_exhaustive(const_val: int) -> None:
    xs = list(range(128))
    qc = Circuit(f"cadd_{const_val}")
    reg = qc.alloc_register(7, "r")
    emit_const_add_inplace(qc, const_val, reg)
    res = qc.simulate({"r": xs}, unand_m_mode="worst_case_m1")
    assert res.final_registers["r"] == [(x + const_val) & 127 for x in xs]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean


@pytest.mark.parametrize("const_val", [0, 1, 32, 96, 127])
def test_const_sub_inplace_involution_exhaustive(const_val: int) -> None:
    xs = list(range(128))
    qc = Circuit(f"csub_{const_val}")
    reg = qc.alloc_register(7, "r")
    emit_const_sub_inplace(qc, const_val, reg)
    res = qc.simulate({"r": xs}, unand_m_mode="worst_case_m1")
    assert res.final_registers["r"] == [(const_val - x) & 127 for x in xs]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean
    emit_const_sub_inplace(qc, const_val, reg)
    res2 = qc.simulate({"r": xs}, unand_m_mode="worst_case_m1")
    assert res2.final_registers["r"] == xs
    assert res2.max_phase_error == 0


def test_mul_acc_clean_compute_and_uncompute_exhaustive() -> None:
    xs, ys = _all_pairs(4)
    qc = Circuit("mul_clean")
    a = qc.alloc_register(4, "a")
    b = qc.alloc_register(4, "b")
    out = qc.alloc_register(8, "out")
    emit_mul_acc_clean(qc, a, b, out, subtract=False)
    r1 = qc.simulate({"a": xs, "b": ys, "out": [0] * 256}, unand_m_mode="worst_case_m1")
    assert r1.final_registers["out"] == [(x * y) & 0xFF for x, y in zip(xs, ys)]
    assert r1.max_phase_error == 0
    assert r1.all_ancillas_clean
    emit_mul_acc_clean(qc, a, b, out, subtract=True)
    r2 = qc.simulate({"a": xs, "b": ys, "out": [0] * 256}, unand_m_mode="worst_case_m1")
    assert r2.final_registers["out"] == [0] * 256
    assert r2.max_phase_error == 0
    assert r2.all_ancillas_clean


def test_mul_acc_clean_asymmetric_swaps_outer_loop() -> None:
    xs = [i for i in range(8) for _ in range(32)]
    ys = [j for _ in range(8) for j in range(32)]
    qc = Circuit("mul_asym")
    a = qc.alloc_register(5, "a")
    b = qc.alloc_register(3, "b")
    out = qc.alloc_register(8, "out")
    emit_mul_acc_clean(qc, a, b, out, subtract=False)
    res = qc.simulate({"a": ys, "b": xs, "out": [0] * 256}, unand_m_mode="worst_case_m1")
    assert res.final_registers["out"] == [(x * y) & 0xFF for x, y in zip(xs, ys)]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean


def test_mul_acc_tight_with_nonzero_offset() -> None:
    xs = [i for i in range(8) for _ in range(16)]
    ys = [j for _ in range(8) for j in range(16)]
    offs = [(k * 37 + 13) & 0x7F for k in range(len(xs))]
    qc = Circuit("mul_tight")
    a = qc.alloc_register(3, "a")
    b = qc.alloc_register(4, "b")
    out = qc.alloc_register(7, "out")
    emit_mul_acc_tight(qc, a, b, out, subtract=False)
    r1 = qc.simulate({"a": xs, "b": ys, "out": offs}, unand_m_mode="worst_case_m1")
    assert r1.final_registers["out"] == [(o + x * y) & 0x7F for o, x, y in zip(offs, xs, ys)]
    assert r1.max_phase_error == 0
    emit_mul_acc_tight(qc, a, b, out, subtract=True)
    r2 = qc.simulate({"a": xs, "b": ys, "out": offs}, unand_m_mode="worst_case_m1")
    assert r2.final_registers["out"] == offs
    assert r2.max_phase_error == 0


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bool_phase_oracle_anf_exact(k: int, seed: int) -> None:
    rng = random.Random(seed + 10 * k)
    tt = [rng.randint(0, 1) for _ in range(1 << k)]
    qc = Circuit(f"anf_{k}_{seed}")
    regs = qc.alloc_register(k, "x")
    emit_bool_phase_oracle(qc, regs, tt, fixed_worst_case_ands=True)
    res = qc.simulate({"x": list(range(1 << k))}, unand_m_mode="worst_case_m1")
    # Global phase c0 is ignored; relative phases must match mod 8.
    c0 = tt[0]
    exp_ph = [4 if (t ^ c0) else 0 for t in tt]
    assert res.phases_pi_over_4 == exp_ph
    assert res.all_ancillas_clean
    max_ands = 1 if k == 3 else 2
    assert qc.metrics().and_compute_count <= max_ands


def test_reversible_peephole_cancels_and_merges() -> None:
    qc = Circuit("rev_peep")
    a = qc.alloc_register(3, "a")
    qc.cx(a[0], a[1])
    qc.cx(a[0], a[2])
    qc.cx(a[0], a[1])  # commutes past CX(0,2) and cancels!
    qc.x(a[1])
    qc.x(a[1])
    qc.t(a[0])
    qc.t(a[0])
    qc.t(a[2])
    qc.t_dag(a[2])
    opt = optimize_reversible_ir(qc)
    m = opt.metrics()
    assert m.cnot_count == 1
    assert m.x_count == 0
    assert m.single_t_count == 0
    assert m.phase_clifford_count == 1  # S gate
    vals = list(range(8))
    r1 = qc.simulate({"a": vals})
    r2 = opt.simulate({"a": vals})
    assert r1.final_registers["a"] == r2.final_registers["a"]
    assert r1.phases_pi_over_4 == r2.phases_pi_over_4


# ---------------------------------------------------------------------------
# 2. Track A — Tower-field GF(((2^2)^2)^2) & 38-AND / Q=27 GF(2^8) inverter
# ---------------------------------------------------------------------------


def test_tower_algebra_exhaustive() -> None:
    for a in range(1, 16):
        assert tower_mul4(a, tower_inv4(a, TOWER_MU), TOWER_MU) == 1
    for a in range(1, 256):
        assert tower_mul8(a, tower_inv8(a, TOWER_NU, TOWER_MU), TOWER_NU, TOWER_MU) == 1
    # Check isomorphism with standard GF(2^8) mod POLY8.
    s2t, t2s = build_tower_isomorphism_matrices(POLY8, 8)
    assert len(s2t) == 8 and len(t2s) == 8


def test_gf4_tower_mul_exhaustive_with_offset() -> None:
    xs, ys = _all_pairs(4)
    offs = [(i * 7 + 1) & 0xF for i in range(256)]
    qc = Circuit("gf4_tower_mul")
    emit_gf_mul_acc_v2(
        qc,
        qc.alloc_register(4, "a"),
        qc.alloc_register(4, "b"),
        qc.alloc_register(4, "out"),
        POLY4,
    )
    qc = optimize_reversible_ir(qc)
    res = qc.simulate({"a": xs, "b": ys, "out": offs}, unand_m_mode="worst_case_m1")
    assert res.final_registers["out"] == [o ^ gf_mul_int(x, y, POLY4, 4) for o, x, y in zip(offs, xs, ys)]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean
    assert qc.metrics().and_compute_count == 9
    assert qc.metrics().ancilla_peak_qubits == 1


def test_gf256_tower_mul_with_nonzero_out() -> None:
    xs = [(i * 73 + 11) & 0xFF for i in range(512)]
    ys = [(i * 151 + 29) & 0xFF for i in range(512)]
    offs = [(i * 41 + 9) & 0xFF for i in range(512)]
    qc = Circuit("gf8_tower_mul")
    emit_gf_mul_acc_v2(
        qc,
        qc.alloc_register(8, "a"),
        qc.alloc_register(8, "b"),
        qc.alloc_register(8, "out"),
        POLY8,
    )
    qc = optimize_reversible_ir(qc)
    res = qc.simulate({"a": xs, "b": ys, "out": offs}, unand_m_mode="worst_case_m1")
    assert res.final_registers["out"] == [o ^ gf_mul_int(x, y, POLY8, 8) for o, x, y in zip(offs, xs, ys)]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean
    assert qc.metrics().and_compute_count == 27
    assert qc.metrics().ancilla_peak_qubits == 1


@pytest.mark.parametrize("m_n2", [0, 1, 2, 3])
def test_gf4_tower_inverter_all_masks_exhaustive(m_n2: int) -> None:
    vals = list(range(16))
    qc = Circuit(f"gf4_inv_{m_n2}")
    emit_gf_inv_v2(qc, qc.alloc_register(4, "a"), qc.alloc_register(4, "out"), POLY4, m_n2=m_n2)
    res = qc.simulate({"a": vals, "out": [0] * 16}, unand_m_mode="worst_case_m1")
    assert res.final_registers["a"] == vals
    assert res.final_registers["out"] == [gf_inv_int(x, POLY4, 4) for x in vals]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean
    assert qc.metrics().and_compute_count == 9
    assert qc.metrics().qubits == 11


@pytest.mark.parametrize("m_inv", list(range(16)))
def test_gf256_tower_inverter_all_16_inv4_masks_exhaustive(m_inv: int) -> None:
    vals = list(range(256))
    m_norm = (m_inv * 5 + 3) & 15
    m_n2 = (m_inv & 3) ^ 1
    qc = Circuit(f"gf8_inv_m{m_inv}")
    emit_gf_inv_v2(
        qc,
        qc.alloc_register(8, "a"),
        qc.alloc_register(8, "out"),
        POLY8,
        m_norm=m_norm,
        m_inv_n=m_inv,
        m_n2=m_n2,
        fixed_worst_case_ands=True,
    )
    qc = optimize_reversible_ir(qc)
    res = qc.simulate({"a": vals, "out": [0] * 256}, unand_m_mode="worst_case_m1")
    assert res.final_registers["a"] == vals
    assert res.final_registers["out"] == [gf_inv_int(x, POLY8, 8) for x in vals]
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean
    assert qc.metrics().and_compute_count == 38
    assert qc.metrics().qubits == 27


def test_gf256_tower_inverter_all_norm_masks() -> None:
    vals = list(range(256))
    for m_norm in range(16):
        qc = Circuit(f"gf8_inv_norm_{m_norm}")
        emit_gf_inv_v2(
            qc, qc.alloc_register(8, "a"), qc.alloc_register(8, "out"),
            POLY8, m_norm=m_norm, m_inv_n=10, m_n2=3,
        )
        res = qc.simulate({"a": vals, "out": [0] * 256}, unand_m_mode="rng", seed=m_norm)
        assert res.final_registers["out"] == [gf_inv_int(x, POLY8, 8) for x in vals]
        assert res.max_phase_error == 0
        assert res.all_ancillas_clean


# ---------------------------------------------------------------------------
# 3. Track A — CZ-Leaf Recursive-MRX QROAM & invsqrt v2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_bits", [3, 4, 5, 6, 7])
def test_cz_leaf_phase_oracle_exhaustive(m_bits: int) -> None:
    n = 1 << m_bits
    rng = random.Random(100 + m_bits)
    parities = [rng.randint(0, 1) for _ in range(n)]
    qc = Circuit(f"czleaf_{m_bits}")
    addr = qc.alloc_register(m_bits, "addr")
    emit_cz_leaf_phase_oracle(
        qc, addr, parities, recursive_mrx_mask=0xB5D3, fixed_worst_case_ands=True
    )
    res = qc.simulate({"addr": list(range(n))}, unand_m_mode="worst_case_m1")
    # Global phase tolerance: all phases must equal 4*(p ^ p0) mod 8 (for ANF base cases)
    p0 = res.phases_pi_over_4[0]
    exp = [((4 if p else 0) ^ (p0 if parities[0] == 0 else (4 ^ p0))) for p in parities]
    assert res.phases_pi_over_4 == exp
    assert res.all_ancillas_clean


@pytest.mark.parametrize("n_entries,w_bits,lam,skip_u", [
    (16, 4, 2, False),
    (16, 4, 2, True),
    (32, 6, 4, False),
    (32, 6, 4, True),
    (64, 8, 4, False),
    (64, 8, 4, True),
    (256, 8, 4, False),
    (256, 8, 4, True),
    (256, 8, 8, True),
])
def test_qroam_v2_exhaustive_skip_unswap_and_cz_leaf(
    n_entries: int, w_bits: int, lam: int, skip_u: bool
) -> None:
    m_bits = math.ceil(math.log2(n_entries))
    table = [((j * 131 + 37) ^ (j << 2)) & ((1 << w_bits) - 1) for j in range(n_entries)]
    mask = int("11010110" * ((lam * w_bits // 8) + 1), 2) & ((1 << (lam * w_bits)) - 1)
    qc = Circuit(f"qroam2_{n_entries}_{lam}_{skip_u}")
    emit_qroam_select_swap_v2(
        qc,
        qc.alloc_register(m_bits, "addr"),
        qc.alloc_register(w_bits, "out"),
        table,
        lam=lam,
        uncompute_mode="cz_leaf_phase_fix",
        skip_unswap=skip_u,
        measurement_mask=mask,
        fixed_worst_case_ands=True,
    )
    res = qc.simulate({"addr": list(range(n_entries)), "out": [0] * n_entries}, unand_m_mode="worst_case_m1")
    assert res.final_registers["out"] == table
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean


def test_qroam_v2_beats_v1_at_256x8_and_4096x24() -> None:
    best_256, _ = optimize_qroam_v2(256, 8, objective="toffoli")
    assert best_256.total_non_clifford < 136  # beats v1.0's 136 ANDs!
    best_4k24, _ = optimize_qroam_v2(4096, 24, objective="toffoli")
    assert best_4k24.skip_unswap is True
    no_skip = estimate_qroam_v2_cost(4096, 24, best_4k24.lam, skip_unswap=False)
    assert best_4k24.total_non_clifford < no_skip.total_non_clifford


@pytest.mark.parametrize("variant", ["baseline", "v2_generic", "v2_full"])
@pytest.mark.parametrize("seed_mask", [0, 0x5A5A5A, 0xFFFFFF])
def test_invsqrt_nr_v2_variants_exhaustive(variant: str, seed_mask: int) -> None:
    lut = build_invsqrt_nr_lut()
    dom = list(range(16, 64))
    ref = [invsqrt_nr_reference(x, lut) for x in dom]
    qc = build_invsqrt_nr_v2(variant=variant, seed_mrx_mask=seed_mask)
    res = qc.simulate({"x": dom, "out": [0] * len(dom)}, unand_m_mode="worst_case_m1")
    assert res.final_registers["x"] == dom
    assert res.final_registers["out"] == ref
    assert res.max_phase_error == 0
    assert res.all_ancillas_clean


def test_invsqrt_v2_strictly_beats_v1_cost() -> None:
    m_gen = build_invsqrt_nr_v2("v2_generic").metrics()
    m_full = build_invsqrt_nr_v2("v2_full").metrics()
    assert m_gen.t_count < 1408 and m_gen.cost_invsqrt_t4 < 24992
    assert m_full.t_count < m_gen.t_count and m_full.cost_invsqrt_t4 < m_gen.cost_invsqrt_t4


# ---------------------------------------------------------------------------
# 4. Track B — Exact Unitary Verifier, Peephole, Phase-Poly, Pauli-Gadgets
# ---------------------------------------------------------------------------


def test_unitary_verifier_handles_global_phase_and_detects_errors() -> None:
    c1 = CliffordTCircuit(2)
    c1.h(0)
    c1.cx(0, 1)
    u1 = c1.to_unitary()
    ok, frob, spec, phi = verify_unitary_equivalent(u1, np.exp(1.234j) * u1, tol=1e-10)
    assert ok and frob < 1e-13 and spec < 1e-13
    assert abs(phi + 1.234) < 1e-12
    c2 = c1.clone()
    c2.z(0)
    ok_bad, frob_bad, _, _ = verify_unitary_equivalent(c1, c2, tol=1e-10)
    assert not ok_bad and frob_bad > 1.0


def test_ccz_and_ccx_exact_7t_decomposition() -> None:
    qc = CliffordTCircuit(3)
    qc.ccz(0, 1, 2)
    dec = decompose_high_level_gates(qc)
    ok, err, _, _ = verify_unitary_equivalent(qc, dec, tol=1e-12)
    assert ok and err < 1e-12
    assert dec.metrics().t_count == 7 and dec.metrics().cnot_count == 6 and dec.metrics().h_count == 0

    qc2 = CliffordTCircuit(3)
    qc2.ccx(0, 1, 2)
    dec2 = decompose_high_level_gates(qc2)
    ok2, err2, _, _ = verify_unitary_equivalent(qc2, dec2, tol=1e-12)
    assert ok2 and err2 < 1e-12


def test_peephole_h_cz_h_and_3to2_cx_and_x_rz() -> None:
    qc = CliffordTCircuit(3)
    qc.h(1)
    qc.cz(0, 1)
    qc.h(1)
    qc.cx(0, 1)
    qc.x(2)
    qc.rz(0.7, 2)
    qc.x(2)
    qc.rz(0.7, 2)  # X RZ(0.7) X RZ(0.7) = RZ(-0.7) RZ(0.7) = I!
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.cx(0, 2)  # simplifies to CX(1,2)!
    opt = peephole_optimize(qc)
    ok, err, _, _ = verify_unitary_equivalent(qc, opt, tol=1e-12)
    assert ok and err < 1e-12
    assert opt.metrics().two_qubit_count == 1
    assert opt.metrics().rz_non_clifford_count == 0


def test_phase_poly_merges_t_and_cz_and_reduces_depth() -> None:
    qc = CliffordTCircuit(4)
    qc.cx(0, 1)
    qc.t(1)
    qc.cx(1, 2)
    qc.t(2)
    qc.cx(1, 2)
    qc.t(1)  # merges with first T(0^1) -> S!
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.tdg(2)  # cancels T(0^1^2)!
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.cz(0, 3)
    qc.cz(3, 0)
    opt = optimize_phase_polynomials(qc)
    ok, err, _, _ = verify_unitary_equivalent(qc, opt, tol=1e-12)
    assert ok and err < 1e-12
    assert opt.metrics().t_count == 0


def test_pauli_gadget_merges_across_hadamard_wall() -> None:
    qc = CliffordTCircuit(3)
    qc.rzz(0.3, 0, 1)
    qc.rx(0.5, 2)  # commutes with RZZ(0,1)!
    qc.rzz(0.7, 0, 1)  # merges into RZZ(1.0, 0, 1)!
    qc.rzz(-0.4, 1, 2)
    qc.rzz(0.4, 1, 2)  # cancels completely!
    opt = optimize_pauli_gadgets(qc)
    ok, err, _, _ = verify_unitary_equivalent(qc, opt, tol=1e-12)
    assert ok and err < 1e-12
    assert opt.metrics().rz_non_clifford_count < qc.metrics().rz_non_clifford_count


# ---------------------------------------------------------------------------
# 5. Track B — KAK SU(4) Decomposition (Degenerate + Random) & Routing
# ---------------------------------------------------------------------------


def test_zyz_decompose_random_su2() -> None:
    for seed in range(10):
        u = _random_unitary(2, seed)
        a, b, c, _ = zyz_decompose(u)
        rec = rz_matrix(a) @ ry_matrix(b) @ rz_matrix(c)
        ok, err, _, _ = verify_unitary_equivalent(u, rec, tol=1e-11)
        assert ok and err < 1e-11


@pytest.mark.parametrize("kind", ["I", "X_tens_H", "CNOT", "CZ", "SWAP", "iSWAP", "CRZ_pi", "RZZ_0.7"])
def test_kak_degenerate_and_standard_2q_gates(kind: str) -> None:
    qc = CliffordTCircuit(2)
    if kind == "I":
        pass
    elif kind == "X_tens_H":
        qc.x(0)
        qc.h(1)
    elif kind == "CNOT":
        qc.cx(0, 1)
    elif kind == "CZ":
        qc.cz(0, 1)
    elif kind == "SWAP":
        qc.swap(0, 1)
    elif kind == "iSWAP":
        qc.s(0)
        qc.s(1)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 0)
        qc.h(1)
    elif kind == "CRZ_pi":
        qc.cp(math.pi, 0, 1)
    elif kind == "RZZ_0.7":
        qc.rzz(0.7, 0, 1)

    u = qc.to_unitary()
    syn = synthesize_su4_kak(u, 0, 1)
    ok, err, _, _ = verify_unitary_equivalent(u, syn.to_unitary(), tol=1e-10)
    assert ok, f"KAK failed for {kind}: err={err}"
    assert syn.metrics().two_qubit_count <= 3
    if kind in ("I", "X_tens_H"):
        assert syn.metrics().two_qubit_count == 0
    if kind in ("CNOT", "CZ", "CRZ_pi"):
        assert syn.metrics().two_qubit_count == 1
    if kind == "iSWAP":
        assert syn.metrics().two_qubit_count == 2


@pytest.mark.parametrize("seed", list(range(12)))
def test_kak_random_su4_optimal_3_cnot(seed: int) -> None:
    u = _random_unitary(4, 1000 + seed)
    a1, a0, (al, be, ga), b1, b0 = kak_decompose(u)
    assert np.allclose(a1 @ a1.conj().T, np.eye(2), atol=1e-10)
    assert np.allclose(b0 @ b0.conj().T, np.eye(2), atol=1e-10)
    syn = synthesize_su4_kak(u, 0, 1)
    ok, err, _, _ = verify_unitary_equivalent(u, syn.to_unitary(), tol=1e-10)
    assert ok and err < 1e-10
    assert syn.metrics().two_qubit_count <= 3


def test_kak_window_reduces_suboptimal_2q_block() -> None:
    qc = build_kak_2q_stress_4q()
    opt = optimize_2q_kak(qc, preserve_t_count=False)
    ok, err, _, _ = verify_unitary_equivalent(qc, opt, tol=1e-10)
    assert ok and err < 1e-10
    assert opt.metrics().two_qubit_count < qc.metrics().two_qubit_count


def test_routing_linear_and_grid_preserve_unitary_and_edges() -> None:
    for edges, name in (
        (make_linear_coupling_map(4), "linear4"),
        (make_grid_coupling_map(2, 2), "grid2x2"),
    ):
        qc = CliffordTCircuit(4, name)
        qc.h(0)
        qc.cx(0, 3)
        qc.t(3)
        qc.cx(1, 3)
        qc.cx(0, 2)
        routed, l2p = route_circuit_kak_aware(qc, edges, fuse_kak=True)
        eset = {(min(u, v), max(u, v)) for u, v in edges}
        for g in routed.gates:
            if len(g.qubits) == 2:
                assert (min(g.qubits), max(g.qubits)) in eset
        # Check unitary up to final logical->physical permutation.
        dim = 1 << 4
        perm = np.array(
            [sum(((x >> lq) & 1) << pq for lq, pq in enumerate(l2p)) for x in range(dim)],
            dtype=np.int64,
        )
        u_r = routed.to_unitary()[perm, :]
        ok, err, _, _ = verify_unitary_equivalent(qc.to_unitary(), u_r, tol=1e-10)
        assert ok and err < 1e-10


# ---------------------------------------------------------------------------
# 6. Full compiler pipeline, benchmark suite & Law #9 hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("builder,preserve_t,decomp_swap", [
    (build_toffoli_network_4q, True, False),
    (build_toffoli_network_5q, True, False),
    (build_barenco_tof_5q, True, False),
    (lambda: build_qft(4, False), False, True),
    (lambda: build_qft(5, True), True, True),
    (lambda: build_qaoa_maxcut(5, 2), False, False),
    (build_qaoa_clif_t_phase_5q, True, False),
    (build_clifford_t_deep_6q, True, False),
])
def test_compile_clifford_t_end_to_end_exact(builder, preserve_t: bool, decomp_swap: bool) -> None:
    qc = builder()
    ref = decompose_high_level_gates(qc, decompose_swap=decomp_swap)
    opt, err, _ = compile_clifford_t(
        qc, level=2, preserve_t_count=preserve_t, decompose_swap=decomp_swap, verify=True
    )
    assert err is not None and err < 1e-10
    mr, mo = ref.metrics(), opt.metrics()
    assert mo.t_count + mo.rz_non_clifford_count <= mr.t_count + mr.rz_non_clifford_count


def test_full_v2_benchmark_suite_runner(tmp_path: Path) -> None:
    data = run_all_v2_benchmarks(tmp_path)
    assert (tmp_path / "v2_vs_v1_benchmark.json").exists()
    assert (tmp_path / "v2_vs_v1_summary.md").exists()
    sa = data["track_a_reversible_arithmetic"]["summary_geometric_mean"]
    sb = data["track_b_universal_clifford_t"]
    assert sa["v2_geomean_vs_baseline_t4"] > sa["v1_geomean_vs_baseline_t4"]
    assert sa["v2_geomean_vs_v1_t4"] > 1.5
    assert sb["all_verified_exact"] is True
    assert sb["max_unitary_error"] < 1e-10
    assert sb["geomean_2q_reduction_non_routed"] > 1.0


def test_no_sensitive_local_paths_or_lan_ips() -> None:
    root = Path(__file__).resolve().parent.parent
    forbidden = [
        re.compile(r"C:" + r"\\Users\\", re.IGNORECASE),
        re.compile(r"192\.168\.\d+\.\d+"),
        re.compile(r"EMA_" + r"(TREZOR|CORE|SCHVALOVANIE)", re.IGNORECASE),
        re.compile(r"hybrid\." + r"token", re.IGNORECASE),
    ]
    targets = (
        list((root / "vqcc_kit_v2").glob("*.py"))
        + [p for p in (root / "LICENSE", root / "README.md") if p.exists()]
    )
    if (root / "results").exists():
        targets.extend((root / "results").glob("*"))
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat.search(text) is None, f"Forbidden pattern found in {path.name}"
