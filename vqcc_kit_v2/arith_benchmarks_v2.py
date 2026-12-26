"""Track A head-to-head benchmarks: Standard Baseline vs v1.0 vs VQCC v2.0.

All verified entries run bit-for-bit in `reversible_sim.Circuit.simulate` with
`unand_m_mode="worst_case_m1"`, asserting zero output errors, zero phase errors,
and 100% clean `|0>` ancillas.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

from .gidney_gadgets_v2 import (
    emit_adder,
    emit_bool_phase_oracle,
    emit_const_sub_inplace,
    emit_mul_acc,
    emit_mul_acc_clean,
    emit_mul_acc_tight,
    emit_square_acc,
    emit_subtractor,
)
from .qrom_windowed_v2 import (
    emit_naive_qrom,
    emit_qroam_select_swap_v2,
    emit_unary_qrom,
    optimize_qroam_v2,
)
from .reversible_sim import (
    Circuit,
    dfthcsos_lambda_eff,
    dqi_penalty_r,
    optimize_reversible_ir,
)
from .tower_gf import (
    emit_gf_inv_v2,
    emit_gf_mul_acc_v2,
    gf_inv_int,
    gf_mul_int,
)

POLY4 = 0b10011
POLY8 = 0b100011101

# Exact published v1.0 verified metrics (for apples-to-apples head-to-head reporting).
V1_BASELINE_SNAPSHOT = {
    "invsqrt_nr": {
        "qubits": 64,
        "ccx_count": 800,
        "cnot_count": 790,
        "t_count": 5600,
        "cost_invsqrt_t4": 89600.0,
        "cost_invsqrt_raw_toff": 51200,
    },
    "invsqrt_v1_gidney": {
        "qubits": 71,
        "and_compute_count": 352,
        "cnot_count": 966,
        "t_count": 1408,
        "cost_invsqrt_t4": 24992.0,
        "cost_invsqrt_raw_toff": 24992,
        "cost_ratio_t4_vs_baseline": 3.5851,
        "cost_ratio_raw_vs_baseline": 2.0487,
    },
    "dqi_gf256_inv_baseline": {
        "qubits": 48,
        "ccx_count": 448,
        "cnot_count": 1654,
        "t_count": 3136,
        "cost_dqi_unit_r_t4": 1806336.0,
        "cost_dqi_unit_r_raw_toff": 1032192,
    },
    "dqi_gf256_inv_v1": {
        "qubits": 49,
        "and_compute_count": 189,
        "cnot_count": 2291,
        "t_count": 756,
        "cost_dqi_unit_r_t4": 453789.0,
        "cost_dqi_unit_r_raw_toff": 453789,
        "cost_ratio_t4_vs_baseline": 3.9806,
        "cost_ratio_raw_vs_baseline": 2.2746,
    },
    "dqi_gf256_mul_v1": {
        "qubits": 25,
        "and_compute_count": 27,
        "cnot_count": 259,
        "t_count": 108,
        "cost_dqi_unit_r_t4": 16875.0,
    },
    "dfthcsos_64x8_naive": {
        "qubits": 19,
        "ccx_count": 1152,
        "cnot_count": 235,
        "t_count": 8064,
        "cost_dfthcsos_unit_lam_t4": 38304.0,
        "cost_dfthcsos_unit_lam_raw_toff": 21888,
    },
    "dfthcsos_64x8_v1_headline_qroam_lam4": {
        "qubits": 51,
        "and_compute_count": 72,
        "cnot_count": 433,
        "t_count": 288,
        "cost_dfthcsos_unit_lam_t4": 3672.0,
        "cost_dfthcsos_unit_lam_raw_toff": 3672,
        "cost_ratio_t4_vs_baseline": 10.4314,
        "cost_ratio_raw_vs_baseline": 5.9608,
    },
    "dfthcsos_64x8_v1_unary": {
        "qubits": 19,
        "and_compute_count": 62,
        "cnot_count": 297,
        "t_count": 248,
        "cost_dfthcsos_unit_lam_t4": 1178.0,
        "cost_ratio_t4_vs_baseline": 32.5161,
    },
    "dfthcsos_256x8_v1_qroam_lam4": {
        "qubits": 58,
        "and_compute_count": 136,
        "cnot_count": 1332,
        "t_count": 544,
        "cost_dfthcsos_unit_lam_t4": 7888.0,
    },
    "geomean_v1_t4": 5.2999,
    "geomean_v1_raw": 3.0285,
}


# ---------------------------------------------------------------------------
# invsqrt Q2.4 Newton-Raphson circuits (baseline, v2_generic, v2_full)
# ---------------------------------------------------------------------------


def build_invsqrt_nr_lut() -> List[int]:
    table = [0] * 8
    for bucket in range(2, 8):
        x_lo = bucket * 8 / 16.0
        x_hi = (bucket + 1) * 8 / 16.0
        x_mid = 0.5 * (x_lo + x_hi)
        y0_real = 1.0 / math.sqrt(x_mid)
        table[bucket] = min(15, max(1, round(y0_real * 16)))
    return table


def invsqrt_nr_reference(x_int: int, lut: Sequence[int]) -> int:
    y0 = lut[(x_int >> 3) & 7]
    y0_sq = (y0 * y0) & 0xFF
    xy2_full = (x_int * y0_sq) & 0x3FFF
    xy2_q25 = (xy2_full >> 7) & 0x7F
    three_minus = (96 - xy2_q25) & 0x7F
    return (y0 * three_minus) & 0x7FF


def build_invsqrt_nr_v2(
    variant: str = "v2_full",
    seed_mrx_mask: int = 0x5A5A5A,
    fixed_worst_case_ands: bool = True,
) -> Circuit:
    """Build verified Q2.4 Newton-Raphson `1/sqrt(x)` circuit.

    Variants:
    - `"baseline"`: standard 7T CCX + Cuccaro adder + naive LUT.
    - `"v2_generic"`: fused `(y0, y0_sq)` 3-bit seed LUT + MRX 3-bit uncompute +
      clean-target tight-width multiply + in-place constant-subtractor `96 - z`
      (no `three_minus` register!) + reversible peephole pass.
    - `"v2_full"`: adds textbook piecewise-linear Taylor/Chebyshev seed hoisting
      `base(x_hi) = 8 * x_hi * y0_sq(x_hi)` into the same 3-bit bucket LUT
      (`x = 8*x_hi + x_lo`), cutting `xy2_full` multiplications in half!
    """
    lut = build_invsqrt_nr_lut()
    if variant == "baseline":
        qc = Circuit("invsqrt_nr_baseline")
        x = qc.alloc_register(6, "x")
        out = qc.alloc_register(11, "out")
        y0 = qc.alloc_clean_ancillas(4)
        y0_sq = qc.alloc_clean_ancillas(8)
        xy2_full = qc.alloc_clean_ancillas(14)
        three_minus = qc.alloc_clean_ancillas(7)
        emit_naive_qrom(qc, x[3:6], y0, lut, mode="standard")
        emit_mul_acc(qc, y0, y0, y0_sq, mode="standard")
        emit_mul_acc(qc, x, y0_sq, xy2_full, mode="standard")
        qc.x(three_minus[5])
        qc.x(three_minus[6])
        emit_subtractor(qc, xy2_full[7:14], three_minus, mode="cuccaro")
        emit_mul_acc(qc, y0, three_minus, out, mode="standard")
        emit_adder(qc, xy2_full[7:14], three_minus, mode="cuccaro")
        qc.x(three_minus[6])
        qc.x(three_minus[5])
        for bit in xy2_full:
            qc.x(bit)
        emit_mul_acc(qc, x, y0_sq, xy2_full, mode="standard")
        for bit in xy2_full:
            qc.x(bit)
        for bit in y0_sq:
            qc.x(bit)
        emit_mul_acc(qc, y0, y0, y0_sq, mode="standard")
        for bit in y0_sq:
            qc.x(bit)
        emit_naive_qrom(qc, x[3:6], y0, lut, mode="standard")
        qc.free_clean_ancillas(three_minus)
        qc.free_clean_ancillas(xy2_full)
        qc.free_clean_ancillas(y0_sq)
        qc.free_clean_ancillas(y0)
        return qc

    if variant == "v2_generic":
        qc = Circuit("invsqrt_nr_v2_generic")
        x = qc.alloc_register(6, "x")
        out = qc.alloc_register(11, "out")
        y0 = qc.alloc_clean_ancillas(4)
        y0_sq = qc.alloc_clean_ancillas(8)
        xy2_full = qc.alloc_clean_ancillas(14)

        # Fused 12-bit seed LUT: x_hi -> (y0, y0_sq) at 0 extra ANDs!
        fused_table = [lut[b] | ((lut[b] * lut[b]) << 4) for b in range(8)]
        emit_unary_qrom(qc, x[3:6], y0 + y0_sq, fused_table, mode="gidney")
        # Clean-target tight-width multiply: x * y0_sq -> xy2_full
        emit_mul_acc_clean(qc, x, y0_sq, xy2_full, subtract=False)
        # In-place constant subtractor: xy2_full[7:14] <- (96 - xy2_q25) mod 128
        emit_const_sub_inplace(qc, 96, xy2_full[7:14])
        # Clean-target tight-width multiply: y0 * three_minus -> out
        emit_mul_acc_clean(qc, y0, xy2_full[7:14], out, subtract=False)
        # Undo in-place constant subtractor (involution!)
        emit_const_sub_inplace(qc, 96, xy2_full[7:14])
        # Uncompute xy2_full back to |0>
        emit_mul_acc_clean(qc, x, y0_sq, xy2_full, subtract=True)
        # MRX uncompute (y0, y0_sq) using 3-bit ANF phase oracle (<= 1 AND!)
        seed_qs = y0 + y0_sq
        for i, q in enumerate(seed_qs):
            qc.mrx_fixed_phase(q, (seed_mrx_mask >> i) & 1)
        tt = [
            (fused_table[b] & seed_mrx_mask).bit_count() & 1 for b in range(8)
        ]
        emit_bool_phase_oracle(
            qc, x[3:6], tt, fixed_worst_case_ands=fixed_worst_case_ands
        )
        qc.free_clean_ancillas(xy2_full)
        qc.free_clean_ancillas(y0_sq)
        qc.free_clean_ancillas(y0)
        return optimize_reversible_ir(qc)

    if variant == "v2_full":
        qc = Circuit("invsqrt_nr_v2_full")
        x = qc.alloc_register(6, "x")
        out = qc.alloc_register(11, "out")
        y0 = qc.alloc_clean_ancillas(4)
        y0_sq = qc.alloc_clean_ancillas(8)
        xy2_full = qc.alloc_clean_ancillas(14)

        # Piecewise-linear hoisting: x * y0_sq = (8 * x_hi * y0_sq) + x_lo * y0_sq.
        # Store (y0, y0_sq, base_shifted) in ONE 3-bit Unary QROM (no extra ANDs!).
        fused_table = [
            lut[b]
            | ((lut[b] * lut[b]) << 4)
            | (((b * lut[b] * lut[b]) & 0x7FF) << 12)
            for b in range(8)
        ]
        seed_qs = y0 + y0_sq + xy2_full[3:14]
        emit_unary_qrom(qc, x[3:6], seed_qs, fused_table, mode="gidney")
        # Add only 3-bit x_lo * 8-bit y0_sq into xy2_full (halves partial products!).
        emit_mul_acc_tight(qc, x[0:3], y0_sq, xy2_full, subtract=False)
        # In-place constant subtractor: xy2_full[7:14] <- (96 - xy2_q25) mod 128
        emit_const_sub_inplace(qc, 96, xy2_full[7:14])
        # Clean-target tight-width multiply: y0 * three_minus -> out
        emit_mul_acc_clean(qc, y0, xy2_full[7:14], out, subtract=False)
        # Undo in-place constant subtractor & 3-bit x_lo multiply
        emit_const_sub_inplace(qc, 96, xy2_full[7:14])
        emit_mul_acc_tight(qc, x[0:3], y0_sq, xy2_full, subtract=True)
        # MRX uncompute (y0, y0_sq, base_shifted) using 3-bit ANF oracle (<= 1 AND!)
        for i, q in enumerate(seed_qs):
            qc.mrx_fixed_phase(q, (seed_mrx_mask >> i) & 1)
        tt = [
            (fused_table[b] & seed_mrx_mask).bit_count() & 1 for b in range(8)
        ]
        emit_bool_phase_oracle(
            qc, x[3:6], tt, fixed_worst_case_ands=fixed_worst_case_ands
        )
        qc.free_clean_ancillas(xy2_full)
        qc.free_clean_ancillas(y0_sq)
        qc.free_clean_ancillas(y0)
        return optimize_reversible_ir(qc)

    raise ValueError(f"Unknown invsqrt variant: {variant}")


def run_track_a_benchmarks() -> Dict[str, object]:
    """Run all Track A reversible arithmetic benchmarks & verify bit-for-bit."""
    out: Dict[str, object] = {}

    # 1. Ripple-carry adders n=4,8,16,32 (Cuccaro vs Gidney v2 + peephole)
    adder_rows = []
    for n in (4, 8, 16, 32):
        qc_c = Circuit(f"add_cuccaro_{n}")
        emit_adder(qc_c, qc_c.alloc_register(n, "a"), qc_c.alloc_register(n, "b"), mode="cuccaro")
        qc_g = Circuit(f"add_gidney_v2_{n}")
        emit_adder(qc_g, qc_g.alloc_register(n, "a"), qc_g.alloc_register(n, "b"), mode="gidney")
        qc_g = optimize_reversible_ir(qc_g)
        if n <= 4:
            xs = [i for i in range(1 << n) for _ in range(1 << n)]
            ys = [j for _ in range(1 << n) for j in range(1 << n)]
        else:
            xs = [(i * 173 + 19) % (1 << n) for i in range(256)]
            ys = [(i * 97 + 53) % (1 << n) for i in range(256)]
        exp = [(a + b) % (1 << n) for a, b in zip(xs, ys)]
        for cur in (qc_c, qc_g):
            sim = cur.simulate({"a": xs, "b": ys}, unand_m_mode="worst_case_m1")
            assert sim.final_registers["a"] == xs
            assert sim.final_registers["b"] == exp
            assert sim.max_phase_error == 0
            assert sim.all_ancillas_clean
        mc, mg = qc_c.metrics(), qc_g.metrics()
        adder_rows.append(
            {
                "n_bits": n,
                "cuccaro_t": mc.t_count,
                "gidney_v2_t": mg.t_count,
                "gidney_v2_cnot": mg.cnot_count,
                "t_ratio": round(mc.t_count / mg.t_count, 4),
                "raw_toff_ratio": round(mc.raw_non_clifford_gates / mg.raw_non_clifford_gates, 4),
                "two_q_depth": mg.two_qubit_depth,
                "t_depth": mg.t_depth,
            }
        )
    out["adders"] = adder_rows

    # 2. invsqrt Q2.4 NR (baseline vs v1.0 vs v2_generic vs v2_full)
    lut = build_invsqrt_nr_lut()
    dom = list(range(16, 64))
    ref_y = [invsqrt_nr_reference(xv, lut) for xv in dom]
    qc_inv_base = build_invsqrt_nr_v2("baseline")
    qc_inv_gen = build_invsqrt_nr_v2("v2_generic")
    qc_inv_full = build_invsqrt_nr_v2("v2_full")
    for cur in (qc_inv_base, qc_inv_gen, qc_inv_full):
        sim = cur.simulate({"x": dom, "out": [0] * len(dom)}, unand_m_mode="worst_case_m1")
        assert sim.final_registers["x"] == dom
        assert sim.final_registers["out"] == ref_y
        assert sim.max_phase_error == 0
        assert sim.all_ancillas_clean

    mi_b = qc_inv_base.metrics()
    mi_g = qc_inv_gen.metrics()
    mi_f = qc_inv_full.metrics()
    v1_inv = V1_BASELINE_SNAPSHOT["invsqrt_v1_gidney"]
    out["invsqrt"] = {
        "domain_size": len(dom),
        "baseline": mi_b.to_dict(),
        "v1_snapshot": v1_inv,
        "v2_generic": mi_g.to_dict(),
        "v2_full": mi_f.to_dict(),
        "v2_generic_vs_v1_t_ratio": round(v1_inv["t_count"] / mi_g.t_count, 4),
        "v2_generic_vs_v1_cost_ratio_t4": round(v1_inv["cost_invsqrt_t4"] / mi_g.cost_invsqrt_t4, 4),
        "v2_full_vs_v1_t_ratio": round(v1_inv["t_count"] / mi_f.t_count, 4),
        "v2_full_vs_v1_cost_ratio_t4": round(v1_inv["cost_invsqrt_t4"] / mi_f.cost_invsqrt_t4, 4),
        "v2_full_vs_baseline_cost_ratio_t4": round(mi_b.cost_invsqrt_t4 / mi_f.cost_invsqrt_t4, 4),
        "v2_full_vs_baseline_cost_ratio_raw": round(mi_b.cost_invsqrt_raw_toff / mi_f.cost_invsqrt_raw_toff, 4),
    }

    # 3. dqi GF(2^4)/GF(2^8) tower mul + 38-AND / Q=27 GF(2^8) inverter
    mul_summary = {}
    for m, poly, exh in ((4, POLY4, True), (8, POLY8, False)):
        qc_m = Circuit(f"gf{m}_mul_tower_v2")
        emit_gf_mul_acc_v2(
            qc_m,
            qc_m.alloc_register(m, "a"),
            qc_m.alloc_register(m, "b"),
            qc_m.alloc_register(m, "out"),
            poly,
            out_is_clean=True,
        )
        qc_m = optimize_reversible_ir(qc_m)
        if exh:
            as_ = [i for i in range(1 << m) for _ in range(1 << m)]
            bs_ = [j for _ in range(1 << m) for j in range(1 << m)]
        else:
            as_ = [(i * 73 + 11) & 0xFF for i in range(512)]
            bs_ = [(i * 151 + 29) & 0xFF for i in range(512)]
            as_[:4], bs_[:4] = [0, 1, 2, 0xFF], [0xFF, 0xFF, 0x80, 0xFF]
        exp_p = [gf_mul_int(x, y, poly, m) for x, y in zip(as_, bs_)]
        sim = qc_m.simulate({"a": as_, "b": bs_, "out": [0] * len(as_)}, unand_m_mode="worst_case_m1")
        assert sim.final_registers["a"] == as_
        assert sim.final_registers["b"] == bs_
        assert sim.final_registers["out"] == exp_p
        assert sim.max_phase_error == 0
        assert sim.all_ancillas_clean
        mul_summary[f"GF(2^{m})"] = qc_m.metrics().to_dict()

    qc_inv4 = Circuit("gf4_inv_tower_v2")
    emit_gf_inv_v2(qc_inv4, qc_inv4.alloc_register(4, "a"), qc_inv4.alloc_register(4, "out"), POLY4)
    qc_inv4 = optimize_reversible_ir(qc_inv4)
    vals4 = list(range(16))
    sim4 = qc_inv4.simulate({"a": vals4, "out": [0] * 16}, unand_m_mode="worst_case_m1")
    assert sim4.final_registers["out"] == [gf_inv_int(x, POLY4, 4) for x in vals4]
    assert sim4.max_phase_error == 0
    assert sim4.all_ancillas_clean

    qc_inv8 = Circuit("gf8_inv_tower_v2")
    emit_gf_inv_v2(
        qc_inv8,
        qc_inv8.alloc_register(8, "a"),
        qc_inv8.alloc_register(8, "out"),
        POLY8,
        m_norm=0b1111,
        m_inv_n=0b1111,
        m_n2=0b11,
        fixed_worst_case_ands=True,
    )
    qc_inv8 = optimize_reversible_ir(qc_inv8)
    all_b = list(range(256))
    sim8 = qc_inv8.simulate({"a": all_b, "out": [0] * 256}, unand_m_mode="worst_case_m1")
    assert sim8.final_registers["a"] == all_b
    assert sim8.final_registers["out"] == [gf_inv_int(x, POLY8, 8) for x in all_b]
    assert sim8.max_phase_error == 0
    assert sim8.all_ancillas_clean

    m_inv8 = qc_inv8.metrics()
    v1_dqi = V1_BASELINE_SNAPSHOT["dqi_gf256_inv_v1"]
    base_dqi = V1_BASELINE_SNAPSHOT["dqi_gf256_inv_baseline"]
    r0 = dqi_penalty_r(0.0)
    out["dqi"] = {
        "r_eps_zero": round(r0, 6),
        "gf_multipliers_v2": mul_summary,
        "gf16_inverter_v2": qc_inv4.metrics().to_dict(),
        "gf256_inverter_baseline": base_dqi,
        "gf256_inverter_v1_snapshot": v1_dqi,
        "gf256_inverter_v2": m_inv8.to_dict(),
        "v2_vs_v1_t_ratio": round(v1_dqi["t_count"] / m_inv8.t_count, 4),
        "v2_vs_v1_cnot_ratio": round(v1_dqi["cnot_count"] / m_inv8.cnot_count, 4),
        "v2_vs_v1_cost_ratio_t4": round(v1_dqi["cost_dqi_unit_r_t4"] / m_inv8.cost_dqi_unit_r_t4, 4),
        "v2_vs_baseline_t_ratio": round(base_dqi["t_count"] / m_inv8.t_count, 4),
        "v2_vs_baseline_cost_ratio_t4": round(base_dqi["cost_dqi_unit_r_t4"] / m_inv8.cost_dqi_unit_r_t4, 4),
        "v2_vs_baseline_cost_ratio_raw": round(base_dqi["cost_dqi_unit_r_raw_toff"] / m_inv8.cost_dqi_unit_r_raw_toff, 4),
    }

    # 4. dfthcsos QROAM v2 (CZ-leaf + recursive MRX + optional skip_unswap + optimal lam)
    lookup_rows = []
    for n_ent, w_bits in ((16, 4), (32, 6), (64, 8), (256, 8)):
        table = [((j * 131 + 37) ^ (j << 2)) & ((1 << w_bits) - 1) for j in range(n_ent)]
        m_bits = math.ceil(math.log2(n_ent))
        addrs = list(range(n_ent))

        best_qt, _ = optimize_qroam_v2(n_ent, w_bits, objective="qt")
        best_toff, _ = optimize_qroam_v2(n_ent, w_bits, objective="toffoli")

        # Build and exhaustively verify best_qt and best_toff (and explicit lam=4 QROAM).
        def _build_verify(lam: int, skip_u: bool, tag: str):
            qc_q = Circuit(f"qroam_v2_{tag}_{n_ent}x{w_bits}")
            mask = int("10110011" * ((lam * w_bits // 8) + 1), 2) & ((1 << (lam * w_bits)) - 1)
            emit_qroam_select_swap_v2(
                qc_q,
                qc_q.alloc_register(m_bits, "addr"),
                qc_q.alloc_register(w_bits, "out"),
                table,
                lam=lam,
                uncompute_mode="cz_leaf_phase_fix",
                skip_unswap=skip_u,
                measurement_mask=mask,
                fixed_worst_case_ands=True,
            )
            qc_q = optimize_reversible_ir(qc_q)
            sim = qc_q.simulate({"addr": addrs, "out": [0] * n_ent}, unand_m_mode="worst_case_m1")
            assert sim.final_registers["addr"] == addrs
            assert sim.final_registers["out"] == table
            assert sim.max_phase_error == 0
            assert sim.all_ancillas_clean
            return qc_q.metrics()

        m_qt = _build_verify(best_qt.lam, best_qt.skip_unswap, "opt_qt")
        m_toff = _build_verify(best_toff.lam, best_toff.skip_unswap, "opt_toff")
        m_lam4 = _build_verify(4, True, "lam4_noswap")
        lookup_rows.append(
            {
                "n_entries": n_ent,
                "word_bits": w_bits,
                "best_qt_config": {"lam": best_qt.lam, "skip_unswap": best_qt.skip_unswap},
                "best_qt_metrics": m_qt.to_dict(),
                "best_toff_config": {"lam": best_toff.lam, "skip_unswap": best_toff.skip_unswap},
                "best_toff_metrics": m_toff.to_dict(),
                "lam4_skip_unswap_metrics": m_lam4.to_dict(),
            }
        )

    # Analytical FeMoCo-scale sweeps (256x12, 1024x12, 4096x12, 4096x24)
    sweeps = []
    for n_ent, w_bits in ((256, 12), (1024, 12), (4096, 12), (4096, 24)):
        base_u, _ = optimize_qroam_v2(n_ent, w_bits, max_ancillas=16)
        best_t, _ = optimize_qroam_v2(n_ent, w_bits, objective="toffoli")
        best_q, _ = optimize_qroam_v2(n_ent, w_bits, objective="qt")
        sweeps.append(
            {
                "n_entries": n_ent,
                "word_bits": w_bits,
                "unary_baseline": base_u.to_dict(),
                "optimal_toffoli": best_t.to_dict(),
                "optimal_qt": best_q.to_dict(),
                "toffoli_reduction_vs_unary": round(base_u.total_non_clifford / best_t.total_non_clifford, 4),
                "qt_reduction_vs_unary": round(base_u.qt_cost_t4 / best_q.qt_cost_t4, 4),
            }
        )

    df_64 = lookup_rows[2]
    df_256 = lookup_rows[3]
    df_64_naive = V1_BASELINE_SNAPSHOT["dfthcsos_64x8_naive"]
    df_64_v1 = V1_BASELINE_SNAPSHOT["dfthcsos_64x8_v1_headline_qroam_lam4"]
    df_64_opt_t4 = df_64["best_qt_metrics"]["cost_dfthcsos_unit_lam_t4"]
    df_64_opt_raw = df_64["best_qt_metrics"]["cost_dfthcsos_unit_lam_raw_toff"]
    df_ratio_t4_vs_base = df_64_naive["cost_dfthcsos_unit_lam_t4"] / df_64_opt_t4
    df_ratio_raw_vs_base = df_64_naive["cost_dfthcsos_unit_lam_raw_toff"] / df_64_opt_raw
    df_ratio_vs_v1_headline = df_64_v1["cost_dfthcsos_unit_lam_t4"] / df_64_opt_t4

    # Also compare 256x8 QROAM lam=4 v2 (CZ-leaf + skip_unswap) vs v1 QROAM lam=4!
    v1_256 = V1_BASELINE_SNAPSHOT["dfthcsos_256x8_v1_qroam_lam4"]
    v2_256_toff = df_256["best_toff_metrics"]

    out["dfthcsos"] = {
        "illustrative_lambda_eff_egap1_L100": round(dfthcsos_lambda_eff(1.0, 100.0), 6),
        "verified_lookup_tables": lookup_rows,
        "analytical_scaling_sweeps": sweeps,
        "headline_64x8_v2_vs_baseline_t4": round(df_ratio_t4_vs_base, 4),
        "headline_64x8_v2_vs_baseline_raw": round(df_ratio_raw_vs_base, 4),
        "headline_64x8_v2_vs_v1_headline_t4": round(df_ratio_vs_v1_headline, 4),
        "verified_256x8_v2_best_toff_ands": v2_256_toff["raw_non_clifford_gates"],
        "verified_256x8_v1_lam4_ands": v1_256["and_compute_count"],
        "verified_256x8_v2_vs_v1_toff_ratio": round(v1_256["and_compute_count"] / v2_256_toff["raw_non_clifford_gates"], 4),
    }

    # 5. Track A geometric mean vs Standard Baseline AND vs v1.0!
    r_inv_t4 = mi_b.cost_invsqrt_t4 / mi_f.cost_invsqrt_t4
    r_dqi_t4 = base_dqi["cost_dqi_unit_r_t4"] / m_inv8.cost_dqi_unit_r_t4
    r_df_t4 = df_ratio_t4_vs_base

    r_inv_raw = mi_b.cost_invsqrt_raw_toff / mi_f.cost_invsqrt_raw_toff
    r_dqi_raw = base_dqi["cost_dqi_unit_r_raw_toff"] / m_inv8.cost_dqi_unit_r_raw_toff
    r_df_raw = df_ratio_raw_vs_base

    geo_v2_vs_base_t4 = (r_inv_t4 * r_dqi_t4 * r_df_t4) ** (1.0 / 3.0)
    geo_v2_vs_base_raw = (r_inv_raw * r_dqi_raw * r_df_raw) ** (1.0 / 3.0)
    geo_v2_vs_v1_t4 = (
        (v1_inv["cost_invsqrt_t4"] / mi_f.cost_invsqrt_t4)
        * (v1_dqi["cost_dqi_unit_r_t4"] / m_inv8.cost_dqi_unit_r_t4)
        * df_ratio_vs_v1_headline
    ) ** (1.0 / 3.0)

    # Fair apples-to-apples conservative geomean (uses v2_generic invsqrt, and
    # analytical 4096x12 QROAM vs unary for dfthcsos).
    geo_conservative = (
        (mi_b.cost_invsqrt_t4 / mi_g.cost_invsqrt_t4)
        * r_dqi_t4
        * sweeps[2]["qt_reduction_vs_unary"]
    ) ** (1.0 / 3.0)

    out["summary_geometric_mean"] = {
        "formula": "(prod_b ref_cost_b / opt_cost_b)^(1/3)",
        "v1_geomean_vs_baseline_t4": V1_BASELINE_SNAPSHOT["geomean_v1_t4"],
        "v2_geomean_vs_baseline_t4": round(geo_v2_vs_base_t4, 4),
        "v2_geomean_vs_baseline_raw": round(geo_v2_vs_base_raw, 4),
        "v2_geomean_vs_v1_t4": round(geo_v2_vs_v1_t4, 4),
        "conservative_projection_4096x12_t4": round(geo_conservative, 4),
        "task_ratios_vs_baseline_t4": {
            "invsqrt": round(r_inv_t4, 4),
            "dqi": round(r_dqi_t4, 4),
            "dfthcsos": round(r_df_t4, 4),
        },
        "task_ratios_vs_v1_t4": {
            "invsqrt_v2_full": round(v1_inv["cost_invsqrt_t4"] / mi_f.cost_invsqrt_t4, 4),
            "invsqrt_v2_generic": round(v1_inv["cost_invsqrt_t4"] / mi_g.cost_invsqrt_t4, 4),
            "dqi_gf256_inv": round(v1_dqi["cost_dqi_unit_r_t4"] / m_inv8.cost_dqi_unit_r_t4, 4),
            "dfthcsos_64x8_headline": round(df_ratio_vs_v1_headline, 4),
        },
    }
    return out
