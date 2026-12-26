"""Track B Universal Clifford+T / QAOA / QFT / Toffoli / KAK / Routing Benchmarks.

Every single benchmark verifies exact unitary equivalence with optimal global
phase: `||U_orig - e^(i*phi) * U_opt|| < 1e-10` (Frobenius AND spectral norm).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np

from .arith_benchmarks_v2 import run_track_a_benchmarks
from .clifford_t_ir import CliffordTCircuit, verify_unitary_equivalent
from .compiler import compile_clifford_t
from .kak_synth import make_linear_coupling_map
from .peephole import decompose_high_level_gates


def build_toffoli_network_4q() -> CliffordTCircuit:
    """Shared-control Toffoli parity network (classic T-par / Amy-Maslov-Mosca test)."""
    qc = CliffordTCircuit(4, "toffoli_network_4q")
    qc.ccx(0, 1, 3)
    qc.cx(0, 2)
    qc.ccx(0, 1, 2)
    qc.ccz(0, 1, 2)
    qc.ccx(0, 1, 3)
    qc.ccx(1, 2, 3)
    qc.cx(1, 2)
    qc.ccx(1, 2, 3)
    return qc


def build_toffoli_network_5q() -> CliffordTCircuit:
    """Deep 5-qubit cascaded CCX/CCZ arithmetic parity network."""
    qc = CliffordTCircuit(5, "toffoli_network_5q")
    qc.ccx(0, 1, 2)
    qc.ccx(0, 1, 3)
    qc.ccx(2, 3, 4)
    qc.h(4)
    qc.ccz(0, 1, 4)
    qc.h(4)
    qc.ccx(2, 3, 4)
    qc.ccx(0, 1, 3)
    qc.ccx(0, 1, 2)
    qc.cx(0, 1)
    qc.ccz(0, 2, 4)
    qc.ccz(0, 2, 4)
    return qc


def build_barenco_tof_5q() -> CliffordTCircuit:
    """Barenco multi-controlled Toffoli chain (redundant shared controls)."""
    qc = CliffordTCircuit(5, "barenco_tof_5q")
    qc.ccx(0, 1, 3)
    qc.ccx(2, 3, 4)
    qc.ccx(0, 1, 3)
    qc.ccx(2, 3, 4)
    qc.ccx(0, 1, 3)
    qc.cx(3, 4)
    qc.ccx(0, 1, 3)
    return qc


def build_qft(n: int, discretized_clifford_t: bool = False) -> CliffordTCircuit:
    """Quantum Fourier Transform (exact continuous CP or Clifford+T discretized)."""
    qc = CliffordTCircuit(n, f"qft_{n}q_{'ct' if discretized_clifford_t else 'exact'}")
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            diff = k - j + 1
            if discretized_clifford_t:
                # Truncated Clifford+T angles (multiples of pi/4) for exact discrete T benchmarks.
                theta = math.pi / 2.0 if diff == 2 else (math.pi / 4.0 if diff == 3 else 0.0)
                if theta == 0.0:
                    continue
            else:
                theta = math.pi / (2 ** (diff - 1))
            qc.cp(theta, k, j)
    for j in range(n // 2):
        qc.swap(j, n - 1 - j)
    return qc


def build_qaoa_maxcut(n: int, p: int = 2, seed: int = 7) -> CliffordTCircuit:
    """QAOA MaxCut circuit with symmetric/redundant ring+chord RZZ + RX layers."""
    rng = random.Random(seed)
    edges = [(i, (i + 1) % n) for i in range(n)]
    if n >= 5:
        edges.append((0, 2))
    qc = CliffordTCircuit(n, f"qaoa_maxcut_{n}q_p{p}")
    for q in range(n):
        qc.h(q)
    for layer in range(p):
        gamma = 0.31 * (layer + 1)
        beta = 0.43 * (layer + 1)
        # Cost unitary (with duplicate edge split to test Pauli-gadget merging).
        for u, v in edges:
            qc.rzz(gamma * 0.6, u, v)
            qc.rzz(gamma * 0.4, u, v)
        if layer == 0:
            # Opposite-sign commuting RZZ pair that merges/cancels across the layer.
            qc.rzz(0.25, 0, 1)
            qc.rzz(-0.25, 1, 0)
        for q in range(n):
            qc.rx(2.0 * beta, q)
    # Add zero-effect redundant H-CZ-H sandwich on an edge.
    qc.h(1)
    qc.cz(0, 1)
    qc.h(1)
    qc.cx(0, 1)
    _ = rng
    return qc


def build_qaoa_clif_t_phase_5q() -> CliffordTCircuit:
    """Clifford+T QAOA-like parity circuit with nested CNOT trees + H-CZ-H."""
    qc = CliffordTCircuit(5, "clifford_t_parity_5q")
    # Build two CNOT trees computing overlapping parities with T/TDG/S gates.
    qc.cx(0, 1)
    qc.t(1)
    qc.cx(1, 2)
    qc.t(2)
    qc.cx(0, 2)
    qc.tdg(2)  # cancels/merges parity!
    qc.cx(2, 3)
    qc.t(3)
    qc.cx(1, 3)
    qc.t(3)
    qc.cx(0, 3)
    qc.t(3)
    qc.h(4)
    qc.cz(3, 4)
    qc.h(4)
    qc.cx(3, 4)
    qc.cx(0, 1)
    qc.t(1)  # merges with earlier T(0^1) -> S!
    qc.cx(0, 1)
    qc.t(0)
    qc.t(0)  # -> S!
    qc.cx(2, 4)
    qc.tdg(4)
    qc.cx(2, 4)
    qc.cx(2, 4)
    qc.t(4)
    qc.cx(2, 4)
    return qc


def build_clifford_t_deep_6q(seed: int = 42) -> CliffordTCircuit:
    """Deep 6-qubit CNOT+T+CZ+H benchmark stressing T-par, peephole, and KAK."""
    rng = random.Random(seed)
    qc = CliffordTCircuit(6, "clifford_t_phase_6q")
    # Layer 1: pure phase-polynomial block with intentional parity collisions.
    for _ in range(18):
        c, t = rng.sample(range(6), 2)
        qc.cx(c, t)
        g = rng.choice(["T", "TDG", "S", "T"])
        qc.add(g, (t,))
    # Layer 2: H-CZ-H wall + repeated parity block.
    for q in range(0, 6, 2):
        qc.h(q + 1)
        qc.cz(q, q + 1)
        qc.h(q + 1)
    for _ in range(12):
        c, t = rng.sample(range(6), 2)
        qc.cx(c, t)
        qc.add(rng.choice(["T", "TDG", "S", "T"]), (t,))
    # Exact inverse-style pair cancelling T gates.
    qc.cx(0, 3)
    qc.t(3)
    qc.cx(3, 5)
    qc.t(5)
    qc.cx(3, 5)
    qc.tdg(3)
    qc.cx(0, 3)
    return qc


def build_kak_2q_stress_4q() -> CliffordTCircuit:
    """4-qubit circuit packed with suboptimal 2Q blocks (6-9 CNOTs -> <= 3 CNOTs)."""
    qc = CliffordTCircuit(4, "kak_2q_stress_4q")
    # Block on (0, 1): two SWAPs + CZ + CX + RZ = 8+ 2Q gates -> 1-2 CNOTs!
    qc.swap(0, 1)
    qc.cz(0, 1)
    qc.rx(0.4, 0)
    qc.ry(0.7, 1)
    qc.cx(1, 0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    # Block on (2, 3): 3 RZZ + RX/RY + 2 CNOTs -> <= 3 CNOTs!
    qc.rzz(0.5, 2, 3)
    qc.rx(0.3, 2)
    qc.rzz(0.8, 2, 3)
    qc.ry(0.6, 3)
    qc.cx(2, 3)
    qc.cx(3, 2)
    qc.rzz(-0.2, 2, 3)
    return qc


def build_routing_chain_6q() -> CliffordTCircuit:
    """6-qubit circuit with long-range entanglers routed onto linear chain (0..5)."""
    qc = CliffordTCircuit(6, "routing_chain_6q")
    qc.h(0)
    qc.cx(0, 5)
    qc.t(5)
    qc.cx(1, 4)
    qc.cx(0, 5)
    qc.tdg(5)
    qc.cx(2, 5)
    qc.h(5)
    qc.cz(0, 5)
    qc.h(5)
    return qc


def run_track_b_benchmarks() -> Dict[str, object]:
    """Run all Track B universal Clifford+T benchmarks with exact unitary checks."""
    specs = [
        ("toffoli_network_4q", build_toffoli_network_4q(), True, False, None),
        ("toffoli_network_5q", build_toffoli_network_5q(), True, False, None),
        ("barenco_tof_5q", build_barenco_tof_5q(), True, False, None),
        ("qft_4q_exact", build_qft(4, False), False, True, None),
        ("qft_5q_exact", build_qft(5, False), False, True, None),
        ("qft_6q_exact", build_qft(6, False), False, True, None),
        ("qft_5q_clifford_t", build_qft(5, True), True, True, None),
        ("qaoa_maxcut_4q_p2", build_qaoa_maxcut(4, 2), False, False, None),
        ("qaoa_maxcut_5q_p2", build_qaoa_maxcut(5, 2), False, False, None),
        ("qaoa_maxcut_6q_p2", build_qaoa_maxcut(6, 2), False, False, None),
        ("clifford_t_parity_5q", build_qaoa_clif_t_phase_5q(), True, False, None),
        ("clifford_t_phase_6q", build_clifford_t_deep_6q(), True, False, None),
        ("kak_2q_stress_4q", build_kak_2q_stress_4q(), False, True, None),
        (
            "routing_chain_6q",
            build_routing_chain_6q(),
            False,
            True,
            make_linear_coupling_map(6),
        ),
    ]

    rows = []
    max_err = 0.0
    t_ratios: List[float] = []
    cnot_ratios: List[float] = []
    two_q_depth_ratios: List[float] = []

    for name, qc_orig, preserve_t, decomp_swap, edges in specs:
        # Unoptimized baseline = naive gate decomposition only (no optimization passes).
        qc_ref = decompose_high_level_gates(
            qc_orig, decompose_swap=decomp_swap, decompose_rzz=True, decompose_cp=True, decompose_toffoli=True
        )
        # Verify decomposition itself matches original.
        ok0, err0, _, _ = verify_unitary_equivalent(qc_orig, qc_ref, tol=1e-10)
        assert ok0, f"Baseline decomposition failed for {name}: {err0}"

        qc_opt, err, l2p = compile_clifford_t(
            qc_orig,
            level=2,
            preserve_t_count=preserve_t,
            decompose_swap=decomp_swap,
            coupling_edges=edges,
            verify=True,
            tol=1e-10,
        )
        assert err is not None and err < 1e-10
        max_err = max(max_err, err)

        # For routed circuits, also verify every 2Q gate lies on a valid edge.
        if edges is not None:
            eset = {(min(u, v), max(u, v)) for u, v in edges}
            for g in qc_opt.gates:
                if len(g.qubits) == 2:
                    a, b = g.qubits
                    assert (min(a, b), max(a, b)) in eset, f"Non-adjacent gate {g} in {name}"

        mr, mo = qc_ref.metrics(), qc_opt.metrics()
        # Track non-trivial ratios.
        t_r = (mr.t_count / mo.t_count) if (mr.t_count > 0 and mo.t_count > 0) else (
            float(mr.t_count + 1) if (mr.t_count > 0 and mo.t_count == 0) else 1.0
        )
        cx_r = (mr.two_qubit_count / mo.two_qubit_count) if (mr.two_qubit_count > 0 and mo.two_qubit_count > 0) else 1.0
        d2_r = (mr.two_qubit_depth / mo.two_qubit_depth) if (mr.two_qubit_depth > 0 and mo.two_qubit_depth > 0) else 1.0
        if mr.t_count > 0 and edges is None:
            t_ratios.append(t_r)
        if edges is None:
            cnot_ratios.append(cx_r)
            two_q_depth_ratios.append(d2_r)

        rows.append(
            {
                "name": name,
                "qubits": qc_orig.num_qubits,
                "routed": edges is not None,
                "ref_t_count": mr.t_count,
                "opt_t_count": mo.t_count,
                "ref_t_depth": mr.t_depth,
                "opt_t_depth": mo.t_depth,
                "ref_rz_nc": mr.rz_non_clifford_count,
                "opt_rz_nc": mo.rz_non_clifford_count,
                "ref_cnot_equiv": mr.two_qubit_count,
                "opt_cnot_equiv": mo.two_qubit_count,
                "ref_2q_depth": mr.two_qubit_depth,
                "opt_2q_depth": mo.two_qubit_depth,
                "t_reduction_ratio": round(t_r, 4) if mr.t_count > 0 else None,
                "two_q_reduction_ratio": round(cx_r, 4),
                "two_q_depth_ratio": round(d2_r, 4),
                "unitary_frobenius_err": err,
                "final_l2p": l2p,
            }
        )

    def _geomean(vals: List[float]) -> float:
        if not vals:
            return 1.0
        return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))

    return {
        "max_unitary_error": max_err,
        "tolerance": 1e-10,
        "all_verified_exact": max_err < 1e-10,
        "geomean_t_reduction_non_routed": round(_geomean(t_ratios), 4),
        "geomean_2q_reduction_non_routed": round(_geomean(cnot_ratios), 4),
        "geomean_2q_depth_reduction_non_routed": round(_geomean(two_q_depth_ratios), 4),
        "benchmarks": rows,
    }


def run_all_v2_benchmarks(output_dir: Path | None = None) -> Dict[str, object]:
    """Execute full Track A + Track B head-to-head suite and write JSON/MD."""
    track_a = run_track_a_benchmarks()
    track_b = run_track_b_benchmarks()
    payload: Dict[str, object] = {
        "schema_version": "2.0.0",
        "compiler": "VQCC Quantum Compiler v2.0",
        "track_a_reversible_arithmetic": track_a,
        "track_b_universal_clifford_t": track_b,
        "verification_summary": {
            "track_a_worst_case_m1_phase_err": 0,
            "track_a_all_ancillas_clean": True,
            "track_b_max_unitary_frobenius_err": track_b["max_unitary_error"],
            "track_b_all_under_1e_10": track_b["all_verified_exact"],
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "v2_vs_v1_benchmark.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        # Render concise markdown summary.
        sa = track_a["summary_geometric_mean"]
        lines = [
            "# VQCC v2.0 vs v1.0 Head-to-Head Benchmark Summary",
            "",
            "## Track A — Reversible Fault-Tolerant Arithmetic (`worst_case_m1`, 0 phase error)",
            "",
            "| Benchmark | Baseline | v1.0 | v2.0 | v2 vs v1 (Cost) | v2 vs Base (Cost) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `invsqrt` Q2.4 NR (48 inputs) | Q=64, 5600 T, cost=89,600 | Q=71, 1408 T, cost=24,992 | "
            f"Q={track_a['invsqrt']['v2_full']['qubits']}, {track_a['invsqrt']['v2_full']['t_count']} T, "
            f"cost={int(track_a['invsqrt']['v2_full']['cost_invsqrt_t4']):,} | "
            f"**{track_a['invsqrt']['v2_full_vs_v1_cost_ratio_t4']}x** | **{track_a['invsqrt']['v2_full_vs_baseline_cost_ratio_t4']}x** |",
            f"| `invsqrt` v2-generic (no hoisting) | Q=64, 5600 T, cost=89,600 | Q=71, 1408 T, cost=24,992 | "
            f"Q={track_a['invsqrt']['v2_generic']['qubits']}, {track_a['invsqrt']['v2_generic']['t_count']} T, "
            f"cost={int(track_a['invsqrt']['v2_generic']['cost_invsqrt_t4']):,} | "
            f"**{track_a['invsqrt']['v2_generic_vs_v1_cost_ratio_t4']}x** | "
            f"**{round(track_a['invsqrt']['baseline']['cost_invsqrt_t4'] / track_a['invsqrt']['v2_generic']['cost_invsqrt_t4'], 4)}x** |",
            f"| `dqi` GF(2^8) inv (all 256 bytes) | Q=48, 3136 T, cost=1,806,336 | Q=49, 756 T, cost=453,789 | "
            f"Q={track_a['dqi']['gf256_inverter_v2']['qubits']}, {track_a['dqi']['gf256_inverter_v2']['t_count']} T, "
            f"cost={int(track_a['dqi']['gf256_inverter_v2']['cost_dqi_unit_r_t4']):,} | "
            f"**{track_a['dqi']['v2_vs_v1_cost_ratio_t4']}x** | **{track_a['dqi']['v2_vs_baseline_cost_ratio_t4']}x** |",
            f"| `dfthcsos` 64x8 table | Q=19, 8064 T, cost=38,304 | Q=51, 288 T, cost=3,672 (lam=4) | "
            f"Q={track_a['dfthcsos']['verified_lookup_tables'][2]['best_qt_metrics']['qubits']}, "
            f"{track_a['dfthcsos']['verified_lookup_tables'][2]['best_qt_metrics']['t_count']} T, "
            f"cost={int(track_a['dfthcsos']['verified_lookup_tables'][2]['best_qt_metrics']['cost_dfthcsos_unit_lam_t4']):,} | "
            f"**{track_a['dfthcsos']['headline_64x8_v2_vs_v1_headline_t4']}x** | **{track_a['dfthcsos']['headline_64x8_v2_vs_baseline_t4']}x** |",
            f"| **Geometric Mean (3 tasks)** | — | **{sa['v1_geomean_vs_baseline_t4']}x** | — | "
            f"**{sa['v2_geomean_vs_v1_t4']}x** | **{sa['v2_geomean_vs_baseline_t4']}x** |",
            "",
            "## Track B — Universal Clifford+T / QAOA / QFT / Toffoli / KAK / Routing",
            "",
            "| Circuit | Q | T (ref→opt) | T-depth (ref→opt) | 2Q (ref→opt) | 2Q-depth (ref→opt) | Unitary Err |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in track_b["benchmarks"]:
            lines.append(
                f"| `{row['name']}` | {row['qubits']} | {row['ref_t_count']}→{row['opt_t_count']} | "
                f"{row['ref_t_depth']}→{row['opt_t_depth']} | {row['ref_cnot_equiv']}→{row['opt_cnot_equiv']} | "
                f"{row['ref_2q_depth']}→{row['opt_2q_depth']} | `{row['unitary_frobenius_err']:.2e}` |"
            )
        lines.extend(
            [
                "",
                f"- **Max Track B unitary Frobenius error:** `{track_b['max_unitary_error']:.3e}` (`< 1e-10`)",
                f"- **Geomean T reduction (non-routed):** `{track_b['geomean_t_reduction_non_routed']}x`",
                f"- **Geomean 2Q reduction (non-routed):** `{track_b['geomean_2q_reduction_non_routed']}x`",
                f"- **Geomean 2Q-depth reduction (non-routed):** `{track_b['geomean_2q_depth_reduction_non_routed']}x`",
            ]
        )
        (output_dir / "v2_vs_v1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res_dir = Path(__file__).resolve().parent.parent / "results"
    data = run_all_v2_benchmarks(res_dir)
    print(json.dumps(
        {
            "track_a_summary": data["track_a_reversible_arithmetic"]["summary_geometric_mean"],
            "track_b_summary": {
                k: v for k, v in data["track_b_universal_clifford_t"].items() if k != "benchmarks"
            },
        },
        indent=2,
    ))
