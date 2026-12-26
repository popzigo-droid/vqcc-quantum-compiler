"""Unified VQCC v2.0 Multi-Pass Clifford+T / Universal Quantum Compiler.

Pipeline (`level=2` default):
1. Exact decomposition of `CCX`/`CCZ`/`RZZ`/`CP` into Clifford+T+RZ (0-H `CCZ`).
2. Fixed-point Clifford+T peephole & template rewriting (`H-CZ-H<->CX`,
   `CX-CX`, `3->2 CX`, `X-RZ`, Euler `ZYZ`).
3. Phase-polynomial / Gray-Synth + PMH CNOT synthesis (merges `T+T->S`,
   `T+TDG->I`, `RZ` parities across CNOT trees!).
4. Pauli-gadget commutation & merging across Hadamard / Clifford layers.
5. Second peephole cleanup.
6. 2-qubit KAK / Cartan optimal resynthesis (`0/1/2/3` CNOTs) — preserving
   T-count when `preserve_t_count=True`.
7. Optional routing-aware SWAP insertion + KAK `SWAP+CX` fusion.
8. Hard global-phase-exact unitary verification (`< 1e-10`) when `num_qubits <= 8`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .clifford_t_ir import CliffordTCircuit, verify_unitary_equivalent
from .kak_synth import optimize_2q_kak, route_circuit_kak_aware
from .peephole import decompose_high_level_gates, peephole_optimize
from .phase_poly import optimize_pauli_gadgets, optimize_phase_polynomials


def compile_clifford_t(
    qc: CliffordTCircuit,
    level: int = 2,
    preserve_t_count: bool = True,
    decompose_swap: bool = False,
    coupling_edges: Optional[Sequence[Tuple[int, int]]] = None,
    verify: bool = True,
    tol: float = 1e-10,
) -> Tuple[CliffordTCircuit, Optional[float], Optional[List[int]]]:
    """Compile `qc` with multi-pass VQCC v2.0 optimization.

    Returns `(compiled_circuit, frobenius_unitary_err_or_None, final_l2p_or_None)`.
    Raises `AssertionError` if `verify=True` and unitary error exceeds `tol`.
    """
    ref_u: Optional[np.ndarray] = None
    if verify and qc.num_qubits <= 8:
        ref_u = qc.to_unitary()

    cur = decompose_high_level_gates(
        qc,
        decompose_swap=decompose_swap,
        decompose_rzz=True,
        decompose_cp=True,
        decompose_toffoli=True,
    )

    if level >= 1:
        cur = peephole_optimize(cur, preserve_clifford_t=preserve_t_count)

    if level >= 2:
        # Run 2 iterations of (phase-poly -> pauli-gadgets -> peephole) for synergy.
        for _ in range(2):
            cur = optimize_phase_polynomials(cur, allow_cnot_increase_for_t=True)
            cur = peephole_optimize(cur, preserve_clifford_t=preserve_t_count)
            # Pauli-gadget pass can merge RZZ/T across Hadamard walls!
            pg = optimize_pauli_gadgets(cur)
            cur = peephole_optimize(pg, preserve_clifford_t=preserve_t_count)

        # 2-Qubit KAK optimal resynthesis on any remaining suboptimal 2Q blocks.
        cur = optimize_2q_kak(cur, preserve_t_count=preserve_t_count)
        cur = peephole_optimize(cur, preserve_clifford_t=preserve_t_count)

    final_l2p: Optional[List[int]] = None
    if coupling_edges is not None:
        cur, final_l2p = route_circuit_kak_aware(cur, coupling_edges, fuse_kak=True)
        cur = peephole_optimize(cur, preserve_clifford_t=preserve_t_count)

    frob_err: Optional[float] = None
    if ref_u is not None and coupling_edges is None:
        ok, frob_err, spec_err, _ = verify_unitary_equivalent(ref_u, cur, tol=tol)
        if not ok:
            raise AssertionError(
                f"Compiler unitary verification FAILED for {qc.name}: "
                f"frob={frob_err:.3e}, spec={spec_err:.3e}"
            )
    elif ref_u is not None and final_l2p is not None:
        # Account for final logical->physical qubit permutation!
        dim = 1 << qc.num_qubits
        perm = np.zeros(dim, dtype=np.int64)
        for x in range(dim):
            px = 0
            for log_q, phys_q in enumerate(final_l2p):
                if (x >> log_q) & 1:
                    px |= 1 << phys_q
            perm[x] = px
        u_routed = cur.to_unitary()
        # Logical qubits start at identity [0..n-1] and end at physical positions l2p.
        u_unpermed = u_routed[perm, :]
        ok, frob_err, spec_err, _ = verify_unitary_equivalent(ref_u, u_unpermed, tol=tol)
        if not ok:
            raise AssertionError(
                f"Routed unitary verification FAILED for {qc.name}: "
                f"frob={frob_err:.3e}, spec={spec_err:.3e}"
            )

    return cur, frob_err, final_l2p
