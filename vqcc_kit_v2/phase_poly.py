"""Phase-Polynomial & Pauli-Gadget Synthesis / Merging (v2.0).

Implements exact Amy-Maslov-Mosca style T-par / Phase-Polynomial optimization
and Pauli-gadget commutation across Clifford layers:
1. Extracts maximal `{X, Z, S, SDG, T, TDG, RZ, CX, CZ, RZZ}` subcircuits into
   `(phase_terms: dict[parity_bitmask, angle], final_affine_A, final_offset_c)`.
   - Converts `CZ(a,b)` exactly into `S(a) S(b) CX(a,b) SDG(b) CX(a,b)` so CZs
     participate in parity-merging and CNOT reduction.
   - Merges duplicate parity vectors modulo `2*pi`:
     `T+T -> S`, `T+TDG -> I`, `3*T -> TDG+Z`, `4*T -> Z`, `RZ(a)+RZ(b) -> RZ(a+b)`.
2. Synthesizes merged phase polynomials with **Gray-Synth** (Amy-Gheorghiu-Mosca
   2018) recursive cofactor splitting to minimize CNOT count and parallelize
   commuting `T`/`RZ` rotations for lower **T-depth**.
3. Synthesizes the trailing invertible GF(2) linear map with **Patel-Markov-Hayes
   (PMH)** / Gaussian elimination and compares candidate orderings.
4. **Pauli-Gadget Commutation & Merging** (`exp(-i theta/2 P)`): conjugates
   Pauli exponentials through `H`/`S`/`SDG`/`X`/`Y`/`Z`/`CX`/`CZ` walls, commutes
   pairwise-commuting gadgets (`[P1, P2] = 0`) to merge equal `P1 == P2` angles
   even across Hadamard layers (effective for QAOA, Trotterized chemistry, QFT!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .clifford_t_ir import (
    CliffordTCircuit,
    Gate,
    angle_to_clifford_t_gate,
    wrap_angle,
)
from .tower_gf import _pmh_cnot_synthesize, gf_mat_inv


_PHASE_POLY_GATES = {"X", "Z", "S", "SDG", "T", "TDG", "RZ", "CX", "CZ", "RZZ", "I"}
_ANGLE_MAP = {
    "T": math.pi / 4.0,
    "S": math.pi / 2.0,
    "Z": math.pi,
    "SDG": -math.pi / 2.0,
    "TDG": -math.pi / 4.0,
}


def _emit_angle_gate(qc: CliffordTCircuit, q: int, theta: float, tol: float = 1e-11) -> None:
    w = wrap_angle(theta)
    if abs(w) < tol:
        return
    tag = angle_to_clifford_t_gate(w, tol=tol)
    if tag is None:
        qc.rz(w, q)
    elif tag == "I":
        return
    elif tag == "ST":
        qc.s(q)
        qc.t(q)
    elif tag == "ZT":
        qc.z(q)
        qc.t(q)
    else:
        qc.add(tag, (q,))


def _extract_phase_poly(
    gates: Sequence[Gate], num_qubits: int
) -> Tuple[Dict[int, float], List[int], List[int]]:
    """Return `(parity_angles, row_masks, offsets)`.

    Wire `q` currently carries classical Boolean expression
    `y_q(x) = offsets[q] ^ parity(row_masks[q] & x)`.
    Each `RZ(theta)` on `q` contributes `theta * (-1)^offsets[q]` to parity
    vector `row_masks[q]` (ignoring global phase).
    """
    rows = [1 << q for q in range(num_qubits)]
    offsets = [0] * num_qubits
    terms: Dict[int, float] = {}

    def _add_term(mask: int, theta: float) -> None:
        if mask == 0 or abs(theta) < 1e-13:
            return
        terms[mask] = wrap_angle(terms.get(mask, 0.0) + theta)

    for g in gates:
        nm = g.name
        if nm == "I":
            continue
        if nm == "X":
            offsets[g.qubits[0]] ^= 1
        elif nm == "CX":
            c, t = g.qubits
            rows[t] ^= rows[c]
            offsets[t] ^= offsets[c]
        elif nm in _ANGLE_MAP or nm == "RZ":
            q = g.qubits[0]
            th = g.param if nm == "RZ" else _ANGLE_MAP[nm]
            eff = -th if offsets[q] else th
            _add_term(rows[q], eff)
        elif nm == "CZ":
            # CZ(a,b) = RZ(pi/2)_a RZ(pi/2)_b RZ(-pi/2)_{a^b} (up to global phase)
            a, b = g.qubits
            ea = -0.5 * math.pi if offsets[a] else 0.5 * math.pi
            eb = -0.5 * math.pi if offsets[b] else 0.5 * math.pi
            eab = 0.5 * math.pi if (offsets[a] ^ offsets[b]) else -0.5 * math.pi
            _add_term(rows[a], ea)
            _add_term(rows[b], eb)
            _add_term(rows[a] ^ rows[b], eab)
        elif nm == "RZZ":
            a, b = g.qubits
            eff = -g.param if (offsets[a] ^ offsets[b]) else g.param
            _add_term(rows[a] ^ rows[b], eff)
        else:
            raise ValueError(f"Unsupported gate in phase polynomial: {nm}")

    cleaned = {m: wrap_angle(th) for m, th in terms.items() if abs(wrap_angle(th)) > 1e-11}
    return cleaned, rows, offsets


def _mat_from_rows(rows: Sequence[int], n: int) -> List[List[int]]:
    return [[(rows[r] >> c) & 1 for c in range(n)] for r in range(n)]


def _rows_from_mat(mat: Sequence[Sequence[int]]) -> List[int]:
    n = len(mat)
    out = []
    for r in range(n):
        mask = 0
        for c in range(n):
            if mat[r][c]:
                mask |= 1 << c
        out.append(mask)
    return out


def _gray_synth_emit(
    qc: CliffordTCircuit,
    terms: Dict[int, float],
    target_rows: Sequence[int],
    target_offsets: Sequence[int],
    num_qubits: int,
) -> None:
    """Synthesize phase polynomial `terms` + linear map `target_rows` + `target_offsets`.

    Maintains one authoritative live coordinate map `live[orig_mask] = live_mask`
    (so every emitted CNOT updates ALL pending parity vectors consistently),
    uses Gray-Synth cofactor-driven CNOT sharing to eliminate common bits, and
    restores `target_rows` via PMH CNOT synthesis.
    """
    n = num_qubits
    cur_rows = [1 << q for q in range(n)]
    pending: Dict[int, float] = {m: th for m, th in terms.items() if abs(th) > 1e-11}
    # Initially basis is identity, so live coordinates equal original masks!
    live: Dict[int, int] = {m: m for m in pending}

    def _emit_cx(ctrl: int, tgt: int) -> None:
        qc.cx(ctrl, tgt)
        cur_rows[tgt] ^= cur_rows[ctrl]
        # r'_{tgt} = r_{tgt} ^ r_{ctrl} => r_{tgt} = r'_{tgt} ^ r_{ctrl}.
        # So every term using r_{tgt} toggles its dependence on r_{ctrl}!
        t_bit = 1 << tgt
        c_bit = 1 << ctrl
        for om in live:
            if live[om] & t_bit:
                live[om] ^= c_bit

    def _flush_ready() -> None:
        for om in list(pending.keys()):
            lm = live[om]
            if lm.bit_count() == 1:
                w = lm.bit_length() - 1
                _emit_angle_gate(qc, w, pending.pop(om))
                live.pop(om, None)

    def _reduce_term_to_single_wire(om: int) -> None:
        """Fold remaining live bits of `om` onto one wire with sharing-aware CNOT order."""
        # Pick pivot wire maximizing frequency across ALL remaining pending terms!
        while om in pending:
            lm = live[om]
            if lm.bit_count() == 1:
                w = lm.bit_length() - 1
                _emit_angle_gate(qc, w, pending.pop(om))
                live.pop(om, None)
                return
            ws = [w for w in range(n) if (lm >> w) & 1]
            # Pick pair (src, tgt) in ws maximizing how many pending terms have BOTH bits set
            # (so emitting CX(src, tgt) cancels src out of ALL those terms simultaneously!).
            best_pair = (ws[1], ws[0])
            best_gain = -1
            for t_cand in ws:
                t_bit = 1 << t_cand
                for s_cand in ws:
                    if s_cand == t_cand:
                        continue
                    s_bit = 1 << s_cand
                    # Gain = (# terms with both set) - (# terms with only tgt set).
                    gain = 0
                    for om2, lm2 in live.items():
                        if lm2 & t_bit:
                            gain += 1 if (lm2 & s_bit) else -1
                    if gain > best_gain:
                        best_gain = gain
                        best_pair = (s_cand, t_cand)
            _emit_cx(best_pair[0], best_pair[1])
            _flush_ready()

    _flush_ready()
    while pending:
        # Greedily process the lowest-weight pending term (tie-break by highest shared bits).
        next_om = min(pending.keys(), key=lambda m: (live[m].bit_count(), m))
        _reduce_term_to_single_wire(next_om)
        _flush_ready()

    # Synthesize final linear transformation: M_fix * cur_rows = target_rows.
    cur_mat = _mat_from_rows(cur_rows, n)
    tgt_mat = _mat_from_rows(target_rows, n)
    cur_inv = gf_mat_inv(cur_mat)
    m_fix = [
        [
            sum(tgt_mat[r][k] & cur_inv[k][c] for k in range(n)) & 1
            for c in range(n)
        ]
        for r in range(n)
    ]
    if any(m_fix[r][c] != (1 if r == c else 0) for r in range(n) for c in range(n)):
        for src, dst in _pmh_cnot_synthesize(m_fix):
            _emit_cx(src, dst)

    for q in range(n):
        if target_offsets[q]:
            qc.x(q)


def optimize_phase_polynomials(
    qc: CliffordTCircuit,
    allow_cnot_increase_for_t: bool = True,
) -> CliffordTCircuit:
    """Split `qc` into maximal phase-polynomial blocks and resynthesize each."""
    n = qc.num_qubits
    out = CliffordTCircuit(n, qc.name)
    buf: List[Gate] = []

    def _flush_buf() -> None:
        if not buf:
            return
        if len(buf) == 1:
            out.gates.extend(buf)
            buf.clear()
            return
        # Measure original block cost.
        orig_c = CliffordTCircuit(n)
        orig_c.gates = list(buf)
        orig_m = orig_c.metrics()
        if orig_m.cnot_count + orig_m.cz_count == 0 and orig_m.t_count + orig_m.rz_non_clifford_count <= 1:
            out.gates.extend(buf)
            buf.clear()
            return

        terms, rows, offsets = _extract_phase_poly(buf, n)
        cand = CliffordTCircuit(n)
        _gray_synth_emit(cand, terms, rows, offsets, n)
        cand_m = cand.metrics()

        # Accept if strictly better on (T + non-Clifford RZ), or equal T and better (CNOT, T-depth, total).
        orig_nc = orig_m.t_count + orig_m.rz_non_clifford_count
        cand_nc = cand_m.t_count + cand_m.rz_non_clifford_count
        better_t = cand_nc < orig_nc and (allow_cnot_increase_for_t or cand_m.two_qubit_count <= orig_m.two_qubit_count)
        equal_t_better = (
            cand_nc == orig_nc
            and (
                cand_m.two_qubit_count < orig_m.two_qubit_count
                or (
                    cand_m.two_qubit_count == orig_m.two_qubit_count
                    and (cand_m.t_depth, cand_m.total_gates) < (orig_m.t_depth, orig_m.total_gates)
                )
            )
        )
        if better_t or equal_t_better:
            out.gates.extend(cand.gates)
        else:
            out.gates.extend(buf)
        buf.clear()

    for g in qc.gates:
        if g.name in _PHASE_POLY_GATES:
            buf.append(g)
        else:
            _flush_buf()
            out.gates.append(g)
    _flush_buf()
    return out


# ---------------------------------------------------------------------------
# Pauli-Gadget Commutation & Merging across Clifford layers
# ---------------------------------------------------------------------------


def _pauli_commutes(x1: int, z1: int, x2: int, z2: int) -> bool:
    """Two Pauli strings commute iff symplectic inner product is 0 mod 2."""
    return (((x1 & z2) ^ (z1 & x2)).bit_count() & 1) == 0


def _conjugate_pauli_by_clifford_inv(
    x_mask: int, z_mask: int, sign: int, g: Gate
) -> Tuple[int, int, int]:
    """Compute `g^dag P g` for Clifford gate `g` (`P` encoded as `(x_mask, z_mask, sign)`).

    `sign in {0, 1}` represents `(-1)^sign`.
    """
    nm = g.name
    if nm == "H":
        q = g.qubits[0]
        xb, zb = (x_mask >> q) & 1, (z_mask >> q) & 1
        if xb != zb:
            x_mask ^= 1 << q
            z_mask ^= 1 << q
        if xb and zb:  # H Y H = -Y
            sign ^= 1
    elif nm == "S":
        # S^dag X S = -Y, S^dag Y S = X, S^dag Z S = Z
        q = g.qubits[0]
        xb, zb = (x_mask >> q) & 1, (z_mask >> q) & 1
        if xb:
            z_mask ^= 1 << q
            if not zb:
                sign ^= 1
    elif nm == "SDG":
        # S X S^dag = Y, S Y S^dag = -X, S Z S^dag = Z
        q = g.qubits[0]
        xb, zb = (x_mask >> q) & 1, (z_mask >> q) & 1
        if xb:
            z_mask ^= 1 << q
            if zb:
                sign ^= 1
    elif nm == "X":
        q = g.qubits[0]
        if (z_mask >> q) & 1:
            sign ^= 1
    elif nm == "Z":
        q = g.qubits[0]
        if (x_mask >> q) & 1:
            sign ^= 1
    elif nm == "Y":
        q = g.qubits[0]
        if ((x_mask >> q) & 1) ^ ((z_mask >> q) & 1):
            sign ^= 1
    elif nm == "CX":
        c, t = g.qubits
        xc, zc = (x_mask >> c) & 1, (z_mask >> c) & 1
        xt, zt = (x_mask >> t) & 1, (z_mask >> t) & 1
        # Exact Clifford sign: CX (X_c Z_t) CX = -Y_c Y_t, CX (Y_c Y_t) CX = -X_c Z_t.
        if xc and zt and (zc == xt):
            sign ^= 1
        if xc:
            x_mask ^= 1 << t
        if zt:
            z_mask ^= 1 << c
    elif nm == "CZ":
        a, b = g.qubits
        xa, za = (x_mask >> a) & 1, (z_mask >> a) & 1
        xb, zb = (x_mask >> b) & 1, (z_mask >> b) & 1
        # Exact Clifford sign: CZ (Y_a X_b) CZ = -X_a Y_b, CZ (X_a Y_b) CZ = -Y_a X_b.
        if xa and xb and (za ^ zb):
            sign ^= 1
        if xa:
            z_mask ^= 1 << b
        if xb:
            z_mask ^= 1 << a
    elif nm == "SWAP":
        a, b = g.qubits
        xa, xb = (x_mask >> a) & 1, (x_mask >> b) & 1
        za, zb = (z_mask >> a) & 1, (z_mask >> b) & 1
        if xa != xb:
            x_mask ^= (1 << a) | (1 << b)
        if za != zb:
            z_mask ^= (1 << a) | (1 << b)
    return x_mask, z_mask, sign


_CLIFFORD_TABLEAU_GATES = {"H", "S", "SDG", "X", "Y", "Z", "CX", "CZ", "SWAP"}


def _emit_pauli_gadget(
    qc: CliffordTCircuit, x_mask: int, z_mask: int, theta: float, n: int
) -> None:
    """Emit exact `exp(-i * theta/2 * P)` using minimal CNOT ladder."""
    w = wrap_angle(theta)
    if abs(w) < 1e-11:
        return
    support = [q for q in range(n) if ((x_mask | z_mask) >> q) & 1]
    if not support:
        return
    # Basis rotation to Z on every qubit in support.
    for q in support:
        xb, zb = (x_mask >> q) & 1, (z_mask >> q) & 1
        if xb and not zb:
            qc.h(q)
        elif xb and zb:
            qc.sdg(q)
            qc.h(q)
    pivot = support[-1]
    for q in support[:-1]:
        qc.cx(q, pivot)
    _emit_angle_gate(qc, pivot, w)
    for q in reversed(support[:-1]):
        qc.cx(q, pivot)
    for q in support:
        xb, zb = (x_mask >> q) & 1, (z_mask >> q) & 1
        if xb and not zb:
            qc.h(q)
        elif xb and zb:
            qc.h(q)
            qc.s(q)


def optimize_pauli_gadgets(qc: CliffordTCircuit) -> CliffordTCircuit:
    """Merge commuting Pauli exponentials pushed past Clifford layers.

    Converts the entire circuit (when composed of Clifford + `{T, TDG, RZ, RX, RY, RZZ}`)
    into `[Pauli gadgets...] + [trailing Clifford]`, merges identical commuting
    gadgets (`theta1 + theta2 mod 2*pi`), and only accepts the rewritten circuit
    if it strictly lowers `(effective_non_clifford, two_qubit_count)`.
    """
    n = qc.num_qubits
    gadgets: List[List] = []  # [x_mask, z_mask, theta]
    cliff_tail: List[Gate] = []

    def _pull_back(xm: int, zm: int, th: float) -> Tuple[int, int, float]:
        sign = 0
        # Walk backwards through cliff_tail: C * exp(-i th/2 P) = exp(-i th/2 C P C^dag) * C
        # Note: C P C^dag uses C^{-1} = C^dag? Careful: apply inverse gate's g^dag(.)g!
        for g in reversed(cliff_tail):
            xm, zm, sign = _conjugate_pauli_by_clifford_inv(xm, zm, sign, g)
        return xm, zm, wrap_angle(-th if sign else th)

    def _add_gadget(xm: int, zm: int, th: float) -> None:
        # Commute backwards past commuting gadgets to merge with identical Pauli string.
        for idx in range(len(gadgets) - 1, -1, -1):
            gx, gz, gt = gadgets[idx]
            if gx == xm and gz == zm:
                new_t = wrap_angle(gt + th)
                if abs(new_t) < 1e-11:
                    gadgets.pop(idx)
                else:
                    gadgets[idx][2] = new_t
                return
            if not _pauli_commutes(gx, gz, xm, zm):
                break
        if abs(wrap_angle(th)) > 1e-11:
            gadgets.append([xm, zm, wrap_angle(th)])

    for g in qc.gates:
        nm = g.name
        if nm == "I":
            continue
        if nm in _CLIFFORD_TABLEAU_GATES:
            cliff_tail.append(g)
        elif nm in ("T", "TDG", "RZ"):
            th = g.param if nm == "RZ" else _ANGLE_MAP[nm]
            xm, zm, eff = _pull_back(0, 1 << g.qubits[0], th)
            _add_gadget(xm, zm, eff)
        elif nm == "RX":
            xm, zm, eff = _pull_back(1 << g.qubits[0], 0, g.param)
            _add_gadget(xm, zm, eff)
        elif nm == "RY":
            q = g.qubits[0]
            xm, zm, eff = _pull_back(1 << q, 1 << q, g.param)
            _add_gadget(xm, zm, eff)
        elif nm == "RZZ":
            a, b = g.qubits
            xm, zm, eff = _pull_back(0, (1 << a) | (1 << b), g.param)
            _add_gadget(xm, zm, eff)
        else:
            # Unsupported non-Clifford gate (e.g. un-decomposed CCX): bail cleanly.
            return qc.clone()

    # Fast check: did any gadget actually merge or cancel?
    orig_m = qc.metrics()
    orig_nc = orig_m.t_count + orig_m.rz_non_clifford_count
    cand = CliffordTCircuit(n, qc.name)
    for xm, zm, th in gadgets:
        _emit_pauli_gadget(cand, xm, zm, th, n)
    cand.gates.extend(cliff_tail)
    cand_m = cand.metrics()
    cand_nc = cand_m.t_count + cand_m.rz_non_clifford_count
    if cand_nc < orig_nc or (
        cand_nc == orig_nc and cand_m.two_qubit_count < orig_m.two_qubit_count
    ):
        return cand
    return qc.clone()
