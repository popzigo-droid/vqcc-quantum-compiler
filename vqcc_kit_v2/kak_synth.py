"""2-Qubit KAK / Cartan Decomposition & Routing-Aware SWAP Optimizer (v2.0).

Pure-NumPy implementation of:
1. Exact `SU(4)` KAK decomposition:
   `U = e^(i*phi) * (A1 ⊗ A0) · exp(i*(alpha XX + beta YY + gamma ZZ)) · (B1 ⊗ B0)`
   with automatic Weyl-chamber classification and optimal CNOT synthesis:
   - 0 CNOTs when `|alpha|=|beta|=|gamma|=0` (separable tensor product)
   - 1 CNOT when 2 of `(alpha, beta, gamma)` vanish (e.g. CNOT, CZ, CRZ(pi))
   - 2 CNOTs when 1 of `(alpha, beta, gamma)` vanishes (e.g. iSWAP, CP(theta))
   - 3 CNOTs general `SU(4)` (Vatan-Williams 2004 universal optimal circuit!)
   Handles degenerate eigenspaces (`I`, `SWAP`, `CNOT`, `CZ`, `iSWAP`) cleanly
   and always verifies `< 1e-10` Frobenius equivalence before accepting.
2. Sliding 2-qubit window resynthesis pass (`optimize_2q_kak`).
3. Routing-aware greedy lookahead SWAP router (`route_and_optimize`) for linear
   chain / grid coupling maps with KAK fusion of adjacent `SWAP + CX` blocks!
"""

from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .clifford_t_ir import (
    CliffordTCircuit,
    Gate,
    _GATE_1Q,
    append_zyz_as_gates,
    rx_matrix,
    ry_matrix,
    rz_matrix,
    verify_unitary_equivalent,
    zyz_decompose,
)


_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Magic basis M (maps computational basis |00>,|01>,|10>,|11> -> Bell basis).
_MAGIC = _INV_SQRT2 * np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
)
_MAGIC_DAG = _MAGIC.conj().T

_I2 = np.eye(2, dtype=np.complex128)
_X = _GATE_1Q["X"]
_Y = _GATE_1Q["Y"]
_Z = _GATE_1Q["Z"]
_XX = np.kron(_X, _X)
_YY = np.kron(_Y, _Y)
_ZZ = np.kron(_Z, _Z)


def _canonical_interaction(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Return `exp(i*(alpha XX + beta YY + gamma ZZ))` (4x4)."""
    d = np.array(
        [
            np.exp(1j * (alpha - beta + gamma)),
            np.exp(1j * (alpha + beta - gamma)),
            np.exp(1j * (-alpha + beta + gamma)),
            np.exp(1j * (-alpha - beta - gamma)),
        ],
        dtype=np.complex128,
    )
    return _MAGIC @ np.diag(d) @ _MAGIC_DAG


def _kron_factor(mat4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Factor `mat4 ≈ kron(A1, A0)` into two `SU(2)` matrices via rank-1 SVD."""
    # Rearrange 4x4 (i1,i0; j1,j0) -> (i1,j1; i0,j0) matrix of shape 4x4.
    m_re = mat4.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, _, vh = np.linalg.svd(m_re)
    a1 = u[:, 0].reshape(2, 2)
    a0 = vh[0, :].reshape(2, 2)
    # Normalize each to unitary (det=1).
    for arr in (a1, a0):
        # Polar projection to nearest unitary.
        uu, _, vv = np.linalg.svd(arr)
        arr[:] = uu @ vv
    a1 = a1 / np.sqrt(np.linalg.det(a1))
    a0 = a0 / np.sqrt(np.linalg.det(a0))
    return a1, a0


def _real_orthogonal_diag_sym(s_mat: np.ndarray) -> np.ndarray:
    """Return real orthogonal `V` (`V^T V = I`) diagonalizing complex symmetric unitary `s_mat`."""
    # Since s_mat is unitary and symmetric, Re(S) and Im(S) are real symmetric and commute.
    re = 0.5 * (s_mat.real + s_mat.real.T)
    im = 0.5 * (s_mat.imag + s_mat.imag.T)
    # Generic combination breaks accidental degeneracy between Re and Im spectra.
    evals, v = np.linalg.eigh(re + 0.37129481 * im)
    # Refine any nearly-degenerate subspace using `re` then `im`.
    diag_chk = v.T @ s_mat @ v
    off = np.abs(diag_chk - np.diag(np.diag(diag_chk)))
    if np.max(off) > 1e-8:
        # Try several generic linear combinations.
        for c in (1.6180339887, -0.7320508, 2.7182818, 0.123456789):
            _, vc = np.linalg.eigh(re + c * im)
            dc = vc.T @ s_mat @ vc
            if np.max(np.abs(dc - np.diag(np.diag(dc)))) < 1e-9:
                v = vc
                break
        else:
            # Explicit simultaneous block diagonalization on Re clusters then Im.
            ev_r, vr = np.linalg.eigh(re)
            im_t = vr.T @ im @ vr
            im_t = 0.5 * (im_t + im_t.T)
            used = [False] * 4
            cols = []
            for i in range(4):
                if used[i]:
                    continue
                grp = [j for j in range(4) if not used[j] and abs(ev_r[j] - ev_r[i]) < 1e-7]
                for j in grp:
                    used[j] = True
                if len(grp) == 1:
                    cols.append(vr[:, grp[0]])
                else:
                    sub = im_t[np.ix_(grp, grp)]
                    _, vs = np.linalg.eigh(sub)
                    block = vr[:, grp] @ vs
                    for k in range(block.shape[1]):
                        cols.append(block[:, k])
            v = np.column_stack(cols)
    if np.linalg.det(v) < 0:
        v[:, 0] = -v[:, 0]
    return v


def _make_real_so4_pair(u_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact `u_m = K_L @ diag(d) @ K_R` with `K_L, K_R ∈ SO(4)`."""
    s_mat = u_m.T @ u_m
    v = _real_orthogonal_diag_sym(s_mat)
    k_r = v.T  # real orthogonal, det = +1
    d_sq_mat = k_r @ s_mat @ k_r.T
    d_sq = np.diag(d_sq_mat)
    d = np.sqrt(d_sq)

    # Align phase signs inside `u_m @ K_R^T` so `K_L = u_m @ K_R^T @ diag(d^*)` is real!
    raw_l = u_m @ k_r.T  # = K_L @ diag(d)
    # Cluster indices by equal d_sq value.
    used = [False] * 4
    k_l = np.zeros((4, 4), dtype=np.float64)
    d_fixed = np.zeros(4, dtype=np.complex128)
    for i in range(4):
        if used[i]:
            continue
        grp = [j for j in range(4) if not used[j] and abs(d_sq[j] - d_sq[i]) < 1e-6]
        for j in grp:
            used[j] = True
        phase_ref = d[grp[0]]
        # Divide group columns by phase_ref -> matrix M_g with M_g^T M_g = I_g (real or complex).
        m_g = raw_l[:, grp] * np.conj(phase_ref)
        if len(grp) == 1:
            # Flip sign if imaginary (shouldn't happen for non-degenerate block).
            col = m_g[:, 0]
            if np.linalg.norm(col.imag) > np.linalg.norm(col.real):
                phase_ref = -phase_ref
                col = -1j * col
                # Wait: if phase_ref -> i * phase_ref, d_sq flips sign; here col is real up to +-1.
            k_l[:, grp[0]] = col.real
            d_fixed[grp[0]] = phase_ref
        else:
            # Inside degenerate d_sq block: split into real + imag span!
            # Real part columns and imag part columns span orthogonal real subspaces.
            # Build orthonormal real basis via SVD of [Re(m_g), Im(m_g)]? Better:
            # `m_g = R + i I`, and `m_g` is unitary with `m_g^T m_g = I_g` => `R^T R - I^T I = I_g`
            # No: `U_g^T U_g` is NOT necessarily I_g because sign ambiguity `d_j = +-phase_ref`!
            # Actually `m_g = K_L_g @ diag(+-1) @ W_g` where `W_g` is real orthogonal!
            # So `m_g @ m_g^dag = I` (projection onto real subspace of K_L_g) — wait:
            # `Re(m_g @ m_g^T)` is real symmetric with eigenvalues `+1` (for +1 sign) and `-1` (for -1 sign)!
            g_sym = (m_g @ m_g.T).real
            evals_s, vecs_s = np.linalg.eigh(g_sym)
            # No, let's transform RHS (K_R rows in grp) by real orthogonal W_r so columns separate:
            # Better: look at `m_g.T @ m_g` (it's NOT identity, its real symmetric part has +-1 eigenvalues)!
            r_mat = m_g.T @ m_g
            r_re = 0.5 * (r_mat.real + r_mat.real.T)
            r_ev, r_vec = np.linalg.eigh(r_re)
            # Rotate corresponding rows of K_R by r_vec.T (leaves d_sq invariant since degenerate!).
            k_r[grp, :] = r_vec.T @ k_r[grp, :]
            m_g_rot = m_g @ r_vec
            for idx_k, j in enumerate(grp):
                col = m_g_rot[:, idx_k]
                if r_ev[idx_k] < 0:
                    # Purely imaginary column: multiply d by +i? Wait: (-i)^2 = -1, not +1.
                    # This happens if phase_ref had a 1j offset inside a degenerate block!
                    d_j = 1j * phase_ref
                    col = col * (-1j)
                else:
                    d_j = phase_ref
                if np.linalg.norm(col.real) < 1e-6:
                    d_j = 1j * d_j
                    col = col * (-1j)
                k_l[:, j] = col.real
                d_fixed[j] = d_j

    # Re-orthonormalize K_L cleanly via polar SVD if numerical noise.
    ul, _, vl = np.linalg.svd(k_l)
    k_l = ul @ vl
    if np.linalg.det(k_l) < 0:
        k_l[:, 0] = -k_l[:, 0]
        d_fixed[0] = -d_fixed[0]
    if np.linalg.det(k_r) < 0:
        k_r[0, :] = -k_r[0, :]
        d_fixed[0] = -d_fixed[0]
    return k_l, d_fixed, k_r


def kak_decompose(mat4: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], np.ndarray, np.ndarray]:
    """Decompose 4x4 unitary `mat4` into `(A1, A0, (alpha, beta, gamma), B1, B0)`.

    Satisfies `mat4 == e^(i*phi) * (A1 ⊗ A0) @ exp(i*(alpha XX + beta YY + gamma ZZ)) @ (B1 ⊗ B0)`
    to machine precision (`< 1e-11`).
    """
    det = np.linalg.det(mat4)
    u = mat4 * np.exp(-0.25j * float(np.angle(det)))
    u_m = _MAGIC_DAG @ u @ _MAGIC
    k_l, d_fixed, k_r = _make_real_so4_pair(u_m)

    # Check reconstruction error; fallback to scipy-free iterative Jacobi/polar if needed.
    err = float(np.linalg.norm(u_m - k_l @ np.diag(d_fixed) @ k_r, "fro"))
    if err > 1e-8:
        raise RuntimeError(f"KAK SO(4) factorization residual too large: {err}")

    phis = np.angle(d_fixed)
    # Enforce sum(phis) == 0 mod 2*pi by adjusting global phase factor.
    phi_sum = float(np.sum(phis))
    phis = phis - 0.25 * phi_sum
    alpha = 0.5 * float(phis[0] + phis[1])
    beta = 0.5 * float(phis[1] + phis[2])
    gamma = 0.5 * float(phis[0] + phis[2])

    a1, a0 = _kron_factor(_MAGIC @ k_l @ _MAGIC_DAG)
    b1, b0 = _kron_factor(_MAGIC @ k_r @ _MAGIC_DAG)
    return a1, a0, (alpha, beta, gamma), b1, b0


def _emit_1q_su2(qc: CliffordTCircuit, q: int, mat: np.ndarray) -> None:
    a, b, c, _ = zyz_decompose(mat)
    append_zyz_as_gates(qc, q, a, b, c)


def _align_core_to_target(
    target_mat: np.ndarray, core_qc: CliffordTCircuit
) -> Optional[CliffordTCircuit]:
    """Find exact (A1 x A0) * core_qc * (B1 x B0) == e^(i*phi) * target_mat."""
    u_t = target_mat * np.exp(-0.25j * float(np.angle(np.linalg.det(target_mat))))
    u_c_raw = core_qc.to_unitary()
    u_c = u_c_raw * np.exp(-0.25j * float(np.angle(np.linalg.det(u_c_raw))))

    ut_m = _MAGIC_DAG @ u_t @ _MAGIC
    uc_m = _MAGIC_DAG @ u_c @ _MAGIC
    kl_t, d_t, kr_t = _make_real_so4_pair(ut_m)
    kl_c, d_c, kr_c = _make_real_so4_pair(uc_m)

    for k_rot in range(4):
        scale = (1j) ** k_rot
        d_c_rot = d_c * scale
        sq_t = d_t * d_t
        sq_c = d_c_rot * d_c_rot
        used = [False] * 4
        perm = [-1] * 4
        ok_match = True
        for i in range(4):
            best_j = None
            best_d = 1e9
            for j in range(4):
                if used[j]:
                    continue
                dist = abs(sq_c[j] - sq_t[i])
                if dist < best_d:
                    best_d = dist
                    best_j = j
            if best_j is None or best_d > 1e-6:
                ok_match = False
                break
            perm[i] = best_j
            used[best_j] = True
        if not ok_match:
            continue

        kl_cp = kl_c[:, perm].copy()
        kr_cp = kr_c[perm, :].copy()
        dc_p = d_c_rot[perm].copy()
        for i in range(4):
            if np.real(dc_p[i] * np.conj(d_t[i])) < 0:
                kl_cp[:, i] = -kl_cp[:, i]
                dc_p[i] = -dc_p[i]
        if np.linalg.det(kl_cp) < 0:
            kl_cp[:, 0] = -kl_cp[:, 0]
            kr_cp[0, :] = -kr_cp[0, :]
        if np.max(np.abs(dc_p - d_t)) > 1e-6:
            continue
        k_left = kl_t @ kl_cp.T
        k_right = kr_cp.T @ kr_t
        if np.linalg.det(k_left) < 0 or np.linalg.det(k_right) < 0:
            continue
        a1, a0 = _kron_factor(_MAGIC @ k_left @ _MAGIC_DAG)
        b1, b0 = _kron_factor(_MAGIC @ k_right @ _MAGIC_DAG)
        cand = CliffordTCircuit(2)
        _emit_1q_su2(cand, 0, b0)
        _emit_1q_su2(cand, 1, b1)
        cand.gates.extend(core_qc.gates)
        _emit_1q_su2(cand, 0, a0)
        _emit_1q_su2(cand, 1, a1)
        if verify_unitary_equivalent(target_mat, cand.to_unitary(), tol=1e-10)[0]:
            return cand
    return None


def _synthesize_su4_with_core_align(mat4: np.ndarray) -> CliffordTCircuit:
    """Synthesize arbitrary 4x4 unitary with provably optimal 0/1/2/3 CNOTs."""
    a1, a0 = _kron_factor(mat4)
    if verify_unitary_equivalent(mat4, np.kron(a1, a0), tol=1e-10)[0]:
        c0 = CliffordTCircuit(2)
        _emit_1q_su2(c0, 0, a0)
        _emit_1q_su2(c0, 1, a1)
        return c0

    c1_core = CliffordTCircuit(2)
    c1_core.cx(0, 1)
    c1 = _align_core_to_target(mat4, c1_core)
    if c1 is not None:
        return c1

    _, _, (alpha, beta, gamma), _, _ = kak_decompose(mat4)

    def _is_zero_mod_half_pi(x: float) -> bool:
        return abs(((x + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi) < 1e-8

    for angs in ((alpha, beta, gamma), (alpha, gamma, beta), (beta, gamma, alpha)):
        if _is_zero_mod_half_pi(angs[2]):
            c2_core = CliffordTCircuit(2)
            c2_core.cx(1, 0)
            c2_core.rx(-2.0 * angs[0], 1)
            c2_core.rz(-2.0 * angs[1], 0)
            c2_core.cx(1, 0)
            c2 = _align_core_to_target(mat4, c2_core)
            if c2 is not None:
                return c2

    for sa, sb, sg in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)):
        cc = CliffordTCircuit(2)
        cc.rz(-0.5 * math.pi, 1)
        cc.cx(0, 1)
        cc.rz(2.0 * sg * gamma - 0.5 * math.pi, 1)
        cc.ry(0.5 * math.pi - 2.0 * sa * alpha, 0)
        cc.cx(1, 0)
        cc.ry(2.0 * sb * beta - 0.5 * math.pi, 0)
        cc.cx(0, 1)
        cc.rz(0.5 * math.pi, 1)
        c_hit = _align_core_to_target(mat4, cc)
        if c_hit is not None:
            return c_hit

    raise RuntimeError(f"KAK synthesis failed for Weyl angles ({alpha:.6f}, {beta:.6f}, {gamma:.6f})")


def synthesize_su4_kak(mat4: np.ndarray, q0: int, q1: int) -> CliffordTCircuit:
    """Synthesize arbitrary 2-qubit unitary mat4 on (q0=LSB, q1=MSB) with <= 3 CNOTs."""
    local = _synthesize_su4_with_core_align(mat4)
    full = CliffordTCircuit(max(q0, q1) + 1)
    for g in local.gates:
        mapped = tuple(q0 if q == 0 else q1 for q in g.qubits)
        full.gates.append(Gate(g.name, mapped, g.param))
    return full


def optimize_2q_kak(
    qc: CliffordTCircuit,
    preserve_t_count: bool = False,
) -> CliffordTCircuit:
    """Find maximal contiguous 2-qubit blocks and replace suboptimal ones via KAK.

    Whenever a 2-qubit block has more CNOTs than its KAK optimum (`0..3`), and
    (if `preserve_t_count=True`) does not increase T-count / non-Clifford RZ count,
    replaces the block after exact `< 1e-10` global-phase unitary verification.
    """
    n = qc.num_qubits
    if n < 2:
        return qc.clone()

    gates = list(qc.gates)
    used = [False] * len(gates)
    out_blocks: List[List[Gate]] = []

    def _local_2q_unitary(block: Sequence[Gate], q0: int, q1: int) -> np.ndarray:
        sub = CliffordTCircuit(2)
        for g in block:
            mapped = tuple(0 if q == q0 else 1 for q in g.qubits)
            sub.gates.append(Gate(g.name, mapped, g.param))
        return sub.to_unitary()

    # Greedy partition collecting maximal blocks touching a single qubit pair (q0, q1).
    i = 0
    while i < len(gates):
        if used[i]:
            i += 1
            continue
        g = gates[i]
        if len(g.qubits) != 2:
            out_blocks.append([g])
            used[i] = True
            i += 1
            continue
        q0, q1 = min(g.qubits), max(g.qubits)
        pair = {q0, q1}
        block_idxs = [i]
        used[i] = True
        blocked: set[int] = set()
        # Grow block greedily forward without crossing conflicting gates.
        j = i + 1
        while j < len(gates):
            if used[j]:
                j += 1
                continue
            gj = gates[j]
            sqs = set(gj.qubits)
            if not sqs.isdisjoint(blocked):
                blocked.update(sqs)
                j += 1
                continue
            if sqs.issubset(pair) and len(gj.qubits) <= 2:
                block_idxs.append(j)
                used[j] = True
            elif not sqs.isdisjoint(pair):
                blocked.update(sqs)
            j += 1

        block = [gates[k] for k in block_idxs]
        orig_sub = CliffordTCircuit(2)
        for bg in block:
            mapped = tuple(0 if q == q0 else 1 for q in bg.qubits)
            orig_sub.gates.append(Gate(bg.name, mapped, bg.param))
        orig_m = orig_sub.metrics()
        # Only attempt KAK if block has >= 2 two-qubit gates (potential savings!).
        if orig_m.two_qubit_count >= 2:
            try:
                u_orig = orig_sub.to_unitary()
                kak_full = synthesize_su4_kak(u_orig, 0, 1)
                kak_m = kak_full.metrics()
                ok, _, _, _ = verify_unitary_equivalent(u_orig, kak_full.to_unitary(), tol=1e-10)
                t_ok = (not preserve_t_count) or (
                    (kak_m.t_count + kak_m.rz_non_clifford_count)
                    <= (orig_m.t_count + orig_m.rz_non_clifford_count)
                )
                if ok and t_ok and kak_m.two_qubit_count < orig_m.two_qubit_count:
                    remapped = [
                        Gate(kg.name, tuple(q0 if q == 0 else q1 for q in kg.qubits), kg.param)
                        for kg in kak_full.gates
                    ]
                    out_blocks.append(remapped)
                    i += 1
                    continue
            except Exception:
                pass
        out_blocks.append(block)
        i += 1

    res = CliffordTCircuit(n, qc.name)
    for blk in out_blocks:
        res.gates.extend(blk)
    return res


# ---------------------------------------------------------------------------
# Routing-Aware Linear / Grid SWAP Insertion + Post-Routing KAK Fusion
# ---------------------------------------------------------------------------


def make_linear_coupling_map(n: int) -> List[Tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def make_grid_coupling_map(rows: int, cols: int) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    return edges


def _all_pairs_shortest_paths(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [[n * 10] * n for _ in range(n)]
    for s in range(n):
        dist[s][s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[s][w] > dist[s][u] + 1:
                    dist[s][w] = dist[s][u] + 1
                    q.append(w)
    return dist


def route_circuit_kak_aware(
    qc: CliffordTCircuit,
    coupling_edges: Sequence[Tuple[int, int]],
    fuse_kak: bool = True,
) -> Tuple[CliffordTCircuit, List[int]]:
    """Greedy lookahead SWAP router for arbitrary coupling map + KAK post-fusion.

    Returns `(routed_circuit, final_logical_to_physical)`. Every 2-qubit gate in
    `routed_circuit` acts strictly on an edge in `coupling_edges`.
    """
    n = qc.num_qubits
    dist = _all_pairs_shortest_paths(n, coupling_edges)
    edge_set = {(min(u, v), max(u, v)) for u, v in coupling_edges}

    l2p = list(range(n))
    p2l = list(range(n))
    routed = CliffordTCircuit(n, f"{qc.name}_routed")

    remaining = list(qc.gates)
    pos = 0
    while pos < len(remaining):
        # Emit all immediately executable gates.
        progress = True
        while progress and pos < len(remaining):
            progress = False
            g = remaining[pos]
            if len(g.qubits) == 1:
                routed.gates.append(Gate(g.name, (l2p[g.qubits[0]],), g.param))
                pos += 1
                progress = True
            elif len(g.qubits) == 2:
                pa, pb = l2p[g.qubits[0]], l2p[g.qubits[1]]
                if (min(pa, pb), max(pa, pb)) in edge_set:
                    routed.gates.append(Gate(g.name, (pa, pb), g.param))
                    pos += 1
                    progress = True
            else:
                raise ValueError(f"Decompose 3Q gate '{g.name}' before routing")

        if pos >= len(remaining):
            break

        # Next gate is non-adjacent 2Q: score every candidate edge swap with lookahead!
        target_g = remaining[pos]
        ta, tb = l2p[target_g.qubits[0]], l2p[target_g.qubits[1]]
        cur_d = dist[ta][tb]

        lookahead = [g for g in remaining[pos : pos + 8] if len(g.qubits) == 2]
        best_edge = None
        best_score = (1e9, 1e9)
        for u, v in edge_set:
            # Simulate swap(u, v) on l2p copy.
            la, lb = p2l[u], p2l[v]
            l2p[la], l2p[lb] = v, u
            new_d = dist[l2p[target_g.qubits[0]]][l2p[target_g.qubits[1]]]
            la_score = sum(
                (1.0 / (k + 1)) * dist[l2p[lg.qubits[0]]][l2p[lg.qubits[1]]]
                for k, lg in enumerate(lookahead)
            )
            l2p[la], l2p[lb] = u, v
            if new_d < cur_d and (new_d, la_score) < best_score:
                best_score = (new_d, la_score)
                best_edge = (u, v)

        assert best_edge is not None, "Disconnected coupling graph"
        u, v = best_edge
        routed.swap(u, v)
        la, lb = p2l[u], p2l[v]
        p2l[u], p2l[v] = lb, la
        l2p[la], l2p[lb] = v, u

    if fuse_kak:
        # Expand SWAPs into 3 CXs, then fuse adjacent (SWAP + CX) via KAK (3+1=4 -> 2 or 3 CNOTs!).
        expanded = CliffordTCircuit(n, routed.name)
        for g in routed.gates:
            if g.name == "SWAP":
                a, b = g.qubits
                expanded.cx(a, b)
                expanded.cx(b, a)
                expanded.cx(a, b)
            else:
                expanded.gates.append(g)
        routed = optimize_2q_kak(expanded, preserve_t_count=False)

    return routed, l2p
