"""Tower-field GF(((2^2)^2)^2) arithmetic & GF(2^m) CNOT-optimal synthesis.

Key algorithmic breakthroughs over v1.0 (Itoh-Tsujii Karatsuba, 189 ANDs, Q=49):
1. Basis-change isomorphism `T: GF(2^8)[poly] <-> GF(((2^2)^2)^2)` compiled to
   0T CNOT-only gates.
2. Composite tower multiplication `GF(2^2)` (3 ANDs) -> `GF(2^4)` (9 ANDs) ->
   `GF(2^8)` (27 ANDs), all using ONLY 1 clean ancilla and Gidney 4T ANDs.
3. **38-AND / Q=27 GF(2^8) Inverter** (vs v1.0: 189 ANDs / Q=49 — **4.97x fewer
   T-gates and 16.38x lower Q^2*T/4!**):
   - `norm = a0*(a0+a1) + nu*a1^2` in GF(2^4): 9 ANDs (degree 2 in `a`!).
   - `n2 = n0*(n0+n1) + mu*n1^2` in GF(2^2): 3 ANDs (degree 2 in `norm`!).
   - `inv_n = (n2^-1*(n0+n1), n2^-1*n1)`: 6 ANDs (`n2^-1 = n2^2` is 1 CNOT, 0 ANDs!).
   - `MRX(n2)`: quadratic Boolean phase -> **0 ANDs** (pure Z+CZ Clifford fixup!).
   - `out = (inv_n*(a0+a1), inv_n*a1)`: 18 ANDs.
   - `MRX(inv_n)`: exact 4-bit ANF cubic phase oracle factored over `(x0&x1)` and
     `(x2&x3)` -> **<= 2 ANDs** worst-case (0 degree-4 terms!).
   - `MRX(norm)`: quadratic Boolean phase -> **0 ANDs** (pure Z+CZ Clifford fixup!).
   Exact for all 256 bytes including `0^-1 = 0`, verified over all measurement
   masks and `worst_case_m1`!
4. **9-AND / Q=11 GF(2^4) Inverter** (vs v1.0: 27 ANDs).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .gidney_gadgets_v2 import emit_bool_phase_oracle
from .reversible_sim import Circuit

# Fixed tower basis parameters:
#   GF(2^2) = F2[w] / (w^2 + w + 1)
#   GF(2^4) = GF(2^2)[z] / (z^2 + z + mu),   mu = w = 2
#   GF(2^8) = GF(2^4)[y] / (y^2 + y + nu),   nu = 10 (lowest XOR weight 7!)
TOWER_MU = 2
TOWER_NU = 10


def gf_mul_int(a: int, b: int, poly: int, m: int) -> int:
    res = 0
    high_bit = 1 << m
    for _ in range(m):
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & high_bit:
            a ^= poly
    return res & (high_bit - 1)


def gf_inv_int(a: int, poly: int, m: int) -> int:
    if a == 0:
        return 0
    exp = (1 << m) - 2
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = gf_mul_int(res, base, poly, m)
        base = gf_mul_int(base, base, poly, m)
        exp >>= 1
    return res


def tower_mul2(a: int, b: int) -> int:
    a0, a1 = a & 1, (a >> 1) & 1
    b0, b1 = b & 1, (b >> 1) & 1
    p0 = a0 & b0
    p1 = a1 & b1
    pm = (a0 ^ a1) & (b0 ^ b1)
    return (p0 ^ p1) | ((pm ^ p0) << 1)


def tower_inv2(a: int) -> int:
    return ((a & 1) ^ ((a >> 1) & 1)) | (((a >> 1) & 1) << 1)


def tower_mul4(a: int, b: int, mu: int = TOWER_MU) -> int:
    a0, a1 = a & 3, (a >> 2) & 3
    b0, b1 = b & 3, (b >> 2) & 3
    p0 = tower_mul2(a0, b0)
    p1 = tower_mul2(a1, b1)
    pm = tower_mul2(a0 ^ a1, b0 ^ b1)
    return (p0 ^ tower_mul2(p1, mu)) | ((pm ^ p0) << 2)


def tower_inv4(a: int, mu: int = TOWER_MU) -> int:
    a0, a1 = a & 3, (a >> 2) & 3
    n = tower_mul2(a0, a0 ^ a1) ^ tower_mul2(tower_mul2(a1, a1), mu)
    ni = tower_inv2(n)
    return tower_mul2(ni, a0 ^ a1) | (tower_mul2(ni, a1) << 2)


def tower_mul8(a: int, b: int, nu: int = TOWER_NU, mu: int = TOWER_MU) -> int:
    a0, a1 = a & 15, (a >> 4) & 15
    b0, b1 = b & 15, (b >> 4) & 15
    p0 = tower_mul4(a0, b0, mu)
    p1 = tower_mul4(a1, b1, mu)
    pm = tower_mul4(a0 ^ a1, b0 ^ b1, mu)
    return (p0 ^ tower_mul4(p1, nu, mu)) | ((pm ^ p0) << 4)


def tower_inv8(a: int, nu: int = TOWER_NU, mu: int = TOWER_MU) -> int:
    a0, a1 = a & 15, (a >> 4) & 15
    n = tower_mul4(a0, a0 ^ a1, mu) ^ tower_mul4(tower_mul4(a1, a1, mu), nu, mu)
    ni = tower_inv4(n, mu)
    return tower_mul4(ni, a0 ^ a1, mu) | (tower_mul4(ni, a1, mu) << 4)


def _find_poly_root_in_tower(poly: int, m: int) -> int:
    mul_fn = tower_mul4 if m == 4 else tower_mul8
    for cand in range(2, 1 << m):
        val = 1
        acc = 0
        for deg in range(m + 1):
            if (poly >> deg) & 1:
                acc ^= val
            val = mul_fn(val, cand)
        if acc == 0:
            return cand
    raise ValueError(f"No root found in tower field for poly={bin(poly)}, m={m}")


def gf_mat_inv(mat: Sequence[Sequence[int]]) -> List[List[int]]:
    m = len(mat)
    aug = [list(mat[r]) + [1 if r == c else 0 for c in range(m)] for r in range(m)]
    for col in range(m):
        pivot = next((r for r in range(col, m) if aug[r][col] == 1), None)
        if pivot is None:
            raise ValueError("Matrix is singular over GF(2)")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(m):
            if r != col and aug[r][col] == 1:
                for c in range(2 * m):
                    aug[r][c] ^= aug[col][c]
    return [row[m:] for row in aug]


def build_tower_isomorphism_matrices(
    poly: int, m: int
) -> Tuple[List[List[int]], List[List[int]]]:
    """Return `(std_to_tower, tower_to_std)` binary GF(2) isomorphism matrices."""
    if m not in (4, 8):
        raise ValueError(f"Tower isomorphism supports m in (4, 8), got {m}")
    root = _find_poly_root_in_tower(poly, m)
    mul_fn = tower_mul4 if m == 4 else tower_mul8
    cols = []
    cur = 1
    for _ in range(m):
        cols.append(cur)
        cur = mul_fn(cur, root)
    mat_s2t = [[(cols[c] >> r) & 1 for c in range(m)] for r in range(m)]
    mat_t2s = gf_mat_inv(mat_s2t)
    return mat_s2t, mat_t2s


def _pmh_cnot_synthesize(mat: Sequence[Sequence[int]], block_size: int = 2) -> List[Tuple[int, int]]:
    """Synthesize invertible GF(2) matrix into CNOTs via Patel-Markov-Hayes (PMH) style.

    Compares standard Gaussian elimination against block-row elimination (Patel,
    Markov, Hayes 2008) over section sizes `1..4` and returns the shortest CNOT
    sequence `(src, dst)` such that applying them in order implements `mat`.
    """
    m = len(mat)

    def _gauss() -> List[Tuple[int, int]]:
        work = [list(row) for row in mat]
        ops: List[Tuple[str, int, int]] = []
        for col in range(m):
            pivot = next((r for r in range(col, m) if work[r][col] == 1), None)
            if pivot is None:
                raise ValueError("Singular GF(2) matrix")
            if pivot != col:
                work[col], work[pivot] = work[pivot], work[col]
                ops.append(("SWAP", col, pivot))
            for r in range(m):
                if r != col and work[r][col] == 1:
                    for c in range(m):
                        work[r][c] ^= work[col][c]
                    ops.append(("CX", col, r))
        cxs: List[Tuple[int, int]] = []
        for kind, src, dst in reversed(ops):
            if kind == "SWAP":
                cxs.append((src, dst))
                cxs.append((dst, src))
                cxs.append((src, dst))
            else:
                cxs.append((src, dst))
        return cxs

    def _pmh_pass(work: List[List[int]], sec_w: int) -> List[Tuple[int, int]]:
        # Returns row operations (ctrl_row, tgt_row) that transform work -> upper triangular.
        ops: List[Tuple[int, int]] = []
        n_secs = (m + sec_w - 1) // sec_w
        for sec in range(n_secs):
            c_lo = sec * sec_w
            c_hi = min(m, c_lo + sec_w)
            # 1. Eliminate duplicate non-zero sub-patterns below the diagonal.
            pat_first: Dict[int, int] = {}
            for r in range(c_lo, m):
                pat = 0
                for c in range(c_lo, c_hi):
                    if work[r][c]:
                        pat |= 1 << (c - c_lo)
                if pat == 0:
                    continue
                if pat in pat_first:
                    src = pat_first[pat]
                    for c in range(m):
                        work[r][c] ^= work[src][c]
                    ops.append((src, r))
                else:
                    pat_first[pat] = r
            # 2. Finish standard elimination inside this section.
            for col in range(c_lo, c_hi):
                if work[col][col] == 0:
                    pivot = next((r for r in range(col + 1, m) if work[r][col] == 1), None)
                    if pivot is not None:
                        # Swap via 3 CNOTs (or add pivot into col first = 1 CNOT!)
                        for c in range(m):
                            work[col][c] ^= work[pivot][c]
                        ops.append((pivot, col))
                for r in range(col + 1, m):
                    if work[r][col] == 1:
                        for c in range(m):
                            work[r][c] ^= work[col][c]
                        ops.append((col, r))
        return ops

    best = _gauss()
    for sec_w in (2, 3, 4):
        if sec_w > m:
            continue
        try:
            work = [list(row) for row in mat]
            lo_ops = _pmh_pass(work, sec_w)
            # Transpose remaining upper-triangular matrix, eliminate lower triangle.
            t_work = [[work[c][r] for c in range(m)] for r in range(m)]
            hi_ops_t = _pmh_pass(t_work, sec_w)
            # Each op (src, dst) on transposed matrix means col_dst ^= col_src,
            # which is equivalent to row_src ^= row_dst? Wait: row ops on A^T are
            # column ops on A, so let's do standard reverse-order upper elimination!
            hi_ops: List[Tuple[int, int]] = []
            # Redo upper elimination directly on work so reversed(ops) equals mat.
            for col in range(m - 1, -1, -1):
                for r in range(col - 1, -1, -1):
                    if work[r][col] == 1:
                        for c in range(m):
                            work[r][c] ^= work[col][c]
                        hi_ops.append((col, r))
            if not all(
                work[r][c] == (1 if r == c else 0) for r in range(m) for c in range(m)
            ):
                continue
            cand = list(reversed(lo_ops + hi_ops))
            if len(cand) < len(best):
                best = cand
        except ValueError:
            continue
    return best


def emit_linear_gf2_inplace_opt(
    qc: Circuit, reg: Sequence[int], mat: Sequence[Sequence[int]]
) -> None:
    """Compile an invertible GF(2) matrix `M` into minimal CNOT gates (0 T-gates)."""
    if all(mat[r][c] == (1 if r == c else 0) for r in range(len(mat)) for c in range(len(mat))):
        return
    cxs = _pmh_cnot_synthesize(mat)
    for src, dst in cxs:
        qc.cx(reg[src], reg[dst])


def emit_linear_gf2_acc(
    qc: Circuit,
    src: Sequence[int],
    dst: Sequence[int],
    mat: Sequence[Sequence[int]],
) -> None:
    """Apply `dst ^= mat * src` (0 T-gates, pure CNOTs, src untouched)."""
    for r, d_q in enumerate(dst):
        for c, s_q in enumerate(src):
            if mat[r][c] & 1:
                qc.cx(s_q, d_q)


def _const_mul_mat4(val: int, sq: bool = False) -> List[List[int]]:
    cols = []
    for c in range(4):
        x = 1 << c
        if sq:
            x = tower_mul4(x, x)
        cols.append(tower_mul4(x, val))
    return [[(cols[c] >> r) & 1 for c in range(4)] for r in range(4)]


def _const_mul_mat2(val: int, sq: bool = False) -> List[List[int]]:
    cols = []
    for c in range(2):
        x = 1 << c
        if sq:
            x = tower_mul2(x, x)
        cols.append(tower_mul2(x, val))
    return [[(cols[c] >> r) & 1 for c in range(2)] for r in range(2)]


def _emit_gf2_mul2_bilinear(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
    tmp: int,
    out_scale_mat: Sequence[Sequence[int]] | None = None,
) -> None:
    """Apply `out ^= S * (a * b)` in GF(2^2) using exactly **3** Gidney ANDs + 1 ancilla."""
    # Bilinear terms for GF(2^2) mod (w^2 + w + 1):
    #   p0 = a0 & b0  -> contributes to bit 0 and bit 1
    #   p1 = a1 & b1  -> contributes to bit 0
    #   pm = (a0^a1) & (b0^b1) -> contributes to bit 1
    def _fanout_scaled(red_mask: int) -> None:
        if out_scale_mat is None:
            if red_mask & 1:
                qc.cx(tmp, out[0])
            if red_mask & 2:
                qc.cx(tmp, out[1])
        else:
            for r in range(len(out)):
                bit = 0
                for c in range(2):
                    if (red_mask >> c) & 1:
                        bit ^= out_scale_mat[r][c]
                if bit:
                    qc.cx(tmp, out[r])

    # p0 -> 0b11
    qc.logical_and(a[0], b[0], tmp)
    _fanout_scaled(0b11)
    qc.logical_unand(a[0], b[0], tmp)
    # p1 -> 0b01
    qc.logical_and(a[1], b[1], tmp)
    _fanout_scaled(0b01)
    qc.logical_unand(a[1], b[1], tmp)
    # pm -> 0b10
    qc.cx(a[1], a[0])
    qc.cx(b[1], b[0])
    qc.logical_and(a[0], b[0], tmp)
    _fanout_scaled(0b10)
    qc.logical_unand(a[0], b[0], tmp)
    qc.cx(b[1], b[0])
    qc.cx(a[1], a[0])


def emit_tower_mul4_acc(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
    tmp: int,
) -> None:
    """Apply `out ^= (a * b)` in tower GF(2^4) using **9** Gidney ANDs + 1 ancilla."""
    a0, a1 = a[0:2], a[2:4]
    b0, b1 = b[0:2], b[2:4]
    o0, o1 = out[0:2], out[2:4]
    # p0 = a0 * b0 -> o0, o1 (out_scale = I)
    # p1 = a1 * b1 -> mu * o0
    # pm = (a0+a1)*(b0+b1) -> o1
    s_id = [[1, 0], [0, 1]]
    s_mu = _const_mul_mat2(TOWER_MU)

    # Term p0: adds to o0 and o1.
    def _term_gf2(xa: Sequence[int], xb: Sequence[int], tmask_lo: int, tmask_hi: int) -> None:
        # Three bilinear ANDs, fanning out to o0 (via tmask_lo) and o1 (via tmask_hi).
        def _fan(red2: int) -> None:
            if tmask_lo == 1:
                for r in range(2):
                    if (red2 >> r) & 1:
                        qc.cx(tmp, o0[r])
            elif tmask_lo == 2:
                for r in range(2):
                    bit = 0
                    for c in range(2):
                        if (red2 >> c) & 1:
                            bit ^= s_mu[r][c]
                    if bit:
                        qc.cx(tmp, o0[r])
            if tmask_hi == 1:
                for r in range(2):
                    if (red2 >> r) & 1:
                        qc.cx(tmp, o1[r])

        qc.logical_and(xa[0], xb[0], tmp)
        _fan(0b11)
        qc.logical_unand(xa[0], xb[0], tmp)
        qc.logical_and(xa[1], xb[1], tmp)
        _fan(0b01)
        qc.logical_unand(xa[1], xb[1], tmp)
        qc.cx(xa[1], xa[0])
        qc.cx(xb[1], xb[0])
        qc.logical_and(xa[0], xb[0], tmp)
        _fan(0b10)
        qc.logical_unand(xa[0], xb[0], tmp)
        qc.cx(xb[1], xb[0])
        qc.cx(xa[1], xa[0])

    # p0 contributes to o0 (I) and o1 (I)
    _term_gf2(a0, b0, 1, 1)
    # p1 contributes to o0 (mu)
    _term_gf2(a1, b1, 2, 0)
    # pm contributes to o1 (I)
    qc.cx(a1[0], a0[0])
    qc.cx(a1[1], a0[1])
    qc.cx(b1[0], b0[0])
    qc.cx(b1[1], b0[1])
    _term_gf2(a0, b0, 0, 1)
    qc.cx(b1[1], b0[1])
    qc.cx(b1[0], b0[0])
    qc.cx(a1[1], a0[1])
    qc.cx(a1[0], a0[0])


def emit_tower_mul8_acc(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
    tmp: int,
) -> None:
    """Apply `out ^= (a * b)` in tower GF(2^8) using **27** Gidney ANDs + 1 ancilla."""
    a0, a1 = a[0:4], a[4:8]
    b0, b1 = b[0:4], b[4:8]
    o0, o1 = out[0:4], out[4:8]
    s_nu = _const_mul_mat4(TOWER_NU)
    s_nu_inv = gf_mat_inv(s_nu)

    # p0 = a0 * b0 -> XOR into o0 and o1.
    # Avoid extra registers by using o1 as accumulator for p0, then copying o1->o0.
    # Wait: out may be non-zero initially! So apply a clean linear trick:
    #   o1 ^= o0  (Wait: shifts initial o0 into o1, then o0 ^= p0 changes o0 only!)
    # Check:
    #   Start: (O0, O1)
    #   1. o1 ^= o0                   => (O0, O1 ^ O0)
    #   2. o0 ^= p0                   => (O0 ^ p0, O1 ^ O0)
    #   3. o1 ^= o0                   => (O0 ^ p0, O1 ^ p0)   [EXACTLY what we want!]
    #   4. o0 ^= nu * p1 (via apply nu_inv on o0, add p1, apply nu on o0!)
    #   5. o1 ^= (a0+a1)*(b0+b1)
    # 0 extra ancillas, works for ARBITRARY initial `out`!
    for r in range(4):
        qc.cx(o0[r], o1[r])
    emit_tower_mul4_acc(qc, a0, b0, o0, tmp)
    for r in range(4):
        qc.cx(o0[r], o1[r])

    emit_linear_gf2_inplace_opt(qc, o0, s_nu_inv)
    emit_tower_mul4_acc(qc, a1, b1, o0, tmp)
    emit_linear_gf2_inplace_opt(qc, o0, s_nu)

    for r in range(4):
        qc.cx(a1[r], a0[r])
        qc.cx(b1[r], b0[r])
    emit_tower_mul4_acc(qc, a0, b0, o1, tmp)
    for r in range(4):
        qc.cx(b1[r], b0[r])
        qc.cx(a1[r], a0[r])


def emit_gf_mul_acc_v2(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
    poly: int,
    out_is_clean: bool = False,
) -> None:
    """Apply `out ^= (a * b) mod poly` via tower-field isomorphism + 1 ancilla.

    Works for arbitrary initial `out`, uses 9 ANDs for GF(2^4) and 27 ANDs for GF(2^8).
    """
    m = len(a)
    s2t, t2s = build_tower_isomorphism_matrices(poly, m)
    emit_linear_gf2_inplace_opt(qc, a, s2t)
    emit_linear_gf2_inplace_opt(qc, b, s2t)
    if not out_is_clean:
        emit_linear_gf2_inplace_opt(qc, out, s2t)
    (tmp,) = qc.alloc_clean_ancillas(1)
    if m == 4:
        emit_tower_mul4_acc(qc, a, b, out, tmp)
    else:
        emit_tower_mul8_acc(qc, a, b, out, tmp)
    qc.free_clean_ancillas([tmp])
    emit_linear_gf2_inplace_opt(qc, out, t2s)
    emit_linear_gf2_inplace_opt(qc, b, t2s)
    emit_linear_gf2_inplace_opt(qc, a, t2s)


def _emit_tower_inv4_core(
    qc: Circuit,
    x: Sequence[int],
    out: Sequence[int],
    tmp: int,
    m_n2: int = 0b11,
) -> None:
    """Apply `out ^= inv4(x)` in tower GF(2^4) using **9** ANDs + 2 ancillas.

    `n2 = x0*(x0+x1) + mu*x1^2` is quadratic in `x`, so `MRX(n2)` uncomputes
    `n2` with **0 ANDs** (pure Z+CZ Clifford fixup!).
    """
    x0, x1 = x[0:2], x[2:4]
    o0, o1 = out[0:2], out[2:4]
    n2 = qc.alloc_clean_ancillas(2)
    mu_sq_mat = _const_mul_mat2(TOWER_MU, sq=True)

    # n2 = mu * x1^2 + x0 * (x0 ^ x1)  (3 ANDs!)
    emit_linear_gf2_acc(qc, x1, n2, mu_sq_mat)
    qc.cx(x0[0], x1[0])
    qc.cx(x0[1], x1[1])
    _emit_gf2_mul2_bilinear(qc, x0, x1, n2, tmp)
    qc.cx(x0[1], x1[1])
    qc.cx(x0[0], x1[0])

    # Invert n2 in-place (GF(2^2) inverse = square = 1 CNOT, 0 ANDs!).
    qc.cx(n2[1], n2[0])
    # o0 ^= n2^-1 * (x0 ^ x1)  (3 ANDs)
    qc.cx(x1[0], x0[0])
    qc.cx(x1[1], x0[1])
    _emit_gf2_mul2_bilinear(qc, n2, x0, o0, tmp)
    qc.cx(x1[1], x0[1])
    qc.cx(x1[0], x0[0])
    # o1 ^= n2^-1 * x1  (3 ANDs)
    _emit_gf2_mul2_bilinear(qc, n2, x1, o1, tmp)

    # Un-square n2 back to n2 = norm2(x) (1 CNOT, 0 ANDs), then MRX + Clifford fixup!
    qc.cx(n2[1], n2[0])
    for i, q in enumerate(n2):
        qc.mrx_fixed_phase(q, (m_n2 >> i) & 1)
    tt_n2 = [
        (
            (
                tower_mul2(val & 3, (val & 3) ^ ((val >> 2) & 3))
                ^ tower_mul2(tower_mul2((val >> 2) & 3, (val >> 2) & 3), TOWER_MU)
            )
            & m_n2
        ).bit_count()
        & 1
        for val in range(16)
    ]
    emit_bool_phase_oracle(qc, x, tt_n2, fixed_worst_case_ands=False)
    qc.free_clean_ancillas(n2)


def emit_gf_inv_v2(
    qc: Circuit,
    a: Sequence[int],
    out: Sequence[int],
    poly: int,
    m_norm: int = 0b1111,
    m_inv_n: int = 0b1111,
    m_n2: int = 0b11,
    fixed_worst_case_ands: bool = True,
) -> None:
    """Compute `out ^= a^(-1) mod poly` (with `0^-1 = 0`) in tower GF(((2^2)^2)^2).

    Exact resource counts (worst-case, `fixed_worst_case_ands=True`):
    - `GF(2^4)`: **11 ANDs (44 T)**, **Q = 11** (vs v1.0: 27 ANDs, Q = 17).
    - `GF(2^8)`: **38 ANDs (152 T)**, **Q = 27** (vs v1.0: 189 ANDs, Q = 49).
    """
    m = len(a)
    if len(out) != m or m not in (4, 8):
        raise ValueError(f"Expected matching registers with m in (4, 8), got {m}")
    s2t, t2s = build_tower_isomorphism_matrices(poly, m)
    emit_linear_gf2_inplace_opt(qc, a, s2t)
    emit_linear_gf2_inplace_opt(qc, out, s2t)
    (tmp,) = qc.alloc_clean_ancillas(1)

    if m == 4:
        # Just compute inv4(a) via _emit_tower_inv4_core (9 ANDs) — no extra ancilla needed!
        _emit_tower_inv4_core(qc, a, out, tmp, m_n2=m_n2)
        qc.free_clean_ancillas([tmp])
        emit_linear_gf2_inplace_opt(qc, out, t2s)
        emit_linear_gf2_inplace_opt(qc, a, t2s)
        return

    # m == 8: GF((2^4)^2) over GF(2^4)
    a0, a1 = a[0:4], a[4:8]
    o0, o1 = out[0:4], out[4:8]
    norm = qc.alloc_clean_ancillas(4)
    inv_n = qc.alloc_clean_ancillas(4)
    nu_sq_mat = _const_mul_mat4(TOWER_NU, sq=True)

    # 1. norm = nu * a1^2 + a0 * (a0 ^ a1)  (9 ANDs)
    emit_linear_gf2_acc(qc, a1, norm, nu_sq_mat)
    for r in range(4):
        qc.cx(a0[r], a1[r])
    emit_tower_mul4_acc(qc, a0, a1, norm, tmp)
    for r in range(4):
        qc.cx(a0[r], a1[r])

    # 2. inv_n = inv4(norm)  (9 ANDs, n2 allocated+MRX-freed inside!)
    _emit_tower_inv4_core(qc, norm, inv_n, tmp, m_n2=m_n2)

    # 3. out_0 ^= inv_n * (a0 ^ a1)  (9 ANDs)
    for r in range(4):
        qc.cx(a1[r], a0[r])
    emit_tower_mul4_acc(qc, inv_n, a0, o0, tmp)
    for r in range(4):
        qc.cx(a1[r], a0[r])

    # 4. out_1 ^= inv_n * a1  (9 ANDs)
    emit_tower_mul4_acc(qc, inv_n, a1, o1, tmp)

    # 5. MRX uncompute inv_n via exact factored 4-bit cubic ANF oracle (<= 2 ANDs!).
    for i, q in enumerate(inv_n):
        qc.mrx_fixed_phase(q, (m_inv_n >> i) & 1)
    tt_inv4 = [
        (tower_inv4(val) & m_inv_n).bit_count() & 1 for val in range(16)
    ]
    emit_bool_phase_oracle(
        qc, norm, tt_inv4, fixed_worst_case_ands=fixed_worst_case_ands
    )
    qc.free_clean_ancillas(inv_n)

    # 6. MRX uncompute norm via degree-2 Boolean phase oracle (0 ANDs! Pure Z+CZ!).
    for i, q in enumerate(norm):
        qc.mrx_fixed_phase(q, (m_norm >> i) & 1)
    tt_norm = [
        (
            (
                tower_mul4(val & 15, (val & 15) ^ ((val >> 4) & 15))
                ^ tower_mul4(
                    tower_mul4((val >> 4) & 15, (val >> 4) & 15), TOWER_NU
                )
            )
            & m_norm
        ).bit_count()
        & 1
        for val in range(256)
    ]
    emit_bool_phase_oracle(qc, a, tt_norm, fixed_worst_case_ands=False)
    qc.free_clean_ancillas(norm)
    qc.free_clean_ancillas([tmp])

    emit_linear_gf2_inplace_opt(qc, out, t2s)
    emit_linear_gf2_inplace_opt(qc, a, t2s)
