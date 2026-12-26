"""Fault-tolerant arithmetic gadgets v2.0 using Gidney Logical-AND.

Enhancements over v1.0:
- `emit_const_add_inplace` / `emit_const_sub_inplace`: classical-constant
  in-place add/sub using half-adders and trailing-zero skipping (eliminates
  constant-holding qubit registers completely).
- `emit_mul_acc_clean`: clean-target multiplier that swaps the shorter operand
  to the outer loop, skips the first adder (`i=0` direct write), and uses tight
  carry-bound widths instead of full output widths.
- `emit_bool_phase_oracle`: exact ANF-compiled phase oracle `(-1)^f(x)` for
  small Boolean domains (k <= 4), using 0 ANDs for degree <= 2 (pure Z/CZ) and
  2x2 factored pairs (<= 2 ANDs for arbitrary 4-bit cubic functions, <= 1 AND
  for arbitrary 3-bit functions).
"""

from __future__ import annotations

from typing import Optional, Sequence

from .reversible_sim import Circuit


def emit_and_xor(
    qc: Circuit, a: int, b: int, target: int, mode: str = "gidney"
) -> None:
    """Apply `target ^= (a & b)`."""
    if mode == "standard":
        qc.ccx(a, b, target)
    elif mode == "gidney":
        (tmp,) = qc.alloc_clean_ancillas(1)
        qc.logical_and(a, b, tmp)
        qc.cx(tmp, target)
        qc.logical_unand(a, b, tmp)
        qc.free_clean_ancillas([tmp])
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def emit_cswap(
    qc: Circuit, ctrl: int, a: int, b: int, mode: str = "gidney"
) -> None:
    """Controlled-SWAP (Fredkin): swaps `a` and `b` iff `ctrl == 1`."""
    if a == b:
        return
    qc.cx(b, a)
    emit_and_xor(qc, ctrl, a, b, mode=mode)
    qc.cx(b, a)


def emit_mct(
    qc: Circuit, controls: Sequence[int], target: int, mode: str = "gidney"
) -> None:
    """Multi-controlled NOT (`target ^= AND(controls)`)."""
    k = len(controls)
    if k == 0:
        qc.x(target)
        return
    if k == 1:
        qc.cx(controls[0], target)
        return
    if k == 2:
        emit_and_xor(qc, controls[0], controls[1], target, mode=mode)
        return

    if mode == "standard":
        anc = qc.alloc_clean_ancillas(k - 2)
        qc.ccx(controls[0], controls[1], anc[0])
        for i in range(2, k - 1):
            qc.ccx(anc[i - 2], controls[i], anc[i - 1])
        qc.ccx(anc[k - 3], controls[k - 1], target)
        for i in range(k - 2, 1, -1):
            qc.ccx(anc[i - 2], controls[i], anc[i - 1])
        qc.ccx(controls[0], controls[1], anc[0])
        qc.free_clean_ancillas(anc)
    elif mode == "gidney":
        anc = qc.alloc_clean_ancillas(k - 1)
        qc.logical_and(controls[0], controls[1], anc[0])
        for i in range(2, k):
            qc.logical_and(anc[i - 2], controls[i], anc[i - 1])
        qc.cx(anc[k - 2], target)
        for i in range(k - 1, 1, -1):
            qc.logical_unand(anc[i - 2], controls[i], anc[i - 1])
        qc.logical_unand(controls[0], controls[1], anc[0])
        qc.free_clean_ancillas(anc)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def emit_mcz(
    qc: Circuit, controls: Sequence[int], mode: str = "gidney"
) -> None:
    """Multi-controlled Z (`phase ^= 4 * AND(controls)`)."""
    k = len(controls)
    if k == 0:
        return
    if k == 1:
        qc.z(controls[0])
        return
    if k == 2:
        qc.cz(controls[0], controls[1])
        return
    if mode == "standard":
        if k == 3:
            qc.ccz(controls[0], controls[1], controls[2])
            return
        anc = qc.alloc_clean_ancillas(k - 3)
        qc.ccx(controls[0], controls[1], anc[0])
        for i in range(2, k - 2):
            qc.ccx(anc[i - 2], controls[i], anc[i - 1])
        qc.ccz(anc[k - 4], controls[k - 2], controls[k - 1])
        for i in range(k - 3, 1, -1):
            qc.ccx(anc[i - 2], controls[i], anc[i - 1])
        qc.ccx(controls[0], controls[1], anc[0])
        qc.free_clean_ancillas(anc)
    elif mode == "gidney":
        anc = qc.alloc_clean_ancillas(k - 2)
        qc.logical_and(controls[0], controls[1], anc[0])
        for i in range(2, k - 1):
            qc.logical_and(anc[i - 2], controls[i], anc[i - 1])
        qc.cz(anc[k - 3], controls[k - 1])
        for i in range(k - 2, 1, -1):
            qc.logical_unand(anc[i - 2], controls[i], anc[i - 1])
        qc.logical_unand(controls[0], controls[1], anc[0])
        qc.free_clean_ancillas(anc)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def _cuccaro_maj(qc: Circuit, x: int, y: int, z: int) -> None:
    qc.cx(z, y)
    qc.cx(z, x)
    qc.ccx(x, y, z)


def _cuccaro_uma(qc: Circuit, x: int, y: int, z: int) -> None:
    qc.ccx(x, y, z)
    qc.cx(z, x)
    qc.cx(x, y)


def emit_adder(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    mode: str = "gidney",
    carry_out: Optional[int] = None,
) -> None:
    """In-place ripple-carry addition `b <- (a + b) mod 2^n`, leaving `a` intact."""
    if len(a) > len(b):
        raise ValueError("Addend width len(a) must be <= target width len(b)")
    m = len(a)
    n = len(b)
    if n == 0 or m == 0:
        return

    if mode == "cuccaro":
        if n == 1:
            if carry_out is not None:
                qc.ccx(a[0], b[0], carry_out)
            qc.cx(a[0], b[0])
            return
        (c_in,) = qc.alloc_clean_ancillas(1)
        if m == n:
            if carry_out is None:
                _cuccaro_maj(qc, c_in, b[0], a[0])
                for i in range(1, n - 1):
                    _cuccaro_maj(qc, a[i - 1], b[i], a[i])
                qc.cx(a[n - 2], b[n - 1])
                qc.cx(a[n - 1], b[n - 1])
                for i in range(n - 2, 0, -1):
                    _cuccaro_uma(qc, a[i - 1], b[i], a[i])
                _cuccaro_uma(qc, c_in, b[0], a[0])
            else:
                _cuccaro_maj(qc, c_in, b[0], a[0])
                for i in range(1, n):
                    _cuccaro_maj(qc, a[i - 1], b[i], a[i])
                qc.cx(a[n - 1], carry_out)
                for i in range(n - 1, 0, -1):
                    _cuccaro_uma(qc, a[i - 1], b[i], a[i])
                _cuccaro_uma(qc, c_in, b[0], a[0])
        else:
            _cuccaro_maj(qc, c_in, b[0], a[0])
            for i in range(1, m):
                _cuccaro_maj(qc, a[i - 1], b[i], a[i])
            num_tail_c = (n - 1 - m) if carry_out is None else (n - m)
            tail = qc.alloc_clean_ancillas(num_tail_c)
            for idx in range(num_tail_c):
                k = m + idx
                prev = a[m - 1] if idx == 0 else tail[idx - 1]
                qc.ccx(prev, b[k], tail[idx])
            if carry_out is None:
                last_c = a[m - 1] if num_tail_c == 0 else tail[num_tail_c - 1]
                qc.cx(last_c, b[n - 1])
            else:
                qc.cx(tail[num_tail_c - 1], carry_out)
            for idx in range(num_tail_c - 1, -1, -1):
                k = m + idx
                prev = a[m - 1] if idx == 0 else tail[idx - 1]
                qc.ccx(prev, b[k], tail[idx])
                qc.cx(prev, b[k])
            qc.free_clean_ancillas(tail)
            for i in range(m - 1, 0, -1):
                _cuccaro_uma(qc, a[i - 1], b[i], a[i])
            _cuccaro_uma(qc, c_in, b[0], a[0])
        qc.free_clean_ancillas([c_in])
        return

    if mode == "gidney":
        if n == 1:
            if carry_out is not None:
                emit_and_xor(qc, a[0], b[0], carry_out, mode="gidney")
            qc.cx(a[0], b[0])
            return
        num_carries = n - 1 if carry_out is None else n
        c = qc.alloc_clean_ancillas(num_carries)
        qc.logical_and(a[0], b[0], c[0])
        for i in range(1, num_carries):
            if i < m:
                qc.cx(c[i - 1], a[i])
                qc.cx(c[i - 1], b[i])
                qc.logical_and(a[i], b[i], c[i])
                qc.cx(c[i - 1], c[i])
            else:
                qc.logical_and(c[i - 1], b[i], c[i])

        if carry_out is None:
            qc.cx(c[n - 2], b[n - 1])
            if m == n:
                qc.cx(a[n - 1], b[n - 1])
        else:
            qc.cx(c[n - 1], carry_out)

        for i in range(num_carries - 1, 0, -1):
            if i < m:
                qc.cx(c[i - 1], c[i])
                qc.logical_unand(a[i], b[i], c[i])
                qc.cx(c[i - 1], a[i])
                qc.cx(a[i], b[i])
            else:
                qc.logical_unand(c[i - 1], b[i], c[i])
                qc.cx(c[i - 1], b[i])
        qc.logical_unand(a[0], b[0], c[0])
        qc.cx(a[0], b[0])
        qc.free_clean_ancillas(c)
        return

    raise ValueError(f"Unsupported adder mode: {mode}")


def emit_subtractor(
    qc: Circuit, a: Sequence[int], b: Sequence[int], mode: str = "gidney"
) -> None:
    """In-place subtraction `b <- (b - a) mod 2^n` via two's-complement flips."""
    for bit in b:
        qc.x(bit)
    emit_adder(qc, a, b, mode=mode)
    for bit in b:
        qc.x(bit)


def emit_const_add_inplace(
    qc: Circuit, const_val: int, reg: Sequence[int]
) -> None:
    """In-place classical-constant addition `reg <- (reg + const_val) mod 2^n`.

    Uses half-adders only (0 qubits needed for the classical constant, and skips
    all trailing zero bits of `const_val`). Exact cost: `n - 1 - tz(const_val)`
    Gidney 4T Logical-AND gates.
    """
    n = len(reg)
    if n == 0:
        return
    val = const_val & ((1 << n) - 1)
    if val == 0:
        return
    tz = (val & -val).bit_length() - 1
    if tz == n - 1:
        qc.x(reg[n - 1])
        return

    # Carries for bits tz+1 .. n-2 (prev_c at i=tz+1 is reg[tz]).
    num_c = n - 2 - tz
    carries = qc.alloc_clean_ancillas(num_c) if num_c > 0 else []
    for k in range(num_c):
        i = tz + 1 + k
        prev_c = reg[tz] if k == 0 else carries[k - 1]
        cur_c = carries[k]
        bit = (val >> i) & 1
        if bit == 0:
            qc.logical_and(prev_c, reg[i], cur_c)
        else:
            # carry = prev_c | reg[i] = 1 ^ ((1 ^ prev_c) & (1 ^ reg[i]))
            qc.x(prev_c)
            qc.x(reg[i])
            qc.logical_and(prev_c, reg[i], cur_c)
            qc.x(cur_c)
            qc.x(prev_c)
            qc.x(reg[i])

    last_c = reg[tz] if num_c == 0 else carries[num_c - 1]
    qc.cx(last_c, reg[n - 1])
    if (val >> (n - 1)) & 1:
        qc.x(reg[n - 1])

    for k in range(num_c - 1, -1, -1):
        i = tz + 1 + k
        prev_c = reg[tz] if k == 0 else carries[k - 1]
        cur_c = carries[k]
        bit = (val >> i) & 1
        if bit == 0:
            qc.logical_unand(prev_c, reg[i], cur_c)
            qc.cx(prev_c, reg[i])
        else:
            qc.x(prev_c)
            qc.x(reg[i])
            qc.x(cur_c)
            qc.logical_unand(prev_c, reg[i], cur_c)
            qc.x(prev_c)
            qc.x(reg[i])
            qc.cx(prev_c, reg[i])
            qc.x(reg[i])

    if carries:
        qc.free_clean_ancillas(carries)
    qc.x(reg[tz])


def emit_const_sub_inplace(
    qc: Circuit, const_val: int, reg: Sequence[int]
) -> None:
    """In-place `reg <- (const_val - reg) mod 2^n` with zero constant qubits.

    Uses `(const_val - reg) mod 2^n == (~reg + const_val + 1) mod 2^n`.
    """
    for q in reg:
        qc.x(q)
    emit_const_add_inplace(qc, const_val + 1, reg)


def emit_const_sub_inplace_inv(
    qc: Circuit, const_val: int, reg: Sequence[int]
) -> None:
    """Exact inverse of `emit_const_sub_inplace`: maps `y -> (const_val - y) mod 2^n`.

    Because `y -> (C - y) mod 2^n` is an involution, `emit_const_sub_inplace` is
    its own inverse! Provided explicitly for readability.
    """
    emit_const_sub_inplace(qc, const_val, reg)


def emit_lt_comparator(
    qc: Circuit,
    a: Sequence[int],
    b: Sequence[int],
    target: int,
    mode: str = "gidney",
) -> None:
    """Apply `target ^= (a < b)` for unsigned n-bit integers."""
    if len(a) != len(b):
        raise ValueError("Input registers must have equal width")
    n = len(a)
    if n == 0:
        return
    for bit in a:
        qc.x(bit)

    if mode == "gidney":
        c = qc.alloc_clean_ancillas(n)
        qc.logical_and(b[0], a[0], c[0])
        for i in range(1, n):
            qc.cx(c[i - 1], b[i])
            qc.cx(c[i - 1], a[i])
            qc.logical_and(b[i], a[i], c[i])
            qc.cx(c[i - 1], c[i])
        qc.cx(c[n - 1], target)
        for i in range(n - 1, 0, -1):
            qc.cx(c[i - 1], c[i])
            qc.logical_unand(b[i], a[i], c[i])
            qc.cx(c[i - 1], b[i])
            qc.cx(c[i - 1], a[i])
        qc.logical_unand(b[0], a[0], c[0])
        qc.free_clean_ancillas(c)
    elif mode in ("cuccaro", "standard"):
        c = qc.alloc_clean_ancillas(1)
        for i in range(n):
            prev = c[0] if i == 0 else a[i - 1]
            _cuccaro_maj(qc, prev, b[i], a[i])
        qc.cx(a[n - 1], target)
        for i in range(n - 1, -1, -1):
            prev = c[0] if i == 0 else a[i - 1]
            qc.ccx(prev, b[i], a[i])
            qc.cx(a[i], prev)
            qc.cx(a[i], b[i])
        qc.free_clean_ancillas(c)
    else:
        raise ValueError(f"Unsupported comparator mode: {mode}")

    for bit in a:
        qc.x(bit)


def emit_mul_acc(
    qc: Circuit,
    a: Sequence[int],
    x: Sequence[int],
    out: Sequence[int],
    mode: str = "gidney",
) -> None:
    """Apply `out <- (out + a * x) mod 2^len(out)` leaving `a` and `x` intact."""
    w = len(out)
    adder_mode = "gidney" if mode == "gidney" else "cuccaro"
    and_mode = "gidney" if mode == "gidney" else "standard"
    for i, a_bit in enumerate(a):
        slice_len = min(len(x), w - i)
        if slice_len <= 0:
            break
        partial = qc.alloc_clean_ancillas(slice_len)
        for j in range(slice_len):
            if a_bit == x[j]:
                qc.cx(a_bit, partial[j])
            elif and_mode == "gidney":
                qc.logical_and(a_bit, x[j], partial[j])
            else:
                qc.ccx(a_bit, x[j], partial[j])
        emit_adder(qc, partial, out[i:w], mode=adder_mode)
        for j in range(slice_len - 1, -1, -1):
            if a_bit == x[j]:
                qc.cx(a_bit, partial[j])
            elif and_mode == "gidney":
                qc.logical_unand(a_bit, x[j], partial[j])
            else:
                qc.ccx(a_bit, x[j], partial[j])
        qc.free_clean_ancillas(partial)


def emit_mul_acc_clean(
    qc: Circuit,
    a: Sequence[int],
    x: Sequence[int],
    out: Sequence[int],
    subtract: bool = False,
) -> None:
    """Optimized Gidney multiplier for `out` starting at |0> (or exact uncompute).

    When `subtract=False`, computes `out <- (a * x) mod 2^w` starting from `|0>`.
    When `subtract=True`, reverses the exact same sequence to uncompute `out`
    back to `|0>` with strictly fewer AND gates than v1.0:
    1. Automatically swaps operands so the outer loop iterates over the shorter one.
    2. Writes partial product `i=0` directly into `out[0:slice_len]` (0 adder ANDs!).
    3. Uses tight MSB carry-bound `min(len(b) + 1, w - i)` instead of full `w - i`.
    """
    w = len(out)
    if w == 0 or len(a) == 0 or len(x) == 0:
        return
    # Swap so outer loop has fewer iterations (strictly fewer adders).
    outer, inner = (a, x) if len(a) <= len(x) else (x, a)
    m = len(outer)
    b = len(inner)

    if not subtract:
        # i = 0: write directly into clean out[0:s0] (0 adder ANDs!).
        s0 = min(b, w)
        for j in range(s0):
            if outer[0] == inner[j]:
                qc.cx(outer[0], out[j])
            else:
                emit_and_xor(qc, outer[0], inner[j], out[j], mode="gidney")
        for i in range(1, m):
            slice_len = min(b, w - i)
            if slice_len <= 0:
                break
            # Max sum before step i is (2^i - 1)*(2^b - 1); shifted by i, top live
            # bit of out[i:] is strictly < slice_len + 1 when w allows carry.
            target_len = min(slice_len + 1, w - i)
            partial = qc.alloc_clean_ancillas(slice_len)
            for j in range(slice_len):
                if outer[i] == inner[j]:
                    qc.cx(outer[i], partial[j])
                else:
                    qc.logical_and(outer[i], inner[j], partial[j])
            emit_adder(qc, partial, out[i : i + target_len], mode="gidney")
            for j in range(slice_len - 1, -1, -1):
                if outer[i] == inner[j]:
                    qc.cx(outer[i], partial[j])
                else:
                    qc.logical_unand(outer[i], inner[j], partial[j])
            qc.free_clean_ancillas(partial)
    else:
        for i in range(m - 1, 0, -1):
            slice_len = min(b, w - i)
            if slice_len <= 0:
                continue
            target_len = min(slice_len + 1, w - i)
            partial = qc.alloc_clean_ancillas(slice_len)
            for j in range(slice_len):
                if outer[i] == inner[j]:
                    qc.cx(outer[i], partial[j])
                else:
                    qc.logical_and(outer[i], inner[j], partial[j])
            emit_subtractor(qc, partial, out[i : i + target_len], mode="gidney")
            for j in range(slice_len - 1, -1, -1):
                if outer[i] == inner[j]:
                    qc.cx(outer[i], partial[j])
                else:
                    qc.logical_unand(outer[i], inner[j], partial[j])
            qc.free_clean_ancillas(partial)
        s0 = min(b, w)
        for j in range(s0 - 1, -1, -1):
            if outer[0] == inner[j]:
                qc.cx(outer[0], out[j])
            else:
                emit_and_xor(qc, outer[0], inner[j], out[j], mode="gidney")


def emit_mul_acc_tight(
    qc: Circuit,
    a: Sequence[int],
    x: Sequence[int],
    out: Sequence[int],
    subtract: bool = False,
) -> None:
    """Apply `out <- (out +/- a * x) mod 2^w` with tight carry widths and shorter outer loop."""
    w = len(out)
    if w == 0 or len(a) == 0 or len(x) == 0:
        return
    outer, inner = (a, x) if len(a) <= len(x) else (x, a)
    b = len(inner)
    indices = range(len(outer) - 1, -1, -1) if subtract else range(len(outer))
    for i in indices:
        slice_len = min(b, w - i)
        if slice_len <= 0:
            continue
        partial = qc.alloc_clean_ancillas(slice_len)
        for j in range(slice_len):
            if outer[i] == inner[j]:
                qc.cx(outer[i], partial[j])
            else:
                qc.logical_and(outer[i], inner[j], partial[j])
        if subtract:
            emit_subtractor(qc, partial, out[i:w], mode="gidney")
        else:
            emit_adder(qc, partial, out[i:w], mode="gidney")
        for j in range(slice_len - 1, -1, -1):
            if outer[i] == inner[j]:
                qc.cx(outer[i], partial[j])
            else:
                qc.logical_unand(outer[i], inner[j], partial[j])
        qc.free_clean_ancillas(partial)


def emit_square_acc(
    qc: Circuit,
    x: Sequence[int],
    out: Sequence[int],
    mode: str = "gidney",
    subtract: bool = False,
) -> None:
    """Apply `out <- (out +/- x^2) mod 2^len(out)` using half the partial products."""
    n = len(x)
    w = len(out)
    adder_mode = "gidney" if mode == "gidney" else "cuccaro"
    and_mode = "gidney" if mode == "gidney" else "standard"

    def _emit_diag() -> None:
        diag_len = min(2 * n - 1, w)
        if diag_len <= 0:
            return
        diag = qc.alloc_clean_ancillas(diag_len)
        for i in range(n):
            if 2 * i < diag_len:
                qc.cx(x[i], diag[2 * i])
        if subtract:
            emit_subtractor(qc, diag, out, mode=adder_mode)
        else:
            emit_adder(qc, diag, out, mode=adder_mode)
        for i in range(n):
            if 2 * i < diag_len:
                qc.cx(x[i], diag[2 * i])
        qc.free_clean_ancillas(diag)

    def _emit_cross() -> None:
        for i in range(n - 1):
            offset = 2 * i + 2
            slice_len = min(n - 1 - i, w - offset)
            if slice_len <= 0:
                break
            partial = qc.alloc_clean_ancillas(slice_len)
            for k in range(slice_len):
                j = i + 1 + k
                if and_mode == "gidney":
                    qc.logical_and(x[i], x[j], partial[k])
                else:
                    qc.ccx(x[i], x[j], partial[k])
            if subtract:
                emit_subtractor(qc, partial, out[offset:w], mode=adder_mode)
            else:
                emit_adder(qc, partial, out[offset:w], mode=adder_mode)
            for k in range(slice_len - 1, -1, -1):
                j = i + 1 + k
                if and_mode == "gidney":
                    qc.logical_unand(x[i], x[j], partial[k])
                else:
                    qc.ccx(x[i], x[j], partial[k])
            qc.free_clean_ancillas(partial)

    if subtract:
        _emit_cross()
        _emit_diag()
    else:
        _emit_diag()
        _emit_cross()


def boolean_anf(truth_table: Sequence[int]) -> list[int]:
    """Compute Algebraic Normal Form (Zhegalkin) coefficients over GF(2)."""
    n = len(truth_table)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Truth table length must be a power of 2")
    res = [v & 1 for v in truth_table]
    k = n.bit_length() - 1
    for i in range(k):
        bit = 1 << i
        for x in range(n):
            if x & bit:
                res[x] ^= res[x ^ bit]
    return res


def emit_bool_phase_oracle(
    qc: Circuit,
    regs: Sequence[int],
    truth_table: Sequence[int],
    fixed_worst_case_ands: bool = False,
    preserve_global_phase: bool = False,
) -> None:
    """Apply exact diagonal phase `(-1)^f(regs)` for arbitrary `k`-bit Boolean `f`.

    Uses ANF decomposition:
    - Degree 1 terms -> `Z` (0 T-gates)
    - Degree 2 terms -> `CZ` (0 T-gates)
    - Degree 3 terms on `k <= 3`: at most **1 AND** (`CCZ` via Gidney Logical-AND, 4T).
    - Degree 3..4 terms on `k == 4`: factored into at most **2 ANDs** (`x0&x1` and
      `x2&x3`, 8T worst-case) with zero degree-4 blowup!
    - General `k >= 5`: unary phase fallback via `AND` tree.
    """
    k = len(regs)
    if len(truth_table) != (1 << k):
        raise ValueError(f"Truth table size {len(truth_table)} != 2^{k}")
    coeffs = boolean_anf(truth_table)

    # Constant global phase (-1)^c0: Z X Z X = -I (0 T-gates, 0 2Q gates).
    if preserve_global_phase and coeffs[0] == 1 and k >= 1:
        qc.x(regs[0])
        qc.z(regs[0])
        qc.x(regs[0])
        qc.z(regs[0])

    # Emit all degree 1 and degree 2 Clifford terms (0 T-gates).
    for mask in range(1, 1 << k):
        if coeffs[mask] == 0:
            continue
        wt = mask.bit_count()
        if wt == 1:
            idx = mask.bit_length() - 1
            qc.z(regs[idx])
        elif wt == 2:
            i0 = (mask & -mask).bit_length() - 1
            rest = mask ^ (1 << i0)
            i1 = rest.bit_length() - 1
            qc.cz(regs[i0], regs[i1])

    hi_masks = [m for m in range(1, 1 << k) if coeffs[m] and m.bit_count() >= 3]
    if not hi_masks and not fixed_worst_case_ands:
        return

    if k == 3:
        if fixed_worst_case_ands or (0b111 in hi_masks):
            (tmp,) = qc.alloc_clean_ancillas(1)
            qc.logical_and(regs[0], regs[1], tmp)
            if 0b111 in hi_masks:
                qc.cz(tmp, regs[2])
            qc.logical_unand(regs[0], regs[1], tmp)
            qc.free_clean_ancillas([tmp])
        return

    if k == 4:
        # Group all degree-3 and degree-4 monomials by pair (x0&x1) and (x2&x3):
        #   m=0b0111 -> (x0&x1) & x2
        #   m=0b1011 -> (x0&x1) & x3
        #   m=0b1101 -> (x2&x3) & x0
        #   m=0b1110 -> (x2&x3) & x1
        #   m=0b1111 -> (x0&x1) & (x2&x3)  (handled if present via 2nd ancilla)
        need_01 = fixed_worst_case_ands or any((m & 0b0011) == 0b0011 for m in hi_masks)
        need_23 = fixed_worst_case_ands or any((m & 0b1100) == 0b1100 for m in hi_masks)
        has_all4 = 0b1111 in hi_masks
        if has_all4:
            t0, t1 = qc.alloc_clean_ancillas(2)
            qc.logical_and(regs[0], regs[1], t0)
            qc.logical_and(regs[2], regs[3], t1)
            if 0b0111 in hi_masks:
                qc.cz(t0, regs[2])
            if 0b1011 in hi_masks:
                qc.cz(t0, regs[3])
            if 0b1101 in hi_masks:
                qc.cz(t1, regs[0])
            if 0b1110 in hi_masks:
                qc.cz(t1, regs[1])
            qc.cz(t0, t1)
            qc.logical_unand(regs[2], regs[3], t1)
            qc.logical_unand(regs[0], regs[1], t0)
            qc.free_clean_ancillas([t0, t1])
            return
        if need_01 or need_23:
            (t,) = qc.alloc_clean_ancillas(1)
            if need_01:
                qc.logical_and(regs[0], regs[1], t)
                if 0b0111 in hi_masks:
                    qc.cz(t, regs[2])
                if 0b1011 in hi_masks:
                    qc.cz(t, regs[3])
                qc.logical_unand(regs[0], regs[1], t)
            if need_23:
                qc.logical_and(regs[2], regs[3], t)
                if 0b1101 in hi_masks:
                    qc.cz(t, regs[0])
                if 0b1110 in hi_masks:
                    qc.cz(t, regs[1])
                qc.logical_unand(regs[2], regs[3], t)
            qc.free_clean_ancillas([t])
        return

    # General fallback for k >= 5 using MCZ per high-degree monomial.
    for mask in hi_masks:
        ctrls = [regs[i] for i in range(k) if (mask >> i) & 1]
        emit_mcz(qc, ctrls, mode="gidney")
