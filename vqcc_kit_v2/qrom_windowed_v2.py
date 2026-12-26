"""Unary-Iteration QROM and v2.0 CZ-Leaf Recursive-MRX Windowed QROAM.

Improvements over v1.0:
1. `emit_cz_leaf_phase_oracle`: replaces the `2*(lam_u - 1)` CSWAP SelectSwap
   phase network with a **unary CZ-leaf** scan over `addr_lo` (`lam_u - 2` ANDs,
   nearly 2x cheaper!) while leaving `pbank` intact so it can be uncomputed
   recursively via X-basis measurement (`MRX`) down to ANF base cases (<= 1 AND
   for 3 bits, <= 2 ANDs for 4 bits, 0 ANDs for degree <= 2)!
2. `skip_unswap=True` mode for large word widths `b`: omits the entire reverse
   `SWAP_rev` (`(lam - 1)*b` CSWAPs saved!) by applying the CZ-leaf recursive
   phase oracle over the full `(addr_hi, addr_lo)` address space with classically
   permuted measurement mask `P(addr_lo) * D_{addr_hi}`.
3. Joint analytical optimizer `optimize_qroam_v2(...)` that picks the exact
   optimal `(lam, lam_u, skip_unswap)` tuple under either `toffoli` or `Q * T`
   objectives and optional ancilla budgets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .gidney_gadgets_v2 import emit_bool_phase_oracle, emit_cswap, emit_mct
from .reversible_sim import Circuit


@dataclass(frozen=True)
class QroamV2CostEstimate:
    """Analytical resource cost for v2.0 QROAM (CZ-leaf + recursive MRX)."""

    table_size_n: int
    word_bits_b: int
    lam: int
    lam_uncompute: int
    uncompute_mode: str
    skip_unswap: bool
    select_ands: int
    swap_cswaps: int
    uncompute_ands: int
    total_non_clifford: int
    t_count_gidney_4t: int
    ancilla_qubits: int
    total_qubits: int
    qt_cost_t4: float
    qt_cost_raw: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _fanout_word(qc: Circuit, ctrl: Optional[int], out: Sequence[int], val: int) -> None:
    if val == 0:
        return
    for r, q in enumerate(out):
        if (val >> r) & 1:
            if ctrl is None:
                qc.x(q)
            else:
                qc.cx(ctrl, q)


def emit_naive_qrom(
    qc: Circuit,
    addr: Sequence[int],
    out: Sequence[int],
    table: Sequence[int],
    mode: str = "standard",
) -> None:
    """Baseline table lookup: one MCT per non-zero entry via 1 selector ancilla."""
    m = len(addr)
    if not table:
        return
    if m == 0:
        _fanout_word(qc, None, out, table[0])
        return
    (sel,) = qc.alloc_clean_ancillas(1)
    for j, val in enumerate(table):
        if val == 0:
            continue
        for bit_idx in range(m):
            if ((j >> bit_idx) & 1) == 0:
                qc.x(addr[bit_idx])
        emit_mct(qc, addr, sel, mode=mode)
        _fanout_word(qc, sel, out, val)
        emit_mct(qc, addr, sel, mode=mode)
        for bit_idx in range(m):
            if ((j >> bit_idx) & 1) == 0:
                qc.x(addr[bit_idx])
    qc.free_clean_ancillas([sel])


def _unary_iter_recurse(
    qc: Circuit,
    addr: Sequence[int],
    bit_idx: int,
    lo: int,
    hi: int,
    ctrl: Optional[int],
    n_entries: int,
    on_leaf,
    mode: str,
) -> None:
    if lo >= n_entries:
        return
    if bit_idx < 0:
        on_leaf(ctrl, lo)
        return

    split = lo + (1 << bit_idx)
    left_exists = lo < n_entries and lo < split
    right_exists = split < n_entries and split < hi
    if not left_exists and not right_exists:
        return

    a_q = addr[bit_idx]
    if left_exists and right_exists:
        qc.x(a_q)
        if ctrl is None:
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, lo, split, a_q, n_entries, on_leaf, mode
            )
            qc.x(a_q)
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, split, hi, a_q, n_entries, on_leaf, mode
            )
        else:
            (child,) = qc.alloc_clean_ancillas(1)
            if mode == "gidney":
                qc.logical_and(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, lo, split, child, n_entries, on_leaf, mode
            )
            qc.cx(ctrl, child)
            qc.x(a_q)
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, split, hi, child, n_entries, on_leaf, mode
            )
            if mode == "gidney":
                qc.logical_unand(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            qc.free_clean_ancillas([child])
    elif left_exists:
        qc.x(a_q)
        if ctrl is None:
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, lo, split, a_q, n_entries, on_leaf, mode
            )
        else:
            (child,) = qc.alloc_clean_ancillas(1)
            if mode == "gidney":
                qc.logical_and(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, lo, split, child, n_entries, on_leaf, mode
            )
            if mode == "gidney":
                qc.logical_unand(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            qc.free_clean_ancillas([child])
        qc.x(a_q)
    else:
        if ctrl is None:
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, split, hi, a_q, n_entries, on_leaf, mode
            )
        else:
            (child,) = qc.alloc_clean_ancillas(1)
            if mode == "gidney":
                qc.logical_and(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            _unary_iter_recurse(
                qc, addr, bit_idx - 1, split, hi, child, n_entries, on_leaf, mode
            )
            if mode == "gidney":
                qc.logical_unand(ctrl, a_q, child)
            else:
                qc.ccx(ctrl, a_q, child)
            qc.free_clean_ancillas([child])


def emit_unary_qrom(
    qc: Circuit,
    addr: Sequence[int],
    out: Sequence[int],
    table: Sequence[int],
    mode: str = "gidney",
) -> None:
    """Unary-Iteration QROM (Babbush et al. 2018)."""
    n_entries = len(table)
    if n_entries == 0:
        return
    m = len(addr)
    if n_entries > (1 << m):
        raise ValueError(f"Table size {n_entries} exceeds address space 2^{m}")
    if m == 0:
        _fanout_word(qc, None, out, table[0])
        return

    def _leaf(ctrl: Optional[int], idx: int) -> None:
        _fanout_word(qc, ctrl, out, table[idx])

    _unary_iter_recurse(qc, addr, m - 1, 0, 1 << m, None, n_entries, _leaf, mode)


def emit_unary_phase_oracle(
    qc: Circuit,
    addr: Sequence[int],
    parity_bits: Sequence[int],
    mode: str = "gidney",
) -> None:
    """Apply diagonal phase `(-1)^(parity_bits[addr])` via Unary Iteration."""
    n_entries = len(parity_bits)
    if n_entries == 0:
        return
    m = len(addr)
    if n_entries > (1 << m):
        raise ValueError(f"Parity table size {n_entries} exceeds 2^{m}")
    if m == 0:
        return

    def _leaf(ctrl: Optional[int], idx: int) -> None:
        if parity_bits[idx] & 1 and ctrl is not None:
            qc.z(ctrl)

    _unary_iter_recurse(qc, addr, m - 1, 0, 1 << m, None, n_entries, _leaf, mode)


def _select_swap_perm_words(lam: int, addr_lo_val: int) -> List[int]:
    """Return permutation `perm` such that `bank_after[pos] = bank_before[perm[pos]]`.

    Matches `_emit_select_swap_network(..., reverse=False)` exactly.
    """
    perm = list(range(lam))
    s = lam.bit_length() - 1
    for level in range(s):
        if ((addr_lo_val >> level) & 1) == 0:
            continue
        step = 1 << level
        stride = 1 << (level + 1)
        for base in range(0, lam, stride):
            i = base
            j = base + step
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def _emit_select_swap_network(
    qc: Circuit,
    addr_lo: Sequence[int],
    bank: Sequence[int],
    word_bits: int,
    mode: str,
    reverse: bool,
) -> None:
    s = len(addr_lo)
    lam = 1 << s
    levels = list(range(s - 1, -1, -1)) if reverse else list(range(s))
    for level in levels:
        step = 1 << level
        stride = 1 << (level + 1)
        ctrl = addr_lo[level]
        for base in range(0, lam, stride):
            left_off = base * word_bits
            right_off = (base + step) * word_bits
            for r in range(word_bits):
                emit_cswap(qc, ctrl, bank[left_off + r], bank[right_off + r], mode=mode)


def _best_cz_leaf_oracle_plan(n_entries: int, m: int) -> Tuple[int, int, int]:
    """Return `(cost_ands, lam_u, ancilla_peak)` for recursive CZ-leaf phase oracle.

    Uses exact ANF base cases for m <= 4 (0/0/1/2 worst-case ANDs) and searches
    optimal `lam_u` with recursive MRX uncomputation of `pbank`.
    """
    if m <= 2:
        return 0, 1, 0
    if m == 3:
        return 1, 1, 1
    if m == 4:
        return 2, 1, 1

    # Option 1: plain unary phase oracle (n_entries - 2 ANDs, m - 1 ancillas).
    best_cost = max(n_entries - 2, 0)
    best_lam_u = 1
    best_anc = max(m - 1, 0)

    # Option 2: load super-table into pbank (lam_u bits), CZ-leaf over addr_lo,
    # then either unitary re-load OR recursive MRX phase-fix on addr_hi.
    for exp in range(1, m):
        cand = 1 << exp
        n_sup = math.ceil(n_entries / cand)
        m_hi = m - exp
        sel_c = max(n_sup - 2, 0)
        cz_leaf_c = max(cand - 2, 0)
        # Unitary uncompute of pbank:
        u_cost = 2 * sel_c + cz_leaf_c
        u_anc = cand + max(m_hi - 1, exp - 1, 1)
        if u_cost < best_cost or (u_cost == best_cost and u_anc < best_anc):
            best_cost, best_lam_u, best_anc = u_cost, cand, u_anc

        # Recursive MRX uncompute of pbank:
        rec_c, _, rec_anc = _best_cz_leaf_oracle_plan(n_sup, m_hi)
        r_cost = sel_c + cz_leaf_c + rec_c
        r_anc = max(cand + max(m_hi - 1, exp - 1, 1), rec_anc)
        if r_cost < best_cost or (r_cost == best_cost and r_anc < best_anc):
            best_cost, best_lam_u, best_anc = r_cost, cand, r_anc

    return best_cost, best_lam_u, best_anc


def emit_cz_leaf_phase_oracle(
    qc: Circuit,
    addr: Sequence[int],
    parity_bits: Sequence[int],
    lam_u: Optional[int] = None,
    mode: str = "gidney",
    recursive_mrx_mask: int = 0,
    fixed_worst_case_ands: bool = True,
) -> None:
    """Apply diagonal phase `(-1)^(parity_bits[addr])` using CZ-leaf + recursive MRX.

    Replaces the v1.0 `2*(lam_u - 1)` CSWAP SelectSwap phase oracle with:
    1. ANF base cases for `len(addr) <= 4` (0/0/1/2 ANDs worst-case!)
    2. `emit_unary_qrom(addr_hi, pbank, super_table)` (`N/lam_u - 2` ANDs)
    3. Unary CZ-leaf scan on `addr_lo` (`lam_u - 2` ANDs, vs `2*(lam_u-1)` CSWAPs!)
    4. `MRX(pbank)` + recursive `emit_cz_leaf_phase_oracle` on `addr_hi` whenever
       strictly cheaper than a second `emit_unary_qrom`.
    """
    m = len(addr)
    n_entries = len(parity_bits)
    if n_entries == 0 or m == 0:
        return
    if n_entries > (1 << m):
        raise ValueError(f"Parity table size {n_entries} exceeds 2^{m}")

    if m <= 4:
        padded = [parity_bits[i] & 1 if i < n_entries else 0 for i in range(1 << m)]
        emit_bool_phase_oracle(
            qc,
            addr,
            padded,
            fixed_worst_case_ands=fixed_worst_case_ands,
            preserve_global_phase=True,
        )
        return

    if lam_u is None:
        _, chosen_lam_u, _ = _best_cz_leaf_oracle_plan(n_entries, m)
    else:
        chosen_lam_u = lam_u

    if chosen_lam_u == 1:
        emit_unary_phase_oracle(qc, addr, parity_bits, mode=mode)
        return

    u = chosen_lam_u.bit_length() - 1
    addr_lo = addr[:u]
    addr_hi = addr[u:]
    m_hi = len(addr_hi)
    num_super = math.ceil(n_entries / chosen_lam_u)
    super_table = []
    for s_idx in range(num_super):
        packed = 0
        for l_idx in range(chosen_lam_u):
            orig_idx = s_idx * chosen_lam_u + l_idx
            if orig_idx < n_entries and (parity_bits[orig_idx] & 1):
                packed |= 1 << l_idx
        super_table.append(packed)

    pbank = qc.alloc_clean_ancillas(chosen_lam_u)
    emit_unary_qrom(qc, addr_hi, pbank, super_table, mode=mode)

    # Unary CZ-leaf scan over addr_lo: exactly (lam_u - 2) ANDs, 0 CSWAPs!
    def _cz_leaf(ctrl: Optional[int], l_idx: int) -> None:
        if ctrl is not None:
            qc.cz(ctrl, pbank[l_idx])

    _unary_iter_recurse(
        qc, addr_lo, u - 1, 0, chosen_lam_u, None, chosen_lam_u, _cz_leaf, mode
    )

    # Choose cheaper uncompute of pbank: recursive MRX vs unitary reload.
    sel_uncomp_cost = max(num_super - 2, 0)
    rec_cost, _, _ = _best_cz_leaf_oracle_plan(num_super, m_hi)
    if rec_cost < sel_uncomp_cost:
        mask_p = recursive_mrx_mask & ((1 << chosen_lam_u) - 1)
        for i, q in enumerate(pbank):
            qc.mrx_fixed_phase(q, (mask_p >> i) & 1)
        hi_parities = [
            (super_table[s_idx] & mask_p).bit_count() & 1
            for s_idx in range(num_super)
        ]
        next_mask = ((recursive_mrx_mask >> 1) ^ 0x5A5A5A5A) & 0xFFFFFFFF
        emit_cz_leaf_phase_oracle(
            qc,
            addr_hi,
            hi_parities,
            lam_u=None,
            mode=mode,
            recursive_mrx_mask=next_mask,
            fixed_worst_case_ands=fixed_worst_case_ands,
        )
    else:
        emit_unary_qrom(qc, addr_hi, pbank, super_table, mode=mode)

    qc.free_clean_ancillas(pbank)


def emit_qroam_select_swap_v2(
    qc: Circuit,
    addr: Sequence[int],
    out: Sequence[int],
    table: Sequence[int],
    lam: int,
    mode: str = "gidney",
    uncompute_mode: str = "cz_leaf_phase_fix",
    lam_uncompute: Optional[int] = None,
    skip_unswap: bool = False,
    measurement_mask: int = 0,
    fixed_worst_case_ands: bool = True,
) -> None:
    """Windowed QROAM (SelectSwap) v2.0 lookup (`out ^= table[addr]`).

    - `uncompute_mode="unitary"`: exact reverse SWAP + reverse SELECT.
    - `uncompute_mode="cz_leaf_phase_fix"`: Berry-style X-basis bank measurement
      followed by our v2.0 CZ-leaf recursive MRX phase oracle.
    - When `skip_unswap=True` (valid with `cz_leaf_phase_fix`), the reverse
      `(lam - 1)*b` CSWAP tree is omitted completely! The phase oracle evaluates
      `popcount(m & P(addr_lo) D_{addr_hi}) mod 2` across all `N` addresses.
    """
    m = len(addr)
    b = len(out)
    n_entries = len(table)
    if n_entries == 0 or b == 0:
        return
    if n_entries > (1 << m):
        raise ValueError(f"Table size {n_entries} exceeds address space 2^{m}")
    if lam < 1 or (lam & (lam - 1)) != 0 or lam > (1 << m):
        raise ValueError(f"lam={lam} must be a power of 2 in [1, 2^{m}]")

    if lam == 1:
        emit_unary_qrom(qc, addr, out, table, mode=mode)
        return

    s = lam.bit_length() - 1
    addr_lo = addr[:s]
    addr_hi = addr[s:]
    num_super = math.ceil(n_entries / lam)
    super_table = []
    mask_word = (1 << b) - 1
    for s_idx in range(num_super):
        packed = 0
        for l_idx in range(lam):
            orig_idx = s_idx * lam + l_idx
            val = (table[orig_idx] & mask_word) if orig_idx < n_entries else 0
            packed |= val << (l_idx * b)
        super_table.append(packed)

    bank = qc.alloc_clean_ancillas(lam * b)
    emit_unary_qrom(qc, addr_hi, bank, super_table, mode=mode)
    _emit_select_swap_network(qc, addr_lo, bank, b, mode=mode, reverse=False)
    for r in range(b):
        qc.cx(bank[r], out[r])

    if uncompute_mode == "unitary":
        _emit_select_swap_network(qc, addr_lo, bank, b, mode=mode, reverse=True)
        emit_unary_qrom(qc, addr_hi, bank, super_table, mode=mode)
    elif uncompute_mode == "cz_leaf_phase_fix":
        rec_mask = (measurement_mask ^ 0xA5A5A5A5) & 0xFFFFFFFF
        if not skip_unswap:
            _emit_select_swap_network(qc, addr_lo, bank, b, mode=mode, reverse=True)
            for i, q in enumerate(bank):
                qc.mrx_fixed_phase(q, (measurement_mask >> i) & 1)
            parity_bits = [
                (super_table[s_idx] & measurement_mask).bit_count() & 1
                for s_idx in range(num_super)
            ]
            emit_cz_leaf_phase_oracle(
                qc,
                addr_hi,
                parity_bits,
                lam_u=lam_uncompute,
                mode=mode,
                recursive_mrx_mask=rec_mask,
                fixed_worst_case_ands=fixed_worst_case_ands,
            )
        else:
            # Skip SWAP_rev entirely! Measure permuted bank directly and fix phase
            # over full address (addr_hi, addr_lo).
            for i, q in enumerate(bank):
                qc.mrx_fixed_phase(q, (measurement_mask >> i) & 1)
            m_words = [
                (measurement_mask >> (pos * b)) & mask_word for pos in range(lam)
            ]
            full_parities = [0] * (1 << m)
            for lo_val in range(lam):
                perm = _select_swap_perm_words(lam, lo_val)
                # bank_after[pos] = D_{s_idx}[perm[pos]]
                # Parity = sum_pos popcount(m_words[pos] & D_{s_idx}[perm[pos]])
                # Pre-unpermute m_words onto original word indices for speed:
                orig_m = 0
                for pos in range(lam):
                    orig_m |= m_words[pos] << (perm[pos] * b)
                for s_idx in range(num_super):
                    idx = (s_idx << s) | lo_val
                    full_parities[idx] = (super_table[s_idx] & orig_m).bit_count() & 1
            emit_cz_leaf_phase_oracle(
                qc,
                addr,
                full_parities,
                lam_u=lam_uncompute,
                mode=mode,
                recursive_mrx_mask=rec_mask,
                fixed_worst_case_ands=fixed_worst_case_ands,
            )
    else:
        raise ValueError(f"Unsupported uncompute_mode: {uncompute_mode}")

    qc.free_clean_ancillas(bank)


def estimate_qroam_v2_cost(
    n_entries: int,
    word_bits: int,
    lam: int,
    uncompute_mode: str = "cz_leaf_phase_fix",
    skip_unswap: bool = False,
) -> QroamV2CostEstimate:
    """Analytical cost matching `emit_qroam_select_swap_v2` exactly."""
    m = max(1, math.ceil(math.log2(max(n_entries, 2))))
    if lam < 1 or (lam & (lam - 1)) != 0 or lam > (1 << m):
        raise ValueError(f"Invalid lam={lam} for N={n_entries}")

    s = lam.bit_length() - 1
    m_hi = m - s
    num_super = math.ceil(n_entries / lam)

    if lam == 1:
        sel_ands = max(n_entries - 2, 0)
        swap_cswaps = 0
        uncomp_ands = 0
        lam_u = 1
        anc = max(m - 1, 0)
        skip_eff = False
    else:
        sel_ands = max(num_super - 2, 0)
        if uncompute_mode == "unitary":
            skip_eff = False
            swap_cswaps = 2 * (lam - 1) * word_bits
            uncomp_ands = sel_ands
            lam_u = 1
            anc = lam * word_bits + max(m_hi - 1, 1)
        elif uncompute_mode == "cz_leaf_phase_fix":
            skip_eff = skip_unswap
            swap_cswaps = (lam - 1) * word_bits if skip_unswap else 2 * (lam - 1) * word_bits
            if not skip_unswap:
                uncomp_ands, lam_u, anc_ph = _best_cz_leaf_oracle_plan(num_super, m_hi)
            else:
                uncomp_ands, lam_u, anc_ph = _best_cz_leaf_oracle_plan(1 << m, m)
            anc_fwd = lam * word_bits + max(m_hi - 1, 1)
            anc = max(anc_fwd, anc_ph)
        else:
            raise ValueError(f"Unsupported uncompute_mode: {uncompute_mode}")

    total_nc = sel_ands + swap_cswaps + uncomp_ands
    t_4t = 4 * total_nc
    total_q = m + word_bits + anc
    return QroamV2CostEstimate(
        table_size_n=n_entries,
        word_bits_b=word_bits,
        lam=lam,
        lam_uncompute=lam_u,
        uncompute_mode=uncompute_mode,
        skip_unswap=skip_eff,
        select_ands=sel_ands,
        swap_cswaps=swap_cswaps,
        uncompute_ands=uncomp_ands,
        total_non_clifford=total_nc,
        t_count_gidney_4t=t_4t,
        ancilla_qubits=anc,
        total_qubits=total_q,
        qt_cost_t4=total_q * (t_4t / 4.0),
        qt_cost_raw=total_q * total_nc,
    )


def optimize_qroam_v2(
    n_entries: int,
    word_bits: int,
    max_ancillas: Optional[int] = None,
    objective: str = "toffoli",
    uncompute_mode: str = "cz_leaf_phase_fix",
) -> Tuple[QroamV2CostEstimate, List[QroamV2CostEstimate]]:
    """Search all `(lam, skip_unswap)` configurations and return `(best, sweep)`."""
    m = max(1, math.ceil(math.log2(max(n_entries, 2))))
    sweep: List[QroamV2CostEstimate] = []
    for exp in range(m + 1):
        lam = 1 << exp
        skip_opts = (False,) if (lam == 1 or uncompute_mode == "unitary") else (False, True)
        for skip_u in skip_opts:
            est = estimate_qroam_v2_cost(
                n_entries=n_entries,
                word_bits=word_bits,
                lam=lam,
                uncompute_mode=uncompute_mode,
                skip_unswap=skip_u,
            )
            if max_ancillas is not None and est.ancilla_qubits > max_ancillas:
                continue
            sweep.append(est)
    if not sweep:
        raise ValueError(f"No valid config satisfies max_ancillas={max_ancillas}")
    if objective == "toffoli":
        best = min(sweep, key=lambda e: (e.total_non_clifford, e.total_qubits))
    elif objective == "qt":
        best = min(sweep, key=lambda e: (e.qt_cost_t4, e.total_non_clifford))
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    return best, sweep
