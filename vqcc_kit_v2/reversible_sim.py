"""Bit-packed reversible + phase-tracked simulator and IR peephole pass (v2.0).

Supports exact verification of:
- Reversible classical logic: X, CX (CNOT), CCX (7T Toffoli)
- Gidney Temporary Logical-AND: AND (4T compute) and UNAND (0T X-basis
  measurement-based uncomputation with conditional CZ phase fixup)
- Diagonal phase gates: Z, S, S_DAG, T, T_DAG, CZ, CCZ (tracked mod 8 in
  units of pi/4 across all shots simultaneously)
- Clean ancilla pool allocation with strict |0> enforcement on free/exit
- X-basis measurement + classical reset (MRX) for phase-fixup QROAM and
  tower-field GF(2^m) quadratic uncomputation
- Conservative reversible peephole cancellation (X-X, CX-CX, Z-Z, CZ-CZ,
  S/T phase merging, safe commutation) and depth counting
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ResourceMetrics:
    """Exact gate, depth, qubit, and competition-aligned cost metrics."""

    qubits: int
    data_qubits: int
    ancilla_peak_qubits: int
    x_count: int
    cnot_count: int
    cz_count: int
    phase_clifford_count: int
    single_t_count: int
    ccx_count: int
    and_compute_count: int
    and_uncompute_count: int
    mrx_count: int
    conditional_cz_worst_case: int
    t_count: int
    raw_non_clifford_gates: int
    two_qubit_depth: int
    t_depth: int
    toffoli_equiv_t4: float
    cost_invsqrt_t4: float
    cost_invsqrt_raw_toff: float
    cost_dqi_unit_r_t4: float
    cost_dqi_unit_r_raw_toff: float
    cost_dfthcsos_unit_lam_t4: float
    cost_dfthcsos_unit_lam_raw_toff: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class SimulationResult:
    """Outcome of a bit-packed classical + phase verification run."""

    num_shots: int
    final_registers: Dict[str, List[int]]
    phases_pi_over_4: List[int]
    unand_m_mode: str
    max_phase_error: int
    dirty_ancillas_at_end: List[int]
    mrx_outcomes: Dict[int, List[int]]

    @property
    def all_ancillas_clean(self) -> bool:
        return len(self.dirty_ancillas_at_end) == 0


def dqi_penalty_r(epsilon_plus: float) -> float:
    """Competition DQI repetition penalty R(eps) = ln(2) - ln(0.5 + 2*sqrt(eps))."""
    if epsilon_plus < 0.0:
        raise ValueError("epsilon_plus must be non-negative")
    inner = 0.5 + 2.0 * math.sqrt(epsilon_plus)
    if inner <= 0.0:
        raise ValueError("Invalid epsilon_plus yielding non-positive log argument")
    return math.log(2.0) - math.log(inner)


def dfthcsos_lambda_eff(e_gap: float, capital_lambda: float) -> float:
    """Competition dfthcsos scaling lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))."""
    term = e_gap * (2.0 * capital_lambda - e_gap)
    if term < 0.0:
        raise ValueError("E_gap * (2*Lambda - E_gap) must be non-negative")
    return math.sqrt(term)


def _add_phase_mod8(
    p0: int, p1: int, p2: int, mask: int, delta_mod8: int
) -> Tuple[int, int, int]:
    """Add `delta_mod8` (in {0..7}, units of pi/4) to every shot in `mask`."""
    d = delta_mod8 & 7
    if d == 0 or mask == 0:
        return p0, p1, p2
    if d == 4:
        return p0, p1, p2 ^ mask
    if d == 2:
        c2 = p1 & mask
        return p0, p1 ^ mask, p2 ^ c2
    if d == 6:
        c2 = p1 & mask
        return p0, p1 ^ mask, p2 ^ c2 ^ mask
    if d == 1:
        c1 = p0 & mask
        c2 = p1 & c1
        return p0 ^ mask, p1 ^ c1, p2 ^ c2
    if d == 7:
        b0 = (~p0) & mask
        b1 = (~p1) & b0
        return p0 ^ mask, p1 ^ b0, p2 ^ b1
    if d == 3:
        p0, p1, p2 = _add_phase_mod8(p0, p1, p2, mask, 1)
        return _add_phase_mod8(p0, p1, p2, mask, 2)
    p0, p1, p2 = _add_phase_mod8(p0, p1, p2, mask, 1)
    return _add_phase_mod8(p0, p1, p2, mask, 4)


def pack_register_values(values: Sequence[int], width: int) -> List[int]:
    """Pack per-shot integers into per-qubit Python bitvector ints (LSB first)."""
    bitvecs = [0] * width
    for shot_idx, val in enumerate(values):
        v = int(val)
        if v < 0 or v >= (1 << width):
            raise ValueError(f"Value {val} out of range for width {width}")
        bit = 1 << shot_idx
        for q_offset in range(width):
            if (v >> q_offset) & 1:
                bitvecs[q_offset] |= bit
    return bitvecs


def unpack_register_values(
    state: Sequence[int], qubits: Sequence[int], num_shots: int
) -> List[int]:
    """Unpack per-qubit Python bitvector ints back into per-shot integers."""
    out = [0] * num_shots
    for q_offset, q_idx in enumerate(qubits):
        bv = state[q_idx]
        if bv == 0:
            continue
        weight = 1 << q_offset
        while bv:
            lsb = bv & -bv
            shot_idx = lsb.bit_length() - 1
            out[shot_idx] |= weight
            bv ^= lsb
    return out


def _op_qubits(op: tuple) -> Tuple[int, ...]:
    kind = op[0]
    if kind in ("X", "Z", "S", "S_DAG", "T", "T_DAG", "ASSERT_ZERO"):
        return (op[1],)
    if kind == "MRX":
        return (op[1],)
    if kind in ("CX", "CZ"):
        return (op[1], op[2])
    if kind in ("CCX", "CCZ", "AND", "UNAND"):
        return (op[1], op[2], op[3])
    raise ValueError(f"Unknown op kind: {kind}")


class Circuit:
    """Mutable kickmix-style reversible quantum circuit builder & verifier."""

    def __init__(self, name: str = "vqcc_v2_circuit") -> None:
        self.name = name
        self.ops: List[tuple] = []
        self._num_qubits = 0
        self._registers: Dict[str, List[int]] = {}
        self._data_qubits: List[int] = []
        self._ancilla_qubits: set[int] = set()
        self._free_ancillas: List[int] = []

    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def registers(self) -> Dict[str, List[int]]:
        return {k: list(v) for k, v in self._registers.items()}

    def clone(self, new_name: Optional[str] = None) -> "Circuit":
        c = Circuit(name=new_name or self.name)
        c.ops = list(self.ops)
        c._num_qubits = self._num_qubits
        c._registers = {k: list(v) for k, v in self._registers.items()}
        c._data_qubits = list(self._data_qubits)
        c._ancilla_qubits = set(self._ancilla_qubits)
        c._free_ancillas = list(self._free_ancillas)
        return c

    def alloc_register(self, width: int, name: str) -> List[int]:
        if width < 0:
            raise ValueError("Register width must be non-negative")
        if name in self._registers:
            raise ValueError(f"Register '{name}' already exists")
        qubits = list(range(self._num_qubits, self._num_qubits + width))
        self._num_qubits += width
        self._registers[name] = qubits
        self._data_qubits.extend(qubits)
        return list(qubits)

    def alloc_clean_ancillas(self, count: int) -> List[int]:
        if count < 0:
            raise ValueError("Ancilla count must be non-negative")
        out: List[int] = []
        while len(out) < count and self._free_ancillas:
            out.append(self._free_ancillas.pop())
        remaining = count - len(out)
        if remaining > 0:
            new_qs = list(range(self._num_qubits, self._num_qubits + remaining))
            self._num_qubits += remaining
            self._ancilla_qubits.update(new_qs)
            out.extend(new_qs)
        return out

    def free_clean_ancillas(self, qubits: Sequence[int]) -> None:
        for q in qubits:
            if q not in self._ancilla_qubits:
                raise ValueError(f"Qubit {q} is not a managed clean ancilla")
            if q in self._free_ancillas:
                raise ValueError(f"Double free of ancilla qubit {q}")
            self.ops.append(("ASSERT_ZERO", q))
            self._free_ancillas.append(q)

    def x(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("X", target))

    def cx(self, ctrl: int, target: int) -> None:
        self._check_qubit(ctrl)
        self._check_qubit(target)
        if ctrl == target:
            raise ValueError(f"CX control and target must differ ({ctrl})")
        self.ops.append(("CX", ctrl, target))

    def ccx(self, c1: int, c2: int, target: int) -> None:
        self._check_distinct(c1, c2, target, label="CCX")
        self.ops.append(("CCX", c1, c2, target))

    def logical_and(self, c1: int, c2: int, target: int) -> None:
        """Gidney (2018) Temporary Logical-AND compute: 4 T-gates, target must be |0>."""
        self._check_distinct(c1, c2, target, label="AND")
        self.ops.append(("AND", c1, c2, target))

    def logical_unand(self, c1: int, c2: int, target: int) -> None:
        """Gidney (2018) measurement-based uncomputation: 0 T-gates, conditional CZ."""
        self._check_distinct(c1, c2, target, label="UNAND")
        self.ops.append(("UNAND", c1, c2, target))

    def z(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("Z", target))

    def s(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("S", target))

    def s_dag(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("S_DAG", target))

    def t(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("T", target))

    def t_dag(self, target: int) -> None:
        self._check_qubit(target)
        self.ops.append(("T_DAG", target))

    def cz(self, c1: int, c2: int) -> None:
        self._check_distinct(c1, c2, label="CZ")
        self.ops.append(("CZ", c1, c2))

    def ccz(self, c1: int, c2: int, c3: int) -> None:
        self._check_distinct(c1, c2, c3, label="CCZ")
        self.ops.append(("CCZ", c1, c2, c3))

    def mrx_fixed_phase(self, target: int, forced_outcome: int = 1) -> None:
        """Measure `target` in X-basis, apply Z-measurement phase, reset to |0>."""
        self._check_qubit(target)
        if forced_outcome not in (0, 1):
            raise ValueError("forced_outcome must be 0 or 1")
        self.ops.append(("MRX", target, forced_outcome))

    def _check_qubit(self, q: int) -> None:
        if q < 0 or q >= self._num_qubits:
            raise IndexError(f"Qubit index {q} out of bounds [0, {self._num_qubits})")

    def _check_distinct(self, *args: int, label: str = "gate") -> None:
        for q in args:
            self._check_qubit(q)
        if len(set(args)) != len(args):
            raise ValueError(f"{label} qubits must be distinct, got {args}")

    def _compute_depths(self) -> Tuple[int, int]:
        """Compute exact dependency-based (two_qubit_depth, t_depth)."""
        wire_2q = [0] * self._num_qubits
        wire_t = [0] * self._num_qubits
        for op in self.ops:
            kind = op[0]
            if kind == "ASSERT_ZERO":
                continue
            qs = _op_qubits(op)
            if kind in ("CX", "CZ"):
                d = max(wire_2q[q] for q in qs) + 1
                dt = max(wire_t[q] for q in qs)
                for q in qs:
                    wire_2q[q] = d
                    wire_t[q] = dt
            elif kind in ("CCX", "CCZ"):
                d2 = max(wire_2q[q] for q in qs) + 1
                dt = max(wire_t[q] for q in qs) + 3  # 7T CCX/CCZ T-depth = 3
                for q in qs:
                    wire_2q[q] = d2
                    wire_t[q] = dt
            elif kind == "AND":
                d2 = max(wire_2q[q] for q in qs) + 1
                dt = max(wire_t[q] for q in qs) + 2  # 4T Logical-AND T-depth = 2
                for q in qs:
                    wire_2q[q] = d2
                    wire_t[q] = dt
            elif kind == "UNAND":
                d2 = max(wire_2q[q] for q in qs) + 1
                dt = max(wire_t[q] for q in qs)
                for q in qs:
                    wire_2q[q] = d2
                    wire_t[q] = dt
            elif kind in ("T", "T_DAG"):
                dt = wire_t[qs[0]] + 1
                wire_t[qs[0]] = dt
        return max(wire_2q, default=0), max(wire_t, default=0)

    def metrics(self) -> ResourceMetrics:
        x_cnt = 0
        cx_cnt = 0
        cz_cnt = 0
        cliff_phase = 0
        single_t = 0
        ccx_cnt = 0
        and_c = 0
        and_u = 0
        mrx_cnt = 0

        for op in self.ops:
            kind = op[0]
            if kind == "X":
                x_cnt += 1
            elif kind == "CX":
                cx_cnt += 1
            elif kind == "CZ":
                cz_cnt += 1
            elif kind in ("Z", "S", "S_DAG"):
                cliff_phase += 1
            elif kind in ("T", "T_DAG"):
                single_t += 1
            elif kind in ("CCX", "CCZ"):
                ccx_cnt += 1
            elif kind == "AND":
                and_c += 1
            elif kind == "UNAND":
                and_u += 1
            elif kind == "MRX":
                mrx_cnt += 1
            elif kind == "ASSERT_ZERO":
                pass
            else:
                raise ValueError(f"Unknown op kind: {kind}")

        t_total = 7 * ccx_cnt + 4 * and_c + single_t
        raw_nc = ccx_cnt + and_c
        toff_equiv = t_total / 4.0
        q = self._num_qubits
        d2, dt = self._compute_depths()

        return ResourceMetrics(
            qubits=q,
            data_qubits=len(self._data_qubits),
            ancilla_peak_qubits=len(self._ancilla_qubits),
            x_count=x_cnt,
            cnot_count=cx_cnt,
            cz_count=cz_cnt,
            phase_clifford_count=cliff_phase,
            single_t_count=single_t,
            ccx_count=ccx_cnt,
            and_compute_count=and_c,
            and_uncompute_count=and_u,
            mrx_count=mrx_cnt,
            conditional_cz_worst_case=and_u,
            t_count=t_total,
            raw_non_clifford_gates=raw_nc,
            two_qubit_depth=d2,
            t_depth=dt,
            toffoli_equiv_t4=toff_equiv,
            cost_invsqrt_t4=q * toff_equiv,
            cost_invsqrt_raw_toff=q * raw_nc,
            cost_dqi_unit_r_t4=(q * q) * toff_equiv,
            cost_dqi_unit_r_raw_toff=(q * q) * raw_nc,
            cost_dfthcsos_unit_lam_t4=q * toff_equiv,
            cost_dfthcsos_unit_lam_raw_toff=q * raw_nc,
        )

    def simulate(
        self,
        initial_registers: Dict[str, Sequence[int]],
        unand_m_mode: str = "worst_case_m1",
        seed: int = 0,
        expected_phase_mod8: int = 0,
    ) -> SimulationResult:
        """Simulate all shots simultaneously using bit-packed Python integers."""
        if not initial_registers:
            num_shots = 1
        else:
            lengths = {len(v) for v in initial_registers.values()}
            if len(lengths) != 1:
                raise ValueError(f"All input registers must have equal shot count: {lengths}")
            num_shots = next(iter(lengths))

        full_mask = (1 << num_shots) - 1
        state = [0] * self._num_qubits
        for reg_name, vals in initial_registers.items():
            if reg_name not in self._registers:
                raise KeyError(f"Unknown register '{reg_name}'")
            reg_qs = self._registers[reg_name]
            packed = pack_register_values(vals, len(reg_qs))
            for q_idx, bv in zip(reg_qs, packed):
                state[q_idx] = bv

        p0 = p1 = p2 = 0
        rng = random.Random(seed)
        mrx_outcomes: Dict[int, List[int]] = {}

        for op_idx, op in enumerate(self.ops):
            kind = op[0]
            if kind == "X":
                state[op[1]] ^= full_mask
            elif kind == "CX":
                state[op[2]] ^= state[op[1]]
            elif kind == "CCX":
                state[op[3]] ^= state[op[1]] & state[op[2]]
            elif kind == "AND":
                c1, c2, t = op[1], op[2], op[3]
                if state[t] != 0:
                    bad_shot = (state[t] & -state[t]).bit_length() - 1
                    raise AssertionError(
                        f"Logical-AND precondition violated at op {op_idx}: "
                        f"target qubit {t} is not |0> on shot {bad_shot}"
                    )
                state[t] = state[c1] & state[c2]
            elif kind == "UNAND":
                c1, c2, t = op[1], op[2], op[3]
                mismatch = state[t] ^ (state[c1] & state[c2])
                if mismatch != 0:
                    bad_shot = (mismatch & -mismatch).bit_length() - 1
                    raise AssertionError(
                        f"Logical-UNAND precondition violated at op {op_idx}: "
                        f"target qubit {t} != (q{c1} & q{c2}) on shot {bad_shot}"
                    )
                if unand_m_mode == "worst_case_m1":
                    m = full_mask
                elif unand_m_mode == "m0":
                    m = 0
                elif unand_m_mode == "rng":
                    m = rng.getrandbits(num_shots)
                else:
                    raise ValueError(f"Unknown unand_m_mode: {unand_m_mode}")
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, m & state[t], 4)
                state[t] = 0
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, m & state[c1] & state[c2], 4)
            elif kind == "Z":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]], 4)
            elif kind == "S":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]], 2)
            elif kind == "S_DAG":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]], 6)
            elif kind == "T":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]], 1)
            elif kind == "T_DAG":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]], 7)
            elif kind == "CZ":
                p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[op[1]] & state[op[2]], 4)
            elif kind == "CCZ":
                p0, p1, p2 = _add_phase_mod8(
                    p0, p1, p2, state[op[1]] & state[op[2]] & state[op[3]], 4
                )
            elif kind == "MRX":
                t, forced = op[1], op[2]
                if forced == 1:
                    p0, p1, p2 = _add_phase_mod8(p0, p1, p2, state[t], 4)
                    mrx_outcomes[t] = [1] * num_shots
                else:
                    mrx_outcomes[t] = [0] * num_shots
                state[t] = 0
            elif kind == "ASSERT_ZERO":
                q = op[1]
                if state[q] != 0:
                    bad_shot = (state[q] & -state[q]).bit_length() - 1
                    raise AssertionError(
                        f"Ancilla qubit {q} freed while non-zero at op {op_idx} "
                        f"(shot {bad_shot})"
                    )
            else:
                raise ValueError(f"Unknown op kind: {kind}")

        dirty = [q for q in sorted(self._ancilla_qubits) if state[q] != 0]
        final_regs = {
            reg_name: unpack_register_values(state, reg_qs, num_shots)
            for reg_name, reg_qs in self._registers.items()
        }
        phases = [
            ((p0 >> s) & 1) | (((p1 >> s) & 1) << 1) | (((p2 >> s) & 1) << 2)
            for s in range(num_shots)
        ]
        max_err = max((abs(ph - (expected_phase_mod8 & 7)) for ph in phases), default=0)

        return SimulationResult(
            num_shots=num_shots,
            final_registers=final_regs,
            phases_pi_over_4=phases,
            unand_m_mode=unand_m_mode,
            max_phase_error=max_err,
            dirty_ancillas_at_end=dirty,
            mrx_outcomes=mrx_outcomes,
        )

    def to_ir_text(self) -> str:
        """Export deterministic kickmix-style human-readable text IR."""
        lines = [
            f"# VQCC v2.0 kickmix-style IR: {self.name}",
            f"# qubits={self._num_qubits} ops={len(self.ops)}",
        ]
        for reg_name, reg_qs in self._registers.items():
            lines.append(f"REG {reg_name} {reg_qs}")
        for op in self.ops:
            if op[0] == "ASSERT_ZERO":
                continue
            lines.append(" ".join(str(x) for x in op))
        return "\n".join(lines) + "\n"


_PHASE_MOD8 = {"T": 1, "S": 2, "Z": 4, "S_DAG": 6, "T_DAG": 7}
_MOD8_TO_OPS: Dict[int, Tuple[str, ...]] = {
    0: (),
    1: ("T",),
    2: ("S",),
    3: ("S", "T"),
    4: ("Z",),
    5: ("Z", "T"),
    6: ("S_DAG",),
    7: ("T_DAG",),
}


def optimize_reversible_ir(qc: Circuit, max_rounds: int = 8) -> Circuit:
    """Exact peephole optimizer for kickmix reversible circuits.

    Cancels adjacent self-inverse pairs (X-X, CX-CX, CZ-CZ, CCX-CCX, CCZ-CCZ),
    merges diagonal single-qubit phases mod 8 (T+T->S, T+T_DAG->I, S+S->Z),
    and performs safe commutation across disjoint/commuting gates (CX-CX same
    control or same target, X past CX target, CZ symmetry, etc.).
    Never touches ASSERT_ZERO or MRX ordering relative to dependent wires.
    """
    ops = list(qc.ops)

    def _canonical(op: tuple) -> tuple:
        if op[0] == "CZ":
            a, b = op[1], op[2]
            return ("CZ", min(a, b), max(a, b))
        if op[0] == "CCZ":
            a, b, c = sorted((op[1], op[2], op[3]))
            return ("CCZ", a, b, c)
        if op[0] == "CCX":
            c1, c2, t = op[1], op[2], op[3]
            return ("CCX", min(c1, c2), max(c1, c2), t)
        return op

    def _commutes_with(a: tuple, b: tuple) -> bool:
        if a[0] == "ASSERT_ZERO" or b[0] == "ASSERT_ZERO":
            return False
        qa = set(_op_qubits(a))
        qb = set(_op_qubits(b))
        if qa.isdisjoint(qb):
            return True
        ka, kb = a[0], b[0]
        if ka == "MRX" or kb == "MRX":
            return False
        if ka == "AND" or kb == "AND" or ka == "UNAND" or kb == "UNAND":
            return False
        # Pure diagonal gates commute with each other.
        diag = {"Z", "S", "S_DAG", "T", "T_DAG", "CZ", "CCZ"}
        if ka in diag and kb in diag:
            return True
        # CX commutation rules.
        if ka == "CX" and kb == "CX":
            return a[1] == b[1] or a[2] == b[2]
        if ka == "X" and kb == "CX":
            return a[1] == b[2]
        if ka == "CX" and kb == "X":
            return b[1] == a[2]
        if ka in diag and kb == "CX":
            return b[2] not in qa
        if ka == "CX" and kb in diag:
            return a[2] not in qb
        return False

    for _ in range(max_rounds):
        changed = False
        out: List[tuple] = []
        for raw_op in ops:
            op = _canonical(raw_op)
            if op[0] in ("ASSERT_ZERO", "MRX", "AND", "UNAND"):
                out.append(op)
                continue
            qs = set(_op_qubits(op))
            merged = False
            # Scan backwards through commuting gates for cancellation / merging.
            for idx in range(len(out) - 1, -1, -1):
                prev = out[idx]
                pqs = set(_op_qubits(prev))
                if pqs.isdisjoint(qs):
                    continue
                if prev == op and op[0] in ("X", "CX", "CZ", "CCX", "CCZ"):
                    del out[idx]
                    changed = True
                    merged = True
                    break
                if (
                    op[0] in _PHASE_MOD8
                    and prev[0] in _PHASE_MOD8
                    and op[1] == prev[1]
                ):
                    total = (_PHASE_MOD8[prev[0]] + _PHASE_MOD8[op[0]]) & 7
                    repl = [(g, op[1]) for g in _MOD8_TO_OPS[total]]
                    out[idx : idx + 1] = repl
                    changed = True
                    merged = True
                    break
                if not _commutes_with(prev, op):
                    break
            if not merged:
                out.append(op)
        ops = out
        if not changed:
            break

    res = qc.clone()
    res.ops = ops
    return res
