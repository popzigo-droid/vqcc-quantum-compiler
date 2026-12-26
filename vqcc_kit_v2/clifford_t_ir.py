"""Universal Clifford+T / continuous-rotation IR and exact unitary verifier.

Supports exact NumPy `complex128` matrix construction up to 8 qubits (256x256),
global-phase-exact equivalence checking (`||U_orig - e^(i*phi)*U_opt|| < 1e-10`),
and exact dependency-based `T-depth` and `2Q-depth` resource metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


_INV_SQRT2 = 1.0 / math.sqrt(2.0)

_GATE_1Q: Dict[str, np.ndarray] = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "H": np.array([[1, 1], [1, -1]], dtype=np.complex128) * _INV_SQRT2,
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "SDG": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    "T": np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128),
    "TDG": np.array([[1, 0], [0, np.exp(-1j * math.pi / 4.0)]], dtype=np.complex128),
}


def rz_matrix(theta: float) -> np.ndarray:
    h = 0.5 * theta
    return np.array(
        [[np.exp(-1j * h), 0.0], [0.0, np.exp(1j * h)]], dtype=np.complex128
    )


def rx_matrix(theta: float) -> np.ndarray:
    h = 0.5 * theta
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry_matrix(theta: float) -> np.ndarray:
    h = 0.5 * theta
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rzz_matrix(theta: float) -> np.ndarray:
    e_m = np.exp(-0.5j * theta)
    e_p = np.exp(0.5j * theta)
    return np.diag([e_m, e_p, e_p, e_m]).astype(np.complex128)


def wrap_angle(theta: float) -> float:
    """Wrap angle to `(-pi, pi]` (for RZ modulo `2*pi`, preserving global sign)."""
    two_pi = 2.0 * math.pi
    x = (theta + math.pi) % two_pi - math.pi
    if abs(x + math.pi) < 1e-13:
        x = math.pi
    return x


def angle_to_clifford_t_gate(theta: float, tol: float = 1e-11) -> Optional[str]:
    """Identify `RZ(theta)` equal (up to global phase) to an exact Clifford+T gate.

    Returns one of `"I"`, `"T"`, `"S"`, `"ST"`, `"Z"`, `"ZT"`, `"SDG"`, `"TDG"`,
    or `None` if `theta` is not a multiple of `pi/4`.
    """
    mod = theta % (2.0 * math.pi)
    k_float = mod / (math.pi / 4.0)
    k_round = round(k_float)
    if abs(k_float - k_round) * (math.pi / 4.0) > tol:
        return None
    k = k_round % 8
    return {
        0: "I",
        1: "T",
        2: "S",
        3: "ST",
        4: "Z",
        5: "ZT",
        6: "SDG",
        7: "TDG",
    }[k]


@dataclass(frozen=True)
class Gate:
    """Immutable universal gate instruction."""

    name: str
    qubits: Tuple[int, ...]
    param: float = 0.0

    def is_two_qubit(self) -> bool:
        return len(self.qubits) == 2

    def is_three_qubit(self) -> bool:
        return len(self.qubits) == 3


@dataclass(frozen=True)
class CliffordTMetrics:
    """Comprehensive resource metrics for universal / Clifford+T circuits."""

    num_qubits: int
    total_gates: int
    t_count: int
    t_depth: int
    rz_non_clifford_count: int
    cnot_count: int
    cz_count: int
    swap_count: int
    two_qubit_count: int
    two_qubit_depth: int
    ccx_count: int
    ccz_count: int
    h_count: int
    single_qubit_count: int
    effective_t_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _apply_1q_inplace(u: np.ndarray, mat: np.ndarray, q: int, n: int) -> None:
    """Left-multiply 2^n x 2^n matrix `u` by 1-qubit gate `mat` on qubit `q` (LSB=0)."""
    dim = 1 << n
    # Reshape axis corresponding to qubit q (bit q => axis n-1-q in big-endian).
    u_view = u.reshape((1 << (n - 1 - q), 2, 1 << q, dim))
    a = u_view[:, 0, :, :].copy()
    b = u_view[:, 1, :, :].copy()
    u_view[:, 0, :, :] = mat[0, 0] * a + mat[0, 1] * b
    u_view[:, 1, :, :] = mat[1, 0] * a + mat[1, 1] * b


def _apply_cx_inplace(u: np.ndarray, ctrl: int, tgt: int, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    c_mask = 1 << ctrl
    t_mask = 1 << tgt
    active = idx[(idx & c_mask) != 0]
    partner = active ^ t_mask
    # Swap only half the pairs (where target bit is 0).
    lo = active[(active & t_mask) == 0]
    hi = lo ^ t_mask
    tmp = u[lo, :].copy()
    u[lo, :] = u[hi, :]
    u[hi, :] = tmp


def _apply_cz_inplace(u: np.ndarray, q0: int, q1: int, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    mask = ((idx >> q0) & 1) & ((idx >> q1) & 1)
    u[mask == 1, :] *= -1.0


def _apply_swap_inplace(u: np.ndarray, q0: int, q1: int, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    b0 = (idx >> q0) & 1
    b1 = (idx >> q1) & 1
    lo = idx[(b0 == 0) & (b1 == 1)]
    hi = lo ^ (1 << q0) ^ (1 << q1)
    tmp = u[lo, :].copy()
    u[lo, :] = u[hi, :]
    u[hi, :] = tmp


def _apply_ccx_inplace(u: np.ndarray, c1: int, c2: int, tgt: int, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    mask = (((idx >> c1) & 1) & ((idx >> c2) & 1)) == 1
    active = idx[mask]
    lo = active[((active >> tgt) & 1) == 0]
    hi = lo ^ (1 << tgt)
    tmp = u[lo, :].copy()
    u[lo, :] = u[hi, :]
    u[hi, :] = tmp


def _apply_ccz_inplace(u: np.ndarray, c1: int, c2: int, c3: int, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    mask = (((idx >> c1) & 1) & ((idx >> c2) & 1) & ((idx >> c3) & 1)) == 1
    u[mask, :] *= -1.0


def _apply_rzz_inplace(u: np.ndarray, q0: int, q1: int, theta: float, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    parity = ((idx >> q0) ^ (idx >> q1)) & 1
    e_m = np.exp(-0.5j * theta)
    e_p = np.exp(0.5j * theta)
    phases = np.where(parity == 0, e_m, e_p)
    u *= phases[:, None]


def _apply_cp_inplace(u: np.ndarray, q0: int, q1: int, theta: float, n: int) -> None:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    both = (((idx >> q0) & 1) & ((idx >> q1) & 1)) == 1
    u[both, :] *= np.exp(1j * theta)


def _apply_2q_dense_inplace(
    u: np.ndarray, mat4: np.ndarray, q0: int, q1: int, n: int
) -> None:
    """Apply 4x4 matrix on `(q0=LSB, q1=MSB)` to `u`."""
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    base = idx[(((idx >> q0) & 1) == 0) & (((idx >> q1) & 1) == 0)]
    i0 = base
    i1 = base | (1 << q0)
    i2 = base | (1 << q1)
    i3 = base | (1 << q0) | (1 << q1)
    rows = np.stack([u[i0, :], u[i1, :], u[i2, :], u[i3, :]], axis=0)
    res = np.einsum("ij,jkl->ikl", mat4, rows.reshape(4, len(base), dim))
    u[i0, :] = res[0]
    u[i1, :] = res[1]
    u[i2, :] = res[2]
    u[i3, :] = res[3]


class CliffordTCircuit:
    """Mutable universal Clifford+T / rotation quantum circuit."""

    def __init__(self, num_qubits: int, name: str = "vqcc_ct") -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        self.num_qubits = num_qubits
        self.name = name
        self.gates: List[Gate] = []

    def clone(self, name: Optional[str] = None) -> "CliffordTCircuit":
        out = CliffordTCircuit(self.num_qubits, name or self.name)
        out.gates = list(self.gates)
        return out

    def _chk(self, *qs: int) -> None:
        for q in qs:
            if q < 0 or q >= self.num_qubits:
                raise IndexError(f"Qubit {q} out of bounds [0, {self.num_qubits})")
        if len(set(qs)) != len(qs):
            raise ValueError(f"Duplicate qubits in gate: {qs}")

    def add(self, name: str, qubits: Sequence[int], param: float = 0.0) -> None:
        qs = tuple(int(q) for q in qubits)
        self._chk(*qs)
        self.gates.append(Gate(name.upper(), qs, float(param)))

    def h(self, q: int) -> None:
        self.add("H", (q,))

    def x(self, q: int) -> None:
        self.add("X", (q,))

    def y(self, q: int) -> None:
        self.add("Y", (q,))

    def z(self, q: int) -> None:
        self.add("Z", (q,))

    def s(self, q: int) -> None:
        self.add("S", (q,))

    def sdg(self, q: int) -> None:
        self.add("SDG", (q,))

    def t(self, q: int) -> None:
        self.add("T", (q,))

    def tdg(self, q: int) -> None:
        self.add("TDG", (q,))

    def rz(self, theta: float, q: int) -> None:
        self.add("RZ", (q,), theta)

    def rx(self, theta: float, q: int) -> None:
        self.add("RX", (q,), theta)

    def ry(self, theta: float, q: int) -> None:
        self.add("RY", (q,), theta)

    def cx(self, c: int, t: int) -> None:
        self.add("CX", (c, t))

    def cz(self, a: int, b: int) -> None:
        self.add("CZ", (a, b))

    def swap(self, a: int, b: int) -> None:
        self.add("SWAP", (a, b))

    def rzz(self, theta: float, a: int, b: int) -> None:
        self.add("RZZ", (a, b), theta)

    def cp(self, theta: float, c: int, t: int) -> None:
        self.add("CP", (c, t), theta)

    def ccx(self, c1: int, c2: int, t: int) -> None:
        self.add("CCX", (c1, c2, t))

    def ccz(self, c1: int, c2: int, c3: int) -> None:
        self.add("CCZ", (c1, c2, c3))

    def to_unitary(self) -> np.ndarray:
        """Build exact `2^n x 2^n` unitary matrix (LSB = qubit 0)."""
        if self.num_qubits > 8:
            raise ValueError(
                f"Exact unitary build capped at 8 qubits, got {self.num_qubits}"
            )
        dim = 1 << self.num_qubits
        u = np.eye(dim, dtype=np.complex128)
        n = self.num_qubits
        for g in self.gates:
            nm = g.name
            if nm == "I":
                continue
            if nm in _GATE_1Q:
                _apply_1q_inplace(u, _GATE_1Q[nm], g.qubits[0], n)
            elif nm == "RZ":
                _apply_1q_inplace(u, rz_matrix(g.param), g.qubits[0], n)
            elif nm == "RX":
                _apply_1q_inplace(u, rx_matrix(g.param), g.qubits[0], n)
            elif nm == "RY":
                _apply_1q_inplace(u, ry_matrix(g.param), g.qubits[0], n)
            elif nm == "CX":
                _apply_cx_inplace(u, g.qubits[0], g.qubits[1], n)
            elif nm == "CZ":
                _apply_cz_inplace(u, g.qubits[0], g.qubits[1], n)
            elif nm == "SWAP":
                _apply_swap_inplace(u, g.qubits[0], g.qubits[1], n)
            elif nm == "RZZ":
                _apply_rzz_inplace(u, g.qubits[0], g.qubits[1], g.param, n)
            elif nm == "CP":
                _apply_cp_inplace(u, g.qubits[0], g.qubits[1], g.param, n)
            elif nm == "CCX":
                _apply_ccx_inplace(u, g.qubits[0], g.qubits[1], g.qubits[2], n)
            elif nm == "CCZ":
                _apply_ccz_inplace(u, g.qubits[0], g.qubits[1], g.qubits[2], n)
            else:
                raise ValueError(f"Unsupported gate in to_unitary: {nm}")
        return u

    def metrics(self) -> CliffordTMetrics:
        t_cnt = 0
        rz_nc = 0
        cx_cnt = 0
        cz_cnt = 0
        swap_cnt = 0
        ccx_cnt = 0
        ccz_cnt = 0
        h_cnt = 0
        sq_cnt = 0
        wire_t = [0] * self.num_qubits
        wire_2q = [0] * self.num_qubits

        for g in self.gates:
            nm = g.name
            if nm == "I":
                continue
            qs = g.qubits
            if nm in ("T", "TDG"):
                t_cnt += 1
                sq_cnt += 1
                wire_t[qs[0]] += 1
            elif nm == "H":
                h_cnt += 1
                sq_cnt += 1
            elif nm in ("X", "Y", "Z", "S", "SDG"):
                sq_cnt += 1
            elif nm == "RZ":
                sq_cnt += 1
                tag = angle_to_clifford_t_gate(g.param)
                if tag in ("T", "TDG", "ST", "ZT"):
                    t_cnt += 1
                    wire_t[qs[0]] += 1
                elif tag is None:
                    rz_nc += 1
                    wire_t[qs[0]] += 1
            elif nm in ("RX", "RY"):
                sq_cnt += 1
                tag = angle_to_clifford_t_gate(g.param)
                if tag in ("T", "TDG", "ST", "ZT"):
                    t_cnt += 1
                    wire_t[qs[0]] += 1
                elif tag is None:
                    rz_nc += 1
                    wire_t[qs[0]] += 1
            elif nm == "CX":
                cx_cnt += 1
                d = max(wire_2q[qs[0]], wire_2q[qs[1]]) + 1
                wire_2q[qs[0]] = wire_2q[qs[1]] = d
                dt = max(wire_t[qs[0]], wire_t[qs[1]])
                wire_t[qs[0]] = wire_t[qs[1]] = dt
            elif nm == "CZ":
                cz_cnt += 1
                d = max(wire_2q[qs[0]], wire_2q[qs[1]]) + 1
                wire_2q[qs[0]] = wire_2q[qs[1]] = d
                dt = max(wire_t[qs[0]], wire_t[qs[1]])
                wire_t[qs[0]] = wire_t[qs[1]] = dt
            elif nm == "SWAP":
                swap_cnt += 1
                d = max(wire_2q[qs[0]], wire_2q[qs[1]]) + 3
                wire_2q[qs[0]] = wire_2q[qs[1]] = d
                dt = max(wire_t[qs[0]], wire_t[qs[1]])
                wire_t[qs[0]] = wire_t[qs[1]] = dt
            elif nm in ("RZZ", "CP"):
                cx_cnt += 2
                d = max(wire_2q[qs[0]], wire_2q[qs[1]]) + 2
                wire_2q[qs[0]] = wire_2q[qs[1]] = d
                tag = angle_to_clifford_t_gate(g.param if nm == "RZZ" else 0.5 * g.param)
                if tag is None:
                    rz_nc += 1 if nm == "RZZ" else 3
                elif tag in ("T", "TDG", "ST", "ZT"):
                    t_cnt += 1 if nm == "RZZ" else 3
                dt = max(wire_t[qs[0]], wire_t[qs[1]]) + (0 if tag in ("I", "Z", "S", "SDG") else 1)
                wire_t[qs[0]] = wire_t[qs[1]] = dt
            elif nm in ("CCX", "CCZ"):
                if nm == "CCX":
                    ccx_cnt += 1
                else:
                    ccz_cnt += 1
                cx_cnt += 6
                t_cnt += 7
                d = max(wire_2q[q] for q in qs) + 6
                dt = max(wire_t[q] for q in qs) + 3
                for q in qs:
                    wire_2q[q] = d
                    wire_t[q] = dt

        two_q = cx_cnt + cz_cnt + 3 * swap_cnt
        return CliffordTMetrics(
            num_qubits=self.num_qubits,
            total_gates=len([g for g in self.gates if g.name != "I"]),
            t_count=t_cnt,
            t_depth=max(wire_t, default=0),
            rz_non_clifford_count=rz_nc,
            cnot_count=cx_cnt,
            cz_count=cz_cnt,
            swap_count=swap_cnt,
            two_qubit_count=two_q,
            two_qubit_depth=max(wire_2q, default=0),
            ccx_count=ccx_cnt,
            ccz_count=ccz_cnt,
            h_count=h_cnt,
            single_qubit_count=sq_cnt,
            effective_t_count=t_cnt + 7 * (ccx_cnt + ccz_cnt),
        )


def verify_unitary_equivalent(
    c_ref: CliffordTCircuit | np.ndarray,
    c_opt: CliffordTCircuit | np.ndarray,
    tol: float = 1e-10,
) -> Tuple[bool, float, float, float]:
    """Check `||U_ref - e^(i*phi) * U_opt|| < tol` with exact optimal global phase.

    Returns `(passed, frobenius_err, spectral_err, optimal_phase_rad)`.
    """
    u_ref = c_ref.to_unitary() if isinstance(c_ref, CliffordTCircuit) else c_ref
    u_opt = c_opt.to_unitary() if isinstance(c_opt, CliffordTCircuit) else c_opt
    if u_ref.shape != u_opt.shape:
        raise ValueError(f"Shape mismatch: {u_ref.shape} vs {u_opt.shape}")

    overlap = np.vdot(u_opt, u_ref)  # tr(U_opt^dag @ U_ref)
    mag = abs(overlap)
    if mag < 1e-14:
        diff = u_ref - u_opt
        frob = float(np.linalg.norm(diff, "fro"))
        spec = float(np.linalg.norm(diff, 2))
        return False, frob, spec, 0.0

    phase = overlap / mag
    phi = float(np.angle(phase))
    diff = u_ref - phase * u_opt
    frob = float(np.linalg.norm(diff, "fro"))
    spec = float(np.linalg.norm(diff, 2))
    return (frob < tol and spec < tol), frob, spec, phi


def zyz_decompose(mat: np.ndarray, tol: float = 1e-12) -> Tuple[float, float, float, float]:
    """Exact Euler `ZYZ` decomposition: `mat = e^(i*delta) * RZ(alpha) * RY(beta) * RZ(gamma)`."""
    det = np.linalg.det(mat)
    delta = 0.5 * float(np.angle(det))
    u = mat * np.exp(-1j * delta)
    # u = [[e^{-i(a+g)/2} cos(b/2), -e^{-i(a-g)/2} sin(b/2)],
    #      [e^{i(a-g)/2}  sin(b/2),  e^{i(a+g)/2}  cos(b/2)]]
    c = float(np.clip(abs(u[0, 0]), 0.0, 1.0))
    s = float(np.clip(abs(u[1, 0]), 0.0, 1.0))
    beta = 2.0 * math.atan2(s, c)
    if s < tol:
        alpha = float(np.angle(u[1, 1]) - np.angle(u[0, 0]))
        gamma = 0.0
    elif c < tol:
        alpha = float(np.angle(u[1, 0]) - np.angle(-u[0, 1]))
        gamma = 0.0
    else:
        sum_ag = float(np.angle(u[1, 1]) - np.angle(u[0, 0]))
        diff_ag = float(np.angle(u[1, 0]) - np.angle(-u[0, 1]))
        alpha = 0.5 * (sum_ag + diff_ag)
        gamma = 0.5 * (sum_ag - diff_ag)
    return wrap_angle(alpha), wrap_angle(beta), wrap_angle(gamma), wrap_angle(delta)


def append_zyz_as_gates(
    qc: CliffordTCircuit,
    q: int,
    alpha: float,
    beta: float,
    gamma: float,
    tol: float = 1e-11,
) -> None:
    """Emit minimal gates for `RZ(alpha) * RY(beta) * RZ(gamma)` on qubit `q`."""
    # Exact special-case recognition for clean Clifford+T output.
    if abs(beta) < tol:
        tot = wrap_angle(alpha + gamma)
        _emit_rz_canonical(qc, tot, q, tol=tol)
        return
    if abs(abs(beta) - math.pi) < tol:
        # RZ(a) * RY(+-pi) * RZ(g) = -+i * Y * RZ(g - a) (up to global phase)
        _emit_rz_canonical(qc, wrap_angle(gamma - alpha), q, tol=tol)
        qc.y(q)
        return
    # Check H up to global phase: H = i * RZ(pi) * RY(pi/2) = i * RY(pi/2) * Z
    u_target = rz_matrix(alpha) @ ry_matrix(beta) @ rz_matrix(gamma)
    for name in ("H", "X", "Y", "Z", "S", "SDG", "T", "TDG"):
        ok, _, _, _ = verify_unitary_equivalent(u_target, _GATE_1Q[name], tol=1e-10)
        if ok:
            qc.add(name, (q,))
            return
    if abs(gamma) > tol:
        _emit_rz_canonical(qc, gamma, q, tol=tol)
    if abs(beta) > tol:
        qc.ry(beta, q)
    if abs(alpha) > tol:
        _emit_rz_canonical(qc, alpha, q, tol=tol)


def _emit_rz_canonical(qc: CliffordTCircuit, theta: float, q: int, tol: float = 1e-11) -> None:
    tag = angle_to_clifford_t_gate(theta, tol=tol)
    if tag is None:
        w = wrap_angle(theta)
        if abs(w) > tol:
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
