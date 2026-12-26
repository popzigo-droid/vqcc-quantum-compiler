"""Verifiable Quantum Circuit Compilation (VQCC) Toolkit v2.0.

Combines:
- Track A: Kickmix reversible fault-tolerant arithmetic compiler (`invsqrt`,
  `dqi` tower-field GF(((2^2)^2)^2), `dfthcsos` CZ-leaf recursive-MRX QROAM).
- Track B: Universal Clifford+T / rotation compiler (Phase-Polynomial &
  Gray-Synth, Pauli-gadget commutation, template/peephole rewriting, pure-NumPy
  2-qubit KAK / Cartan decomposition, routing-aware SWAP insertion, and exact
  global-phase unitary verification `< 1e-10`).
"""

from .clifford_t_ir import (
    CliffordTCircuit,
    CliffordTMetrics,
    Gate,
    verify_unitary_equivalent,
    zyz_decompose,
)
from .compiler import compile_clifford_t
from .gidney_gadgets_v2 import (
    boolean_anf,
    emit_adder,
    emit_and_xor,
    emit_bool_phase_oracle,
    emit_const_add_inplace,
    emit_const_sub_inplace,
    emit_cswap,
    emit_lt_comparator,
    emit_mct,
    emit_mcz,
    emit_mul_acc,
    emit_mul_acc_clean,
    emit_mul_acc_tight,
    emit_square_acc,
    emit_subtractor,
)
from .kak_synth import (
    kak_decompose,
    make_grid_coupling_map,
    make_linear_coupling_map,
    optimize_2q_kak,
    route_circuit_kak_aware,
    synthesize_su4_kak,
)
from .peephole import decompose_high_level_gates, peephole_optimize
from .phase_poly import optimize_pauli_gadgets, optimize_phase_polynomials
from .qrom_windowed_v2 import (
    QroamV2CostEstimate,
    emit_cz_leaf_phase_oracle,
    emit_naive_qrom,
    emit_qroam_select_swap_v2,
    emit_unary_phase_oracle,
    emit_unary_qrom,
    estimate_qroam_v2_cost,
    optimize_qroam_v2,
)
from .reversible_sim import (
    Circuit,
    ResourceMetrics,
    SimulationResult,
    dfthcsos_lambda_eff,
    dqi_penalty_r,
    optimize_reversible_ir,
)
from .tower_gf import (
    build_tower_isomorphism_matrices,
    emit_gf_inv_v2,
    emit_gf_mul_acc_v2,
    emit_linear_gf2_inplace_opt,
    gf_inv_int,
    gf_mul_int,
)

__version__ = "2.0.0"

__all__ = [
    "Circuit",
    "CliffordTCircuit",
    "CliffordTMetrics",
    "Gate",
    "QroamV2CostEstimate",
    "ResourceMetrics",
    "SimulationResult",
    "boolean_anf",
    "build_tower_isomorphism_matrices",
    "compile_clifford_t",
    "decompose_high_level_gates",
    "dfthcsos_lambda_eff",
    "dqi_penalty_r",
    "emit_adder",
    "emit_and_xor",
    "emit_bool_phase_oracle",
    "emit_const_add_inplace",
    "emit_const_sub_inplace",
    "emit_cswap",
    "emit_cz_leaf_phase_oracle",
    "emit_gf_inv_v2",
    "emit_gf_mul_acc_v2",
    "emit_linear_gf2_inplace_opt",
    "emit_lt_comparator",
    "emit_mct",
    "emit_mcz",
    "emit_mul_acc",
    "emit_mul_acc_clean",
    "emit_mul_acc_tight",
    "emit_naive_qrom",
    "emit_qroam_select_swap_v2",
    "emit_square_acc",
    "emit_subtractor",
    "emit_unary_phase_oracle",
    "emit_unary_qrom",
    "estimate_qroam_v2_cost",
    "gf_inv_int",
    "gf_mul_int",
    "kak_decompose",
    "make_grid_coupling_map",
    "make_linear_coupling_map",
    "optimize_2q_kak",
    "optimize_pauli_gadgets",
    "optimize_phase_polynomials",
    "optimize_qroam_v2",
    "optimize_reversible_ir",
    "peephole_optimize",
    "route_circuit_kak_aware",
    "synthesize_su4_kak",
    "verify_unitary_equivalent",
    "zyz_decompose",
    "__version__",
]
