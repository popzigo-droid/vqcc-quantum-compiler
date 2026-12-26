# vqcc-kit v2.0: Verifiable Quantum Circuit Compilation Toolkit (Track A + Track B)

`vqcc-kit v2.0` is a deterministic, pure-Python + NumPy toolkit (zero paid
cloud APIs, zero Qiskit/Cirq runtime dependency) for constructing, optimizing,
resource-counting, and rigorously verifying both:

- **Track A — Kickmix-Style Reversible Fault-Tolerant Arithmetic** (aligned
  with **Google Quantum AI — Verifiable Quantum Circuit Compilation** Kaggle
  tasks: `invsqrt`, `dqi`, `dfthcsos`), verified bit-for-bit under
  `unand_m_mode="worst_case_m1"` with `0` phase error and `100%` clean `|0>`
  ancillas.
- **Track B — Universal Clifford+T / Rotation Circuit Compiler** (Phase-Polynomial
  & Gray-Synth T-count synthesis, Pauli-gadget commutation across Clifford
  layers, template/peephole rewriting, pure-NumPy 2-qubit KAK/Cartan
  decomposition, and routing-aware SWAP insertion), verified with exact
  global-phase unitary equivalence **`||U_orig - e^(i*phi) * U_opt|| < 1e-10`**.

> **Scope & Honesty Disclaimer:** This repository is a standalone MIT toolkit
> comparing verified `v2.0` circuits against unoptimized standard references
> (`7T` CCX, Cuccaro ripple-carry, schoolbook `GF(2^m)`, naive MCT lookup) and
> against `vqcc-kit v1.0`. It does **not** claim an official Kaggle leaderboard
> score against Google's private `.kmb` / `.npz` reference files.

## What's New in v2.0 (Key Algorithmic Upgrades)

### Track A — Reversible Fault-Tolerant Arithmetic
1. **`vqcc_kit_v2/tower_gf.py` — Composite Tower Field `GF(((2^2)^2)^2)`**:
   - `0T` CNOT-only basis isomorphism `GF(2^8)[0x11d] <-> GF(((2^2)^2)^2)` with
     Patel-Markov-Hayes (PMH) style CNOT synthesis.
   - **38-AND / 152-T / Q=27 `GF(2^8)` inverter** (vs `v1.0`: `189 AND / 756 T / Q=49`)
     via quadratic `MRX` uncomputation of `norm` and `n2` (**0 ANDs**, pure
     `Z`/`CZ` Clifford fixup!) and an exact 4-bit ANF cubic phase oracle for
     `inv4(norm)` factored into `(x0&x1)` and `(x2&x3)` (**<= 2 ANDs** worst-case,
     zero degree-4 terms!). Verified over all `256` bytes and all `16/16` masks.
   - **9-AND / 36-T / Q=11 `GF(2^4)` inverter** (vs `v1.0`: `27 ANDs`).
2. **`vqcc_kit_v2/qrom_windowed_v2.py` — CZ-Leaf Recursive-MRX QROAM**:
   - Replaces the `2*(lam_u - 1)` CSWAP SelectSwap phase oracle with a unary
     `CZ`-leaf scan (`lam_u - 2` ANDs) plus recursive `MRX` uncomputation down
     to exact ANF base cases (`<= 4` bits: `0/0/1/2` ANDs worst-case).
   - Optional `skip_unswap=True` omits the entire reverse `(lam - 1) * b` CSWAP
     tree when cheaper, reducing `256x8` QROAM from `136 -> 116` ANDs and
     analytical `4096x12` from `672 -> 571` ANDs (`7.17x` vs unary!).
   - Joint `(lam, lam_u, skip_unswap)` analytical optimizer.
3. **`vqcc_kit_v2/gidney_gadgets_v2.py` — Generic Arithmetic Compiler Passes**:
   - `emit_const_add_inplace` / `emit_const_sub_inplace` (half-adder only, `0`
     constant-holding qubits, trailing-zero skipping).
   - `emit_mul_acc_clean` (shorter outer operand swap, `i=0` direct write with
     `0` adder ANDs, tight MSB carry bounds).
   - `invsqrt` Q2.4 NR reported in **both** modes:
     - `v2_generic` (no algebraic hoisting): `Q=59, 968 T, cost=14,278` (`1.7504x` vs `v1.0`).
     - `v2_full` (adds piecewise-linear seed hoisting `8*x_hi*y0_sq` into the
       3-bit bucket LUT + `MRX` uncompute): `Q=64, 744 T, cost=11,904` (`2.0995x` vs `v1.0`).
4. **`vqcc_kit_v2/reversible_sim.py`**: Exact `optimize_reversible_ir` peephole
   cancellation (`X-X`, `CX-CX`, `CZ-CZ`, mod-8 phase merge, safe commutation)
   and dependency-tracked `two_qubit_depth` & `t_depth` metrics.

### Track B — Universal Clifford+T / Rotation Compiler
1. **`vqcc_kit_v2/phase_poly.py`**:
   - Phase-polynomial extraction over `{X, Z, S, SDG, T, TDG, RZ, CX, CZ, RZZ}`
     with exact `CZ` decomposition, parity merging (`T+T->S`, `T+TDG->I`,
     `RZ(a)+RZ(b)->RZ(a+b)`), sharing-aware CNOT parity synthesis, and PMH
     final linear map restoration.
   - Pauli-gadget conjugation & commutation across Clifford (`H/S/SDG/X/Y/Z/CX/CZ/SWAP`)
     layers (exact symplectic sign rules verified `208/208` against dense NumPy).
2. **`vqcc_kit_v2/peephole.py`**: Fixed-point `H-CZ-H <-> CX`, direction
   reversal `(H⊗H) CX(a,b) (H⊗H) -> CX(b,a)`, `3->2 / 4->1 CX`, `X-RZ`
   commutation, exact `ZYZ` Euler 1Q fusion, and `0-H / 6-CNOT / 7T` `CCZ`
   decomposition.
3. **`vqcc_kit_v2/kak_synth.py`**: Pure-NumPy `SU(4)` KAK / Cartan decomposition
   with degenerate-eigenspace `SO(4)` handling and exact core-alignment wrapper
   synthesis (`0/1/2/3` CNOTs optimal for `I`, `X⊗H`, `CNOT`, `CZ`, `SWAP`,
   `iSWAP`, `CRZ`, and random `SU(4)`), sliding 2Q window optimizer, and greedy
   lookahead linear/grid SWAP router with post-routing KAK fusion.
4. **`vqcc_kit_v2/clifford_t_ir.py` & `compiler.py`**: Unified `compile_clifford_t()`
   pipeline with mandatory global-phase exact unitary safety gate (`< 1e-10`).

## Head-to-Head Results (`results/v2_vs_v1_benchmark.json`)

### Track A — Reversible Arithmetic (`worst_case_m1`, `0` phase error, clean ancillas)

| Task / Verified Circuit | Standard Baseline | `v1.0` | `v2.0` | `v2.0` vs `v1.0` (Cost) | `v2.0` vs Baseline (Cost) |
|---|---:|---:|---:|---:|---:|
| `invsqrt` Q2.4 NR (48 inputs, `v2_full`) | `Q=64, 5,600 T, cost=89,600` | `Q=71, 1,408 T, cost=24,992` | `Q=64, 744 T, 484 CX, cost=11,904` | **`2.0995x`** | **`7.5269x`** |
| `invsqrt` Q2.4 NR (`v2_generic`, no hoisting) | `Q=64, 5,600 T, cost=89,600` | `Q=71, 1,408 T, cost=24,992` | `Q=59, 968 T, 625 CX, cost=14,278` | **`1.7504x`** | **`6.2754x`** |
| `dqi` `GF(2^8)` inv (all 256 bytes) | `Q=48, 3,136 T, 1,654 CX, cost=1,806,336` | `Q=49, 756 T, 2,291 CX, cost=453,789` | `Q=27, 152 T, 265 CX, cost=27,702` | **`16.3811x`** | **`65.2060x`** |
| `dfthcsos` `64x8` lookup | `Q=19, 8,064 T, cost=38,304` | `Q=51, 288 T, cost=3,672 (lam=4)` | `Q=19, 248 T, cost=1,178 (opt lam=1)` | **`3.1171x`** | **`32.5161x`** |
| **Geometric Mean (3 tasks, `T/4`)** | — | `5.2999x` | — | **`4.7505x`** | **`25.1768x`** |
| **Geometric Mean (Raw Toffoli)** | — | `3.0285x` | — | — | **`14.3867x`** |
| **Conservative Projection (`4096x12` + `v2_generic`)** | — | `2.7502x` | — | — | **`8.5848x`** |

Sub-benchmark highlights:
- `dqi` `GF(2^8)` inverter: **`4.9737x`** T-count reduction (`756 -> 152 T`) and
  **`8.6453x`** CNOT reduction (`2,291 -> 265 CX`) vs `v1.0`.
- `dqi` `GF(2^4)` inverter: `Q=11, 9 ANDs (36 T), 46 CX` (vs `v1.0`: `27 ANDs`).
- `dfthcsos` `256x8` QROAM (verified exhaustively): `116 ANDs, 1,274 CX`
  (`lam=4, skip_unswap=True`) vs `v1.0` `136 ANDs, 1,332 CX` (**`1.1724x`** fewer ANDs).
- Analytical `FeMoCo` `4096x12`: `571 ANDs` (`7.1699x` vs unary, vs `v1.0`: `672 ANDs`),
  `Q*T` reduction `1.5462x` vs unary (`v1.0`: `1.4576x`).
- Analytical `4096x24`: `751 ANDs` (`5.4514x` vs unary, `lam=16, skip_unswap=True`).

### Track B — Universal Clifford+T / QAOA / QFT / Toffoli / KAK / Routing

See [results/v2_vs_v1_summary.md](results/v2_vs_v1_summary.md) for the full
14-circuit table:
- **Max global-phase Frobenius unitary error:** **`9.553e-15`** (`< 1e-10`)
- **Geomean T-count reduction (non-routed):** **`2.4846x`**
- **Geomean 2Q CNOT-equivalent reduction (non-routed):** **`1.6264x`**
- **Geomean 2Q-depth reduction (non-routed):** **`1.4635x`**
- Highlights: `toffoli_network_5q` (`T: 63->7, 9.0x`), `toffoli_network_4q`
  (`T: 42->8, 5.25x`), `qaoa_maxcut_4q/5q/6q_p2` (`2Q: 38->16, 54->24, 62->28`),
  `kak_2q_stress_4q` (`2Q: 17->4, 4.25x`), `clifford_t_phase_6q` (`T: 27->15, T-depth: 14->7`),
  `qft_4q/5q/6q_exact` (`T: 9->5, 12->6, 15->7`; note `2Q-depth` trades upward on
  `qft_6q_exact` `21->33` in favor of T-count reduction).
- `routing_chain_6q`: routes long-range `(0,5), (1,4), (2,5)` gates onto a 1D
  chain with `1.54e-15` permutation-exact unitary error.

## Usage & Verification

```bash
python -m pytest -v
python -m vqcc_kit_v2.universal_benchmarks
```

Requires only Python 3.10+, `numpy`, and `pytest` for tests.

## License

MIT — see [LICENSE](LICENSE).
