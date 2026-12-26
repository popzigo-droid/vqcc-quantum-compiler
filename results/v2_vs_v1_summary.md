# VQCC v2.0 vs v1.0 Head-to-Head Benchmark Summary

## Track A — Reversible Fault-Tolerant Arithmetic (`worst_case_m1`, 0 phase error)

| Benchmark | Baseline | v1.0 | v2.0 | v2 vs v1 (Cost) | v2 vs Base (Cost) |
|---|---:|---:|---:|---:|---:|
| `invsqrt` Q2.4 NR (48 inputs) | Q=64, 5600 T, cost=89,600 | Q=71, 1408 T, cost=24,992 | Q=64, 744 T, cost=11,904 | **2.0995x** | **7.5269x** |
| `invsqrt` v2-generic (no hoisting) | Q=64, 5600 T, cost=89,600 | Q=71, 1408 T, cost=24,992 | Q=59, 968 T, cost=14,278 | **1.7504x** | **6.2754x** |
| `dqi` GF(2^8) inv (all 256 bytes) | Q=48, 3136 T, cost=1,806,336 | Q=49, 756 T, cost=453,789 | Q=27, 152 T, cost=27,702 | **16.3811x** | **65.206x** |
| `dfthcsos` 64x8 table | Q=19, 8064 T, cost=38,304 | Q=51, 288 T, cost=3,672 (lam=4) | Q=19, 248 T, cost=1,178 | **3.1171x** | **32.5161x** |
| **Geometric Mean (3 tasks)** | — | **5.2999x** | — | **4.7505x** | **25.1768x** |

## Track B — Universal Clifford+T / QAOA / QFT / Toffoli / KAK / Routing

| Circuit | Q | T (ref→opt) | T-depth (ref→opt) | 2Q (ref→opt) | 2Q-depth (ref→opt) | Unitary Err |
|---|---:|---:|---:|---:|---:|---:|
| `toffoli_network_4q` | 4 | 42→8 | 24→7 | 38→20 | 37→19 | `8.98e-16` |
| `toffoli_network_5q` | 5 | 63→7 | 36→6 | 55→31 | 48→28 | `4.45e-16` |
| `barenco_tof_5q` | 5 | 42→24 | 24→20 | 37→27 | 32→25 | `3.10e-15` |
| `qft_4q_exact` | 4 | 9→5 | 10→6 | 18→18 | 13→15 | `1.95e-15` |
| `qft_5q_exact` | 5 | 12→6 | 14→8 | 26→26 | 17→23 | `3.24e-15` |
| `qft_6q_exact` | 6 | 15→7 | 18→10 | 39→39 | 21→33 | `5.46e-15` |
| `qft_5q_clifford_t` | 5 | 12→6 | 14→8 | 20→20 | 17→17 | `4.17e-15` |
| `qaoa_maxcut_4q_p2` | 4 | 0→0 | 20→8 | 38→16 | 38→14 | `2.04e-15` |
| `qaoa_maxcut_5q_p2` | 5 | 0→0 | 28→10 | 54→24 | 54→24 | `5.11e-15` |
| `qaoa_maxcut_6q_p2` | 6 | 0→0 | 32→12 | 62→28 | 62→24 | `6.37e-15` |
| `clifford_t_parity_5q` | 5 | 11→7 | 8→6 | 14→8 | 12→8 | `8.70e-16` |
| `clifford_t_phase_6q` | 6 | 27→15 | 14→7 | 37→27 | 24→21 | `3.24e-15` |
| `kak_2q_stress_4q` | 4 | 0→0 | 5→7 | 17→4 | 9→3 | `9.55e-15` |
| `routing_chain_6q` | 6 | 2→2 | 2→2 | 5→23 | 4→19 | `1.54e-15` |

- **Max Track B unitary Frobenius error:** `9.553e-15` (`< 1e-10`)
- **Geomean T reduction (non-routed):** `2.4846x`
- **Geomean 2Q reduction (non-routed):** `1.6264x`
- **Geomean 2Q-depth reduction (non-routed):** `1.4635x`
