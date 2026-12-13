# Issue #246: GPU COSX-v1 vs RI-K Complete-Endpoint Crossover on RTX 5090

## Disposition

**Negative (`rejected` for `AUTO` promotion; explicit `cosx_v1` retained unchanged).**

Across all measured public `cosx-v1` admitted workloads (`pbe0-rks`, `b3lyp-rks`, `pbe0-uks`,
3–14 atoms, 7–61 AOs, `s/p` basis, 4 ABBA cold-process repeats per case on NVIDIA GeForce RTX 5090
`sm_120` with `RelWithDebInfo` `GENERATIVEQC_CUDA_FAST_COMPILE=OFF` at commit `e42ae68dc1`),
public `cosx-v1` exhibits **no practical speedup crossover** over CUDA RI-K:

- As system size increases within the admitted domain (`26 -> 61` AOs), `cosx-v1` slows down monotonically
  relative to RI-K: **1.91x to 9.15x slower** on `pbe0-rks`, **2.83x to 6.18x slower** on `b3lyp-rks`
  (with SCF non-convergence on `thf-631g`), and **1.46x to 14.5x slower** on `pbe0-uks`
  (with SCF non-convergence on `water2-631g` and `thf-631g`).
- On `water1-sto3g` (7 AOs), `pbe0-rks` is startup-dominated (`1.127 s` RI-K vs `1.049 s` COSX-v1,
  `1.074x`), while `b3lyp-rks` is inconclusive (`0.925x`) and `pbe0-uks` is already `0.686x` (RI-K faster).
- Same-model analytic forces pass central-FD parity (`4.15e-9` to `8.20e-8 Ha/Bohr` for RI-K;
  `1.37e-8` to `6.73e-8 Ha/Bohr` for `cosx-v1`), but `cosx-v1`'s fixed unscreened `6x4x8` grid differs
  from same-auxiliary-basis RI-K by `0.15–0.82 Ha` in energy and `0.017–0.035 Ha/Bohr` in max force,
  confirming it is a distinct approximation and not an interchangeable `AUTO` substitute.
- Beyond the public `cosx-v1` cap (`>16` atoms, `>64` AOs, or `l >= 2`), all 7 extended-tier workloads
  (`96–768` AOs) are explicitly refused by the public `cosx-v1` gate while CUDA RI-K runs cleanly.

## Provenance

- Measured revision: `e42ae68dc16e4de5791bd3342f00c7b8f1d6cb9f` (clean checkout; `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`, `RelWithDebInfo`, `sm_120`)
- Loaded library SHA-256: `e77aa602677a2498953613611dd318230da0374fc5dd943f8af5dab492688d4b`
- Harness `benchmarks/cosx_rik_crossover.py` SHA-256: `5dc1400bc3a960763bc62af57751fd7172682eae298d112f885fa28bce369a20`
- Hardware: `NVIDIA GeForce RTX 5090` (`32607 MiB`, driver `580.95.05`, CUDA `12.9.86`), Slurm jobs `26784` and `26801` on `node1`
- Pytest GPU gate: `GENERATIVEQC_RESOURCE_CUDA_TEST=1 pytest -v tests/python/test_cosx_rik_crossover.py` — 10 passed in 141.04 s

## pbe0-rks — all (admitted + extended, 256 MiB default budget, 4 ABBA repeats + FD + Direct ref)

| Case | Verdict | RI-K median (s) | COSX-v1 median (s) | RI-K / COSX-v1 (CI95) | |dE(COSX-RI-K)| (Ha) | FD err RI-K / COSX-v1 (Ha/Bohr) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `water1-sto3g` | `cosx-v1_faster` | 1.127 | 1.049 | 1.074x [1.037, 1.169] | 0.1912 | 5.08e-09 / 4.60e-08 |
| `water2-631g` | `rik_faster` | 1.104 | 2.107 | 0.524x [0.512, 0.554] | 0.2684 | 5.68e-09 / 1.53e-08 |
| `water4-631g` | `rik_faster` | 1.139 | 5.590 | 0.204x [0.201, 0.206] | 0.5403 | 5.55e-09 / n/a |
| `butane-631g` | `rik_faster` | 1.183 | 7.973 | 0.148x [0.146, 0.153] | 0.6111 | 8.01e-08 / 6.73e-08 |
| `thf-631g` | `rik_faster` | 1.342 | 12.277 | 0.109x [0.100, 0.120] | 0.8163 | 5.22e-08 / 3.11e-08 |
| `water4-def2svp` | `cosx_refused_by_public_gate` | 1.377 | refused | n/a | n/a | 4.15e-09 / n/a |
| `octane-631g` | `cosx_refused_by_public_gate` | 1.431 | refused | n/a | n/a | 7.98e-08 / n/a |
| `water8-def2svp` | `cosx_refused_by_public_gate` | 59.628 | refused | n/a | n/a | 6.34e-09 / n/a |
| `aspirin-def2svp` | `cosx_refused_by_public_gate` | n/a | refused | n/a | n/a | n/a / n/a |
| `water16-def2svp` | `cosx_refused_by_public_gate` | n/a | refused | n/a | n/a | n/a / n/a |
| `water27-def2svp` | `cosx_refused_by_public_gate` | n/a | refused | n/a | n/a | n/a / n/a |
| `water32-def2svp` | `cosx_refused_by_public_gate` | n/a | refused | n/a | n/a | n/a / n/a |

## b3lyp-rks — admitted ladder (4 ABBA repeats + FD + Direct ref)

| Case | Verdict | RI-K median (s) | COSX-v1 median (s) | RI-K / COSX-v1 (CI95) | |dE(COSX-RI-K)| (Ha) | FD err RI-K / COSX-v1 (Ha/Bohr) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `water1-sto3g` | `inconclusive` | 1.170 | 1.264 | 0.925x [0.827, 1.046] | 0.1530 | 5.76e-09 / 3.85e-08 |
| `water2-631g` | `rik_faster` | 1.187 | 3.361 | 0.353x [0.334, 0.367] | 0.2141 | 5.52e-09 / 1.37e-08 |
| `water4-631g` | `rik_faster` | 1.225 | 6.151 | 0.199x [0.186, 0.200] | 0.4306 | 6.12e-09 / n/a |
| `butane-631g` | `rik_faster` | 1.204 | 7.448 | 0.162x [0.148, 0.189] | 0.4844 | 8.20e-08 / n/a |
| `thf-631g` | `incomplete` | 1.290 | failed | n/a | n/a | 5.18e-08 / n/a |

## pbe0-uks — admitted ladder (4 ABBA repeats + FD + Direct ref)

| Case | Verdict | RI-K median (s) | COSX-v1 median (s) | RI-K / COSX-v1 (CI95) | |dE(COSX-RI-K)| (Ha) | FD err RI-K / COSX-v1 (Ha/Bohr) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `water1-sto3g` | `rik_faster` | 1.194 | 1.740 | 0.686x [0.605, 0.837] | 0.1912 | 5.75e-09 / 4.59e-08 |
| `water2-631g` | `incomplete` | 1.215 | failed | n/a | n/a | 5.04e-09 / n/a |
| `water4-631g` | `rik_faster` | 1.232 | 15.427 | 0.080x [0.076, 0.086] | 0.5403 | 5.78e-09 / n/a |
| `butane-631g` | `rik_faster` | 1.351 | 19.594 | 0.069x [0.062, 0.077] | 0.6111 | 7.98e-08 / n/a |
| `thf-631g` | `incomplete` | 1.319 | failed | n/a | n/a | 5.17e-08 / n/a |

## pbe0-rks — extended ladder (24 GiB budget, 2 repeats)

| Case | Verdict | RI-K median (s) | COSX-v1 median (s) | RI-K / COSX-v1 (CI95) | |dE(COSX-RI-K)| (Ha) | FD err RI-K / COSX-v1 (Ha/Bohr) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `water4-def2svp` | `cosx_refused_by_public_gate` | 1.270 | refused | n/a | n/a | n/a / n/a |
| `octane-631g` | `cosx_refused_by_public_gate` | 1.298 | refused | n/a | n/a | n/a / n/a |
| `water8-def2svp` | `cosx_refused_by_public_gate` | 1.960 | refused | n/a | n/a | n/a / n/a |
| `aspirin-def2svp` | `cosx_refused_by_public_gate` | 2.918 | refused | n/a | n/a | n/a / n/a |
| `water16-def2svp` | `cosx_refused_by_public_gate` | 3.670 | refused | n/a | n/a | n/a / n/a |
| `water27-def2svp` | `cosx_refused_by_public_gate` | 12.690 | refused | n/a | n/a | n/a / n/a |
| `water32-def2svp` | `cosx_refused_by_public_gate` | 19.849 | refused | n/a | n/a | n/a / n/a |
