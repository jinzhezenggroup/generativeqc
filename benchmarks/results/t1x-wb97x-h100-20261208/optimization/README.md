# Optimization between the two measurements

This directory records how GenerativeQC went from the first measurement on `589b5c1` to build F, `5f8269e5c630855e07bde02e06caedecb14d4ffb`, and the entry gate that F passed before the re-measurement. Nothing here is a measure-block result; those are in `../l3/`, `../l5/` and `../first-round-589b5c1/`.

## Before the first measurement

`OPTIMIZATION-LOG-stage1.md` is the log of the rounds that led to `589b5c1`: the baseline on `7f27810`, the round-1 diagnostics, and goal round 1 on `589b5c1`, which merged #3509, #3520 and #3522. Its relative links point into the campaign's working directory and are not part of this publication. Goal round 1's tune-block estimates are in `goal-round-1-589b5c1/`.

## After the first measurement

The goal set on 2026-12-05 required a 95% lower bound above 1.2 for all four throughput ratios. It first had to be met on one build through the entry gate, and then on a single re-measurement (README, S13).

**PRs from this campaign**, merged into GenerativeQC (merge commits on `master`):

| PR | Merge commit | Title |
| --- | --- | --- |
| #3574 | `613fb979f` | perf(dft): select compact SCF XC tiles for exact Direct RKS |
| #3575 | `562716ab8` | perf(dft): retain canonical erf values after fitted response refusal |
| #3577 | `131b236d4` | perf(dft): recompute exact Direct erf exchange with geometry-only Rys |
| #3580 | `3b8432d65` | perf(cuda-df): select packed-single storage for compact range-separated DF |
| #3582 | `524e423b6` | perf(dft): pair an 8,192-point fitted XC tile with indexed FP64 Vxc |

**Other merged changes on the measured paths.** Build F is `master` at 2026-12-08T01:15Z. Besides the PRs above, it contains these merged changes on the ωB97X code paths:

| PR | Merge commit | Title |
| --- | --- | --- |
| #3579 | `a0db0526f` | perf(cuda-df): compress rank-deficient LR DF metrics, admit UKS/ECP fast paths, and symmetrize CPU DF Fock |
| #3581 | `2d8e0b596` | perf(cuda-xc): parallelize compensated XC totals and add split-K tiled Vxc |
| #3583 | `670cc909b` | perf(cuda-df): enlarge spectral occupied response panels and batch occupied contractions |
| #3584 | `b53bd946d` | perf(cuda-xc): retain single-tile 4-jet FP64 AO panels and enlarge low-FP64 XC tiles |
| #3585 | `423ef3152` | perf(cuda-df): add compact split-K occupied DF Gram schedule for low-FP64 GPUs |
| #3586 | `60b7dbeab` | perf(cuda-scf): widen staged ordered incremental DIIS Gram to compact KS bases |
| #3587 | `7189b4ac5` | perf(cuda-direct): retain exact combined full/LR canonical exchange on low-FP64 GPUs |
| #3595 | `7ec5f4c87` | perf(cuda-xc): add 2x2 register-blocked compact XC kernels, single-pass FP64 occupied density, and AO probe preservation |
| #3596 | `83b76aa99` | perf(cuda-df): add exact FP64 bra-overlap screening and zero-column whitening compaction |
| #3599 | `a9a55cf95` | fix(cuda-ks): use orthonormal Pulay DIIS and skip iter-0 cold-seed Fock for strict-FP64 RKS |

`../build/qualification-F.md` records the checks on F before the entry gate:
- The 42-call qualification against an independent oracle passed 42 of 42 under the DF caps.
- The two development-set structures that earlier builds had trapped in an SCF saddle reach the GPU4PySCF ground state on F. This came from #3599.

That file's relative links point into the campaign's working directory and are not part of this publication.

## Entry gate on F

`entry-gate-F/GATE-RESULT.md` is the gate result, with the four-grid analysis in `gate-result.json.xz` and the estimates in `{tune,dev}-l{3,5}-estimate.json.xz`. The gate passed on all six grids (throughput, GenerativeQC over GPU4PySCF):

| Grid | Treatment | Ratio [95% interval] | Pairs | Cap exceedances |
| --- | --- | --- | --- | --- |
| tune, level 3 | DF | 2.868 [2.785, 2.957] | 275 | 0 |
| tune, level 3 | Direct | 2.774 [2.597, 2.977] | 275 | 0 |
| tune, level 5 | DF | 2.758 [2.693, 2.827] | 275 | 0 |
| tune, level 5 | Direct | 2.701 [2.549, 2.871] | 275 | 0 |
| development, level 3 | DF | 2.782 [2.730, 2.832] | 3,600 | 0 |
| development, level 5 | DF | 2.725 [2.689, 2.760] | 3,600 | 0 |

The README (S13) compares these with goal round 1 and with both measurements.
