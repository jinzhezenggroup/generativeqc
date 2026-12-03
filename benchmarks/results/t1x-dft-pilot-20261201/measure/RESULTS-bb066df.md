# Transition1x ωB97M-V/6-31G(d) re-measurement

GenerativeQC build `bb066dfaff93a3b644ece1c64928ef153f2b5048` and GPU4PySCF 1.9.3 follow the [frozen re-measurement protocol](../PROTOCOL-remeasure-draft.md). The [first formal measurement](RESULTS.md) used build `9d0b83c23`. XC L3 is the primary condition, L5 is the pre-specified second condition, and both use the VV10 L3 grid.

Source drift through `9ef9807aa3051fc3591d791c088aa2eb1c530f03` was **read from source, not measured**. The pinned effects and shared source paths are documented in [the drift record](../PROTOCOL-remeasure-draft.md).

## Runs

| Level | Job | Start UTC | Finish UTC | Step exits |
| --- | --- | --- | --- | --- |
| 3 | `t1x-wb97mv-remeasure-l3-bb066df` | 2026-12-03T04:45:26Z | 2026-12-03T13:25:42Z | build-identity=0, measure=0, startup-empty=0, startup-warm=0, threads-1=0, threads-8=0 |
| 5 | `t1x-wb97mv-remeasure-l5-bb066df` | 2026-12-03T04:44:24Z | 2026-12-03T14:08:00Z | build-identity=0, measure=0, startup-empty=0, startup-warm=0 |

Source files [window-check-bb066df/windows-parsed.json](./window-check-bb066df/windows-parsed.json).

The frozen analysis ran on the qz CPU notebook using `work-v8` and the schema-3 manifest. The packed measurement records are indexed under [L3](./records-l3-bb066df/streams.json) and [L5](./records-l5-bb066df/streams.json).

## Full-cohort timing

Attempted-label seconds and steady labels per H100 hour are weighted by the dataset's configuration counts. Intervals use the frozen paired stream bootstrap within bins. Steady P50 and P90 are computed over returned steady calls.

### L3

| Arm | Sampled → returned → converged → QC passed | s per attempted label [CI95] | Labels per GPU-h [CI95] | Steady mean s | Steady P50 s | Steady P90 s | SCF iter P50 | Max net force Eh/Bohr | Max net torque Eh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GenerativeQC DF | 1200 → 1200 → 1200 → 1200 | 1.514 [1.475, 1.553] | 2,377.6 [2,318.6, 2,440.1] | 1.508 | 1.462 | 2.010 | 20.0 | 1.48e-12 | 0.000452 |
| GPU4PySCF DF | 1200 → 1200 → 1200 → 1200 | 2.547 [2.509, 2.584] | 1,413.7 [1,393.1, 1,434.9] | 2.529 | 2.536 | 3.094 | 11.0 | 4.7e-13 | 0.000451 |
| GenerativeQC Direct | 1200 → 1200 → 1200 → 1200 | 2.734 [2.633, 2.833] | 1,316.6 [1,270.9, 1,367.1] | 2.712 | 2.663 | 3.702 | 17.0 | 5.3e-12 | 0.000449 |
| GPU4PySCF Direct | 1200 → 1200 → 1200 → 1200 | 9.112 [8.936, 9.291] | 395.1 [387.5, 402.9] | 9.070 | 8.943 | 10.539 | 11.0 | 2.6e-12 | 0.000451 |

Source files [measure-wb97mv-l3-bb066df/stream_analyze.json](./measure-wb97mv-l3-bb066df/stream_analyze.json).

### L5

| Arm | Sampled → returned → converged → QC passed | s per attempted label [CI95] | Labels per GPU-h [CI95] | Steady mean s | Steady P50 s | Steady P90 s | SCF iter P50 | Max net force Eh/Bohr | Max net torque Eh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GenerativeQC DF | 1200 → 1200 → 1200 → 1200 | 2.725 [2.659, 2.790] | 1,320.9 [1,290.5, 1,353.7] | 2.716 | 2.649 | 3.506 | 21.0 | 1.57e-12 | 5.76e-05 |
| GPU4PySCF DF | 1200 → 1200 → 1200 → 1200 | 3.590 [3.532, 3.649] | 1,002.7 [986.6, 1,019.2] | 3.563 | 3.557 | 4.341 | 11.0 | 4.61e-13 | 5.79e-05 |
| GenerativeQC Direct | 1200 → 1200 → 1200 → 1200 | 3.939 [3.810, 4.065] | 913.9 [885.6, 945.0] | 3.918 | 3.824 | 5.154 | 21.0 | 6.51e-12 | 5.76e-05 |
| GPU4PySCF Direct | 1200 → 1200 → 1200 → 1200 | 9.788 [9.613, 9.962] | 367.8 [361.4, 374.5] | 9.733 | 9.662 | 11.093 | 11.0 | 2.53e-12 | 5.79e-05 |

Source files [measure-wb97mv-l5-bb066df/stream_analyze.json](./measure-wb97mv-l5-bb066df/stream_analyze.json).

### Dataset estimate ratios

Throughput is GenerativeQC divided by GPU4PySCF. Dataset hours use GPU4PySCF divided by GenerativeQC and include the empty-cache overhead estimated from the measure streams.

| Level | Treatment | Metric | Ratio [CI95] | CI95 relative width |
| --- | --- | --- | --- | --- |
| 3 | DF | Steady throughput | 1.682 [1.655, 1.709] | 3.207% |
| 3 | DF | Dataset hours with empty-cache start-up | 1.693 [1.666, 1.721] | 3.198% |
| 3 | Direct | Steady throughput | 3.333 [3.239, 3.432] | 5.801% |
| 3 | Direct | Dataset hours with empty-cache start-up | 3.335 [3.241, 3.434] | 5.787% |
| 5 | DF | Steady throughput | 1.317 [1.298, 1.337] | 2.924% |
| 5 | DF | Dataset hours with empty-cache start-up | 1.325 [1.306, 1.344] | 2.922% |
| 5 | Direct | Steady throughput | 2.485 [2.422, 2.549] | 5.123% |
| 5 | Direct | Dataset hours with empty-cache start-up | 2.487 [2.425, 2.552] | 5.115% |

Source files [measure-wb97mv-l3-bb066df/stream_analyze.json](./measure-wb97mv-l3-bb066df/stream_analyze.json), [measure-wb97mv-l5-bb066df/stream_analyze.json](./measure-wb97mv-l5-bb066df/stream_analyze.json).

The paired throughput intervals passed the 25% extension threshold at both levels. The full-cohort timing is the main result.

## Dataset hours, start-up and device memory

All three tables describe the measured build. The dataset projection adds steady hours, warm-cache start-up hours and the one-time compilation term. The separate empty-cache projection is included for comparison. The start-up table gives mean process overheads in seconds, with warm-cache processes after the initial process.

| Level | Arm | Total GPU-h | Steady GPU-h | Warm start-up GPU-h | One-time compile GPU-h | Empty-cache projection GPU-h |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | GPU4PySCF DF | 6,822.87 | 6,808.12 | 14.743 | 0.005763 | 6,891.31 |
| 3 | GPU4PySCF Direct | 24,396.16 | 24,362.19 | 33.961 | 0.00537 | 24,459.77 |
| 3 | GenerativeQC DF | 4,060.62 | 4,047.99 | 12.625 | 2.222e-05 | 4,069.75 |
| 3 | GenerativeQC Direct | 7,326.53 | 7,309.98 | 16.551 | 1.393e-05 | 7,334.96 |
| 5 | GPU4PySCF DF | 9,616.17 | 9,598.96 | 17.208 | 0.005815 | 9,685.57 |
| 5 | GPU4PySCF Direct | 26,200.34 | 26,167.26 | 33.069 | 0.005563 | 26,266.66 |
| 5 | GenerativeQC DF | 7,302.46 | 7,286.43 | 16.028 | 2.726e-05 | 7,311.01 |
| 5 | GenerativeQC Direct | 10,551.75 | 10,531.89 | 19.854 | 2.019e-05 | 10,559.72 |

Source files [measure-wb97mv-l3-bb066df/dataset_hours.json](./measure-wb97mv-l3-bb066df/dataset_hours.json), [measure-wb97mv-l5-bb066df/dataset_hours.json](./measure-wb97mv-l5-bb066df/dataset_hours.json).

| Level | Arm | Empty s (n) | Warm s (n) | One-time compilation estimate s |
| --- | --- | --- | --- | --- |
| 3 | GPU4PySCF DF | 25.979 (12) | 5.342 (11) | 20.748 |
| 3 | GPU4PySCF Direct | 31.396 (12) | 12.171 (11) | 19.332 |
| 3 | GenerativeQC DF | 4.603 (12) | 4.580 (11) | 0.080 |
| 3 | GenerativeQC Direct | 5.979 (12) | 6.043 (11) | 0.050 |
| 5 | GPU4PySCF DF | 27.057 (12) | 6.243 (11) | 20.934 |
| 5 | GPU4PySCF Direct | 31.877 (12) | 11.956 (11) | 20.027 |
| 5 | GenerativeQC DF | 5.845 (12) | 5.820 (11) | 0.098 |
| 5 | GenerativeQC Direct | 7.209 (12) | 7.283 (11) | 0.073 |

Source files [measure-wb97mv-l3-bb066df/startup_analyze.json](./measure-wb97mv-l3-bb066df/startup_analyze.json), [measure-wb97mv-l5-bb066df/startup_analyze.json](./measure-wb97mv-l5-bb066df/startup_analyze.json).

| Level | Arm | Peak process after label (MiB) | Peak sampled device (MiB) |
| --- | --- | --- | --- |
| 3 | GPU4PySCF DF | 1490 | 2493 |
| 3 | GPU4PySCF Direct | 3320 | 3999 |
| 3 | GenerativeQC DF | 11646 | 13635 |
| 3 | GenerativeQC Direct | 19616 | 20589 |
| 5 | GPU4PySCF DF | 1860 | 2525 |
| 5 | GPU4PySCF Direct | 3328 | 4101 |
| 5 | GenerativeQC DF | 11646 | 13521 |
| 5 | GenerativeQC Direct | 19616 | 20581 |

Source files [measure-wb97mv-l3-bb066df/memory_peaks.json](./measure-wb97mv-l3-bb066df/memory_peaks.json), [measure-wb97mv-l5-bb066df/memory_peaks.json](./measure-wb97mv-l5-bb066df/memory_peaks.json).

## Engine agreement

Energy differences are in Eh and force-component differences are in Eh/Bohr. Cap exceedances are recorded separately from QC.

| Level | Treatment | Pairs | Max \|ΔE\| | Median \|ΔE\| | Max \|ΔF\| | RMS ΔF | E cap | F cap | E exceedance IDs | F exceedance IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | DF | 1200 | 2.31e-08 | 1.505e-09 | 4.755e-05 | 1.322e-06 | 4e-08 | 5e-05 | None | None |
| 3 | Direct | 1200 | 1.496e-09 | 8.473e-11 | 2.752e-05 | 1.577e-06 | 2e-09 | 4e-05 | None | None |
| 5 | DF | 1200 | 2.299e-08 | 1.431e-09 | 2.622e-05 | 1.828e-06 | 4e-08 | 5e-05 | None | None |
| 5 | Direct | 1200 | 1.779e-09 | 6.634e-11 | 2.624e-05 | 1.828e-06 | 3e-09 | 5e-05 | None | None |

Source files [measure-wb97mv-l3-bb066df/engine_agreement.json](./measure-wb97mv-l3-bb066df/engine_agreement.json), [measure-wb97mv-l5-bb066df/engine_agreement.json](./measure-wb97mv-l5-bb066df/engine_agreement.json).

All four arms at both levels passed QC on every sampled configuration. The archived first measurement recorded an L3 Direct force-cap exceedance at `t1x:C5H10O/rxn9468:627`, classified independently of QC. Both re-measurement levels were within their frozen engine-agreement caps.

Source files [measure-wb97mv-l3-9d0b83c/engine_agreement.json](./measure-wb97mv-l3-9d0b83c/engine_agreement.json).

## L3 thread comparison

The tune-block comparison pairs the same returned steady structures at one and eight threads.

| Arm | Pairs | QC pass 1 / 8 | Mean s at 1 / 8 | Time 8 / 1 | Mean SCF iter 1 / 8 | Max \|ΔE\| Eh | Max \|ΔF\| Eh/Bohr | Max net torque 1 / 8 (Eh) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPU4PySCF DF | 36 | 36 / 36 | 2.483 / 2.497 | 1.005629 | 11.667 / 11.667 | 2.046e-12 | 5.745e-10 | 0.0003227 / 0.0003227 |
| GPU4PySCF Direct | 36 | 36 / 36 | 9.254 / 9.511 | 1.027778 | 11.639 / 11.639 | 1.592e-12 | 2.771e-13 | 0.0003227 / 0.0003227 |
| GenerativeQC DF | 36 | 36 / 36 | 1.437 / 1.436 | 0.999140 | 19.972 / 19.972 | 3.411e-13 | 5.113e-10 | 0.0003227 / 0.0003227 |
| GenerativeQC Direct | 36 | 36 / 36 | 2.717 / 2.726 | 1.003328 | 18.361 / 18.417 | 4.371e-11 | 1.19e-05 | 0.0003245 / 0.0003245 |

| Treatment | Common structures | GPU4PySCF / GQC at 1 thread | GPU4PySCF / GQC at 8 threads |
| --- | --- | --- | --- |
| DF | 36 | 1.728 | 1.739 |
| Direct | 36 | 3.406 | 3.489 |

Source files [measure-wb97mv-l3-bb066df/compare_runs.json](./measure-wb97mv-l3-bb066df/compare_runs.json).

## Known other activity and window checks

测速期间在另一张 H100 上做过显存诊断。Fix validation and the ωB97X acceptance, smoke, stack check and tune also ran on other H100s. The paper session ran nothing on qz on 2026-12-03. Activity by the user's own Codex sessions and by njzjz-bot on qz is unknown to us. The intervals below are UTC on 2026-12-03.

**GPU activity**

| Activity | Source session | Start UTC | End UTC | Interval notes |
| --- | --- | --- | --- | --- |
| #3503 diagnostic 1 | dft-t1x | 05:08:41 | 05:09:25 | — |
| #3503 diagnostic 2 | dft-t1x | 05:11:29 | 05:11:41 | — |
| #3503 diagnostic 3 | dft-t1x | 05:15:46 | 05:16:02 | — |
| base-repro-df | dft-t1x | 09:17:13 | 09:17:31 | — |
| base-repro-df-energy | dft-t1x | 09:17:31 | 09:17:41 | — |
| base-repro-direct | dft-t1x | 09:17:41 | 09:18:05 | — |
| base-cuobjdump | dft-t1x | 09:18:05 | 09:18:07 | — |
| base-count-smoke | dft-t1x | 09:21:03 | 09:21:32 | — |
| fix-repro-df | dft-t1x | 10:03:14 | 10:03:32 | — |
| fix-repro-df-energy | dft-t1x | 10:03:32 | 10:03:42 | — |
| fix-repro-direct | dft-t1x | 10:03:42 | 10:04:06 | — |
| fix-cuobjdump | dft-t1x | 10:04:07 | 10:04:08 | — |
| timing-1-base | dft-t1x | 10:04:08 | 10:04:39 | — |
| stack-trace-energy | dft-t1x | 10:05:18 | 10:05:24 | — |
| stack-trace-force | dft-t1x | 10:05:24 | 10:05:27 | — |
| stack-trace2-energy | dft-t1x | 10:06:44 | 10:06:54 | — |
| stack-trace2-force | dft-t1x | 10:06:54 | 10:07:08 | — |
| base-repeat-direct-frame9 | dft-t1x | 10:09:27 | 10:09:51 | — |
| fix-repro-df | dft-t1x | 10:10:25 | 10:10:41 | — |
| fix-repro-df-energy | dft-t1x | 10:10:41 | 10:10:51 | — |
| fix-repro-direct | dft-t1x | 10:10:51 | 10:11:15 | — |
| fix-cuobjdump | dft-t1x | 10:11:15 | 10:11:17 | — |
| fix-repeat-direct-frame9 | dft-t1x | 10:11:33 | 10:11:56 | — |
| timing-1-base | dft-t1x | 10:11:56 | 10:15:48 | — |
| timing-1-fix | dft-t1x | 10:15:48 | 10:19:42 | — |
| timing-2-base | dft-t1x | 10:19:42 | 10:23:35 | — |
| timing-2-fix | dft-t1x | 10:23:35 | 10:27:29 | — |
| timing-3-base | dft-t1x | 10:27:29 | 10:31:21 | — |
| timing-3-fix | dft-t1x | 10:31:21 | 10:35:14 | — |
| fix-native-and-python-tests | dft-t1x | 10:35:14 | 10:37:37 | — |
| test-python-cuda | dft-t1x | 10:36:02 | 10:36:04 | — |
| test-native-facts | dft-t1x | 10:36:06 | 10:36:06 | — |
| test-ctest | dft-t1x | 10:37:33 | 10:37:33 | — |
| test-ctest-retry | dft-t1x | 10:38:32 | 10:38:38 | — |
| test-python-wb97x | dft-t1x | 10:38:38 | 10:38:42 | — |
| test-base-density-provider | dft-t1x | 10:40:02 | 10:40:02 | — |
| test-base-wb97x | dft-t1x | 10:40:02 | 10:40:06 | — |
| test-native-df-range | dft-t1x | 10:40:24 | 10:40:24 | — |
| test-native-wb-composition | dft-t1x | 10:40:24 | 10:40:24 | — |
| test-native-hf-matrix | dft-t1x | 10:40:24 | 10:40:29 | — |
| test-native-range-runtime | dft-t1x | 10:40:29 | 10:40:29 | — |
| test-native-df-range-test-enabled | dft-t1x | 10:41:06 | 10:41:08 | — |
| test-native-wb-test-enabled | dft-t1x | 10:41:08 | 10:41:10 | — |
| test-base-density-provider-enabled | dft-t1x | 10:42:37 | 10:42:38 | — |
| HORM GPU probe stages | generativeqc-code-3a | 11:13:26 | 11:28:59 | reported split |
| accept-df | dft-t1x | 11:33:54 | 11:34:04 | — |
| accept-range | dft-t1x | 11:34:43 | 11:34:58 | — |
| accept-capability | dft-t1x | 11:36:50 | 11:36:55 | — |
| smoke | dft-t1x | 11:37:24 | 11:40:57 | — |
| stack | dft-t1x | 11:41:40 | 11:42:06 | — |
| l3 | dft-t1x | 11:43:54 | L3 13:25:42 / L5 14:08:00 | unclosed, end censored at each measure Job's finish |

**Build**

| Activity | Source session | Start UTC | End UTC | Interval notes |
| --- | --- | --- | --- | --- |
| build-base | dft-t1x | 08:23:02 | 08:27:08 | reclaimed |
| build-base | dft-t1x | 08:29:15 | 08:29:17 | — |
| build-base | dft-t1x | 08:32:01 | 09:16:09 | — |
| build-fix | dft-t1x | 09:18:07 | 10:03:14 | — |
| trace-interposer-build | dft-t1x | 10:05:18 | 10:05:18 | — |
| trace-interposer-build | dft-t1x | 10:06:44 | 10:06:44 | — |
| HORM inventory, configure and ninja build (299 KB inventory JSON) | generativeqc-code-3a | 10:08:10 | 11:13:24 | reported split |
| build-fix | dft-t1x | 10:08:36 | 10:10:24 | — |
| build | dft-t1x | 10:35:28 | 11:23:21 | — |
| build-base-test-only | dft-t1x | 10:41:10 | 10:42:37 | — |

**Shared-disk I/O**

| Activity | Source session | Start UTC | End UTC | Interval notes |
| --- | --- | --- | --- | --- |
| HORM shared-disk extract (191 MB, 15,868 files) | generativeqc-code-3a | 10:03:03 | 10:04:52 | reported split |

Source files [window-check-bb066df/windows-parsed.json](./window-check-bb066df/windows-parsed.json), [window-check-bb066df/other-session-windows.txt](./window-check-bb066df/other-session-windows.txt).

The revised checks use the reported HORM split. The shared-disk extract is a separate, reported-only window set. The open ωB97X L3 tune is bounded at each measure Job's own finish. The original GPU and build checks were preserved as a superseded version.

**Post-hoc coverage handling.** The superseded checks replaced times with the within-window production median for stream arms with no outside controls. The separate [post-hoc checker](../stream/diag_window_check_posthoc.py) now provides an opt-in `--keep-fully-covered` flag. The revised checks used it to leave fully covered stream arms uncorrected. Their sensitivity inputs equal their baseline inputs by construction. The frozen checker retains its original behavior. Other stream arms use the median of returned production calls outside the windows. The normalized comparison uses only stream arms with an outside control.

The absolute comparison shows the mean seconds per production attempt inside and outside the windows. The normalized comparison divides each time by its stream-and-arm outside-window median before averaging.

| Level | Window set | GenerativeQC DF | GPU4PySCF DF | GenerativeQC Direct | GPU4PySCF Direct |
| --- | --- | --- | --- | --- | --- |
| 3 | GPU activity | 6 | 5 | 5 | 5 |
| 3 | Build | 22 | 23 | 23 | 20 |
| 3 | Shared-disk I/O | 0 | 0 | 0 | 0 |
| 5 | GPU activity | 15 | 14 | 14 | 13 |
| 5 | Build | 19 | 17 | 19 | 18 |
| 5 | Shared-disk I/O | 0 | 0 | 0 | 0 |

The counts above are fully covered stream arms left at baseline.

| Level | Window set | Arm | In/out (n) | Mean seconds in/out | Δ seconds | Normalized in/out |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | GPU activity | GenerativeQC DF | 158 / 1042 | 1.736 / 1.474 | +0.262 | 1.015 / 1.034 |
| 3 | GPU activity | GPU4PySCF DF | 134 / 1066 | 2.892 / 2.484 | +0.408 | 1.044 / 1.010 |
| 3 | GPU activity | GenerativeQC Direct | 146 / 1054 | 3.102 / 2.658 | +0.444 | 1.022 / 1.009 |
| 3 | GPU activity | GPU4PySCF Direct | 151 / 1049 | 9.312 / 9.035 | +0.277 | 0.988 / 1.013 |
| 3 | Build | GenerativeQC DF | 452 / 748 | 1.785 / 1.341 | +0.444 | 1.012 / 1.033 |
| 3 | Build | GPU4PySCF DF | 467 / 733 | 2.859 / 2.319 | +0.540 | 1.069 / 1.012 |
| 3 | Build | GenerativeQC Direct | 477 / 723 | 3.261 / 2.350 | +0.911 | 0.952 / 1.010 |
| 3 | Build | GPU4PySCF Direct | 440 / 760 | 9.294 / 8.940 | +0.354 | 0.997 / 1.012 |
| 3 | Shared-disk I/O | GenerativeQC DF | 16 / 1184 | 1.845 / 1.504 | +0.342 | 1.020 / 1.033 |
| 3 | Shared-disk I/O | GPU4PySCF DF | 16 / 1184 | 2.855 / 2.525 | +0.331 | 1.030 / 1.009 |
| 3 | Shared-disk I/O | GenerativeQC Direct | 0 / 1200 | — / 2.712 | — | — / 1.010 |
| 3 | Shared-disk I/O | GPU4PySCF Direct | 0 / 1200 | — / 9.070 | — | — / 1.012 |
| 5 | GPU activity | GenerativeQC DF | 320 / 880 | 3.297 / 2.505 | +0.792 | 1.043 / 1.018 |
| 5 | GPU activity | GPU4PySCF DF | 300 / 900 | 4.124 / 3.376 | +0.748 | 1.023 / 1.010 |
| 5 | GPU activity | GenerativeQC Direct | 304 / 896 | 4.762 / 3.632 | +1.130 | 1.019 / 1.003 |
| 5 | GPU activity | GPU4PySCF Direct | 314 / 886 | 10.097 / 9.604 | +0.493 | 1.030 / 1.009 |
| 5 | Build | GenerativeQC DF | 380 / 820 | 2.926 / 2.619 | +0.307 | — / 1.022 |
| 5 | Build | GPU4PySCF DF | 371 / 829 | 3.859 / 3.430 | +0.428 | 1.011 / 1.009 |
| 5 | Build | GenerativeQC Direct | 380 / 820 | 4.423 / 3.685 | +0.738 | — / 1.004 |
| 5 | Build | GPU4PySCF Direct | 376 / 824 | 10.030 / 9.598 | +0.433 | 0.994 / 1.010 |
| 5 | Shared-disk I/O | GenerativeQC DF | 0 / 1200 | — / 2.716 | — | — / 1.020 |
| 5 | Shared-disk I/O | GPU4PySCF DF | 11 / 1189 | 3.605 / 3.562 | +0.043 | 1.020 / 1.011 |
| 5 | Shared-disk I/O | GenerativeQC Direct | 15 / 1185 | 3.782 / 3.920 | -0.138 | 1.010 / 1.004 |
| 5 | Shared-disk I/O | GPU4PySCF Direct | 0 / 1200 | — / 9.733 | — | — / 1.010 |

| Level | Treatment | Ratio | Full cohort [CI95] | GPU activity [CI95] | Build [CI95] | Shared-disk I/O [CI95] |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | DF | Throughput | 1.682 [1.655, 1.709] | 1.680 [1.654, 1.708] | 1.681 [1.654, 1.708] | 1.682 [1.655, 1.709] |
| 3 | DF | Dataset hours | 1.693 [1.666, 1.721] | 1.692 [1.665, 1.719] | 1.693 [1.666, 1.720] | 1.693 [1.666, 1.720] |
| 3 | Direct | Throughput | 3.333 [3.239, 3.432] | 3.336 [3.241, 3.437] | 3.331 [3.237, 3.431] | 3.333 [3.239, 3.432] |
| 3 | Direct | Dataset hours | 3.335 [3.241, 3.434] | 3.338 [3.243, 3.439] | 3.333 [3.239, 3.433] | 3.335 [3.241, 3.434] |
| 5 | DF | Throughput | 1.317 [1.298, 1.337] | 1.318 [1.299, 1.337] | 1.317 [1.298, 1.336] | 1.317 [1.298, 1.337] |
| 5 | DF | Dataset hours | 1.325 [1.306, 1.344] | 1.325 [1.307, 1.345] | 1.324 [1.305, 1.344] | 1.325 [1.306, 1.344] |
| 5 | Direct | Throughput | 2.485 [2.422, 2.549] | 2.483 [2.421, 2.546] | 2.485 [2.423, 2.549] | 2.485 [2.422, 2.550] |
| 5 | Direct | Dataset hours | 2.487 [2.425, 2.552] | 2.485 [2.424, 2.549] | 2.488 [2.425, 2.552] | 2.488 [2.425, 2.553] |

Source files [window-check-bb066df/gpu_diag/l3/window-check.json](./window-check-bb066df/gpu_diag/l3/window-check.json), [window-check-bb066df/gpu_diag/l3/absolute-timings.json](./window-check-bb066df/gpu_diag/l3/absolute-timings.json), [window-check-bb066df/gpu_diag/l5/window-check.json](./window-check-bb066df/gpu_diag/l5/window-check.json), [window-check-bb066df/gpu_diag/l5/absolute-timings.json](./window-check-bb066df/gpu_diag/l5/absolute-timings.json), [window-check-bb066df/build/l3/window-check.json](./window-check-bb066df/build/l3/window-check.json), [window-check-bb066df/build/l3/absolute-timings.json](./window-check-bb066df/build/l3/absolute-timings.json), [window-check-bb066df/build/l5/window-check.json](./window-check-bb066df/build/l5/window-check.json), [window-check-bb066df/build/l5/absolute-timings.json](./window-check-bb066df/build/l5/absolute-timings.json), [window-check-bb066df/shared_disk_io/l3/window-check.json](./window-check-bb066df/shared_disk_io/l3/window-check.json), [window-check-bb066df/shared_disk_io/l3/absolute-timings.json](./window-check-bb066df/shared_disk_io/l3/absolute-timings.json), [window-check-bb066df/shared_disk_io/l5/window-check.json](./window-check-bb066df/shared_disk_io/l5/window-check.json), [window-check-bb066df/shared_disk_io/l5/absolute-timings.json](./window-check-bb066df/shared_disk_io/l5/absolute-timings.json).

### Superseded results without HORM

| Level | Treatment | Ratio | Original GPU activity [CI95] | Original build [CI95] |
| --- | --- | --- | --- | --- |
| 3 | DF | Throughput | 1.684 [1.657, 1.712] | 1.696 [1.669, 1.723] |
| 3 | DF | Dataset hours | 1.696 [1.669, 1.724] | 1.707 [1.680, 1.735] |
| 3 | Direct | Throughput | 3.336 [3.242, 3.437] | 3.340 [3.241, 3.446] |
| 3 | Direct | Dataset hours | 3.338 [3.244, 3.438] | 3.342 [3.243, 3.447] |
| 5 | DF | Throughput | 1.322 [1.303, 1.341] | 1.318 [1.299, 1.338] |
| 5 | DF | Dataset hours | 1.329 [1.310, 1.348] | 1.326 [1.307, 1.345] |
| 5 | Direct | Throughput | 2.484 [2.422, 2.550] | 2.483 [2.420, 2.547] |
| 5 | Direct | Dataset hours | 2.487 [2.425, 2.553] | 2.486 [2.423, 2.550] |

Source files [window-check-bb066df/superseded-without-horm/gpu_diag/l3/window-check.json](./window-check-bb066df/superseded-without-horm/gpu_diag/l3/window-check.json), [window-check-bb066df/superseded-without-horm/gpu_diag/l3/absolute-timings.json](./window-check-bb066df/superseded-without-horm/gpu_diag/l3/absolute-timings.json), [window-check-bb066df/superseded-without-horm/gpu_diag/l5/window-check.json](./window-check-bb066df/superseded-without-horm/gpu_diag/l5/window-check.json), [window-check-bb066df/superseded-without-horm/gpu_diag/l5/absolute-timings.json](./window-check-bb066df/superseded-without-horm/gpu_diag/l5/absolute-timings.json), [window-check-bb066df/superseded-without-horm/build/l3/window-check.json](./window-check-bb066df/superseded-without-horm/build/l3/window-check.json), [window-check-bb066df/superseded-without-horm/build/l3/absolute-timings.json](./window-check-bb066df/superseded-without-horm/build/l3/absolute-timings.json), [window-check-bb066df/superseded-without-horm/build/l5/window-check.json](./window-check-bb066df/superseded-without-horm/build/l5/window-check.json), [window-check-bb066df/superseded-without-horm/build/l5/absolute-timings.json](./window-check-bb066df/superseded-without-horm/build/l5/absolute-timings.json).

## Post-hoc GPU4PySCF control across rounds

Each production attempt is paired by configuration ID with the same GPU4PySCF arm and level in round 1. Both rounds recorded GPU4PySCF 1.9.3 and matching GPU4PySCF settings. For each pair, r is the round-2 time divided by the round-1 time. Window membership and the inside/outside comparison are defined entirely in round 2. A common multiplicative machine difference within an arm and level shifts overall r and cancels in the inside/outside ratio. Differences that vary with the configurations can still affect the comparison. Fully in-window stream arms contribute to this control.

| Level | Round 1 physical node | Round 2 physical node |
| --- | --- | --- |
| L3 | qb-prod-gpu409 | qb-prod-gpu483 |
| L5 | qb-prod-gpu031 | qb-prod-gpu172 |

The paired cohorts contain 1,200 returned attempts per arm and level before the stall-ID sensitivity, with zero pair exclusions. The earlier stall sensitivity identified `t1x:C6H10O/rxn9898:1736` in L5 GenerativeQC Direct. The second panel excludes that configuration ID from both L5 GPU4PySCF arms. The L3 GPU4PySCF gap occurred between calls and its two panels are identical. Confidence intervals use 10,000 stream bootstrap draws within the original atom-count bins (seed 20261201), with the same stream draws in both groups. Intervals are conditional on draws with both groups. A window with zero inside attempts has no inside/outside ratio.

### All matched attempts

| Level | Arm | Window set | Inside n / median r [P10, P90] | Outside n / median r [P10, P90] | Inside/outside medians [95% CI] | Valid bootstrap draws |
| --- | --- | --- | --- | --- | --- | --- |
| L3 | DF | GPU activity | 134 / 1.001 [0.984, 1.020] | 1066 / 0.986 [0.944, 1.013] | 1.015 [1.008, 1.024] | 10,000 |
| L3 | DF | Build | 467 / 0.999 [0.978, 1.019] | 733 / 0.978 [0.936, 1.008] | 1.021 [1.013, 1.028] | 10,000 |
| L3 | DF | Shared-disk I/O | 16 / 0.996 [0.984, 1.003] | 1184 / 0.988 [0.946, 1.014] | 1.007 [1.004, 1.011] | 6,521 |
| L3 | Direct | GPU activity | 151 / 0.969 [0.874, 1.014] | 1049 / 0.922 [0.860, 1.007] | 1.050 [1.002, 1.086] | 10,000 |
| L3 | Direct | Build | 440 / 0.940 [0.875, 1.015] | 760 / 0.917 [0.854, 0.999] | 1.025 [1.002, 1.058] | 10,000 |
| L3 | Direct | Shared-disk I/O | 0 / — [—, —] | 1200 / 0.928 [0.861, 1.010] | — | 0 |
| L5 | DF | GPU activity | 300 / 1.022 [1.000, 1.043] | 900 / 1.030 [1.000, 1.049] | 0.992 [0.983, 0.999] | 10,000 |
| L5 | DF | Build | 371 / 1.030 [0.991, 1.046] | 829 / 1.026 [1.001, 1.048] | 1.004 [0.994, 1.011] | 10,000 |
| L5 | DF | Shared-disk I/O | 11 / 1.022 [1.010, 1.024] | 1189 / 1.027 [1.000, 1.048] | 0.995 [0.992, 0.999] | 6,451 |
| L5 | Direct | GPU activity | 314 / 0.914 [0.879, 0.985] | 886 / 0.909 [0.845, 0.987] | 1.005 [0.988, 1.029] | 10,000 |
| L5 | Direct | Build | 376 / 0.909 [0.824, 0.980] | 824 / 0.911 [0.858, 0.987] | 0.998 [0.978, 1.017] | 10,000 |
| L5 | Direct | Shared-disk I/O | 0 / — [—, —] | 1200 / 0.910 [0.853, 0.986] | — | 0 |

### Excluding the round-1 stall ID (L5)

| Level | Arm | Window set | Inside n / median r [P10, P90] | Outside n / median r [P10, P90] | Inside/outside medians [95% CI] | Valid bootstrap draws |
| --- | --- | --- | --- | --- | --- | --- |
| L5 | DF | GPU activity | 300 / 1.022 [1.000, 1.043] | 899 / 1.030 [1.001, 1.049] | 0.992 [0.983, 0.999] | 10,000 |
| L5 | DF | Build | 370 / 1.030 [0.991, 1.046] | 829 / 1.026 [1.001, 1.048] | 1.004 [0.995, 1.011] | 10,000 |
| L5 | DF | Shared-disk I/O | 11 / 1.022 [1.010, 1.024] | 1188 / 1.027 [1.000, 1.048] | 0.995 [0.992, 0.999] | 6,451 |
| L5 | Direct | GPU activity | 314 / 0.914 [0.879, 0.985] | 885 / 0.909 [0.845, 0.987] | 1.005 [0.988, 1.029] | 10,000 |
| L5 | Direct | Build | 375 / 0.909 [0.825, 0.981] | 824 / 0.911 [0.858, 0.987] | 0.998 [0.979, 1.017] | 10,000 |
| L5 | Direct | Shared-disk I/O | 0 / — [—, —] | 1199 / 0.910 [0.853, 0.986] | — | 0 |

Sources [L3 paired timings](window-check-bb066df/g4p-rounds/l3/window-check.json), [L5 paired timings](window-check-bb066df/g4p-rounds/l5/window-check.json), [round-1 stall identification](RESULTS.md#stall-at-14281434-utc-level-5-generativeqc-direct).

## Post-hoc window exclusion and GPU4PySCF attribution

The headline estimates use all 1,200 configurations per level. The paired-round GPU4PySCF control showed the following in-window over out-of-window median timing ratios [95% CI]. L5 uses the control with the historical stall ID excluded.

| Level | GPU4PySCF arm | GPU activity | Build | Shared-disk I/O |
| --- | --- | --- | --- | --- |
| L3 | DF | 1.0151 [1.0079, 1.0243] | 1.0211 [1.0128, 1.0284] | 1.0075 [1.0036, 1.0106] |
| L3 | Direct | 1.0504 [1.0019, 1.0859] | 1.0250 [1.0022, 1.0576] | — |
| L5 | DF | 0.9921 [0.9830, 0.9994] | 1.0044 [0.9945, 1.0110] | 0.9950 [0.9918, 0.9993] |
| L5 | Direct | 1.0048 [0.9876, 1.0289] | 0.9979 [0.9786, 1.0168] | — |

Paired exclusion removes a configuration from all four arms when any arm's production attempt overlaps the selected window set. A fully removed stream drops out of its atom-count bin. Attribution retains all configurations and divides overlapping GPU4PySCF seconds by the corresponding reference contrast. The union contrast pools membership across the diagnostic and build windows and counts each call once. Both analyses preserve startup overhead on retained streams and use the frozen estimator, published bin weights and paired bootstrap seed. Attribution CIs treat the contrast factors as fixed.

The stream counts below follow the original atom-count bins: 4–9, 10–11, 12–13, 14–15, 16–17, and 18–23 atoms. A zero-count bin makes the exclusion ratio unavailable. A missing reference factor indicates an arm with zero overlapping production attempts. Attribution retains the full baseline stream counts.

| Level | Window set | Dropped IDs | Streams remaining by bin | Empty bins | DF reference factor | Direct reference factor |
| --- | --- | --- | --- | --- | --- | --- |
| L3 | GPU activity | 235 | 4, 9, 13, 15, 6, 4 | — | 1.015085 | 1.050396 |
| L3 | Build | 500 | 5, 9, 13, 6, 0, 2 | 5 | 1.021145 | 1.024981 |
| L3 | Shared-disk I/O | 20 | 5, 9, 13, 15, 10, 7 | — | 1.007461 | — |
| L3 | GPU activity ∪ build | 560 | 4, 9, 13, 6, 0, 1 | 5 | 1.021862 | 1.029132 |
| L5 | GPU activity | 389 | 4, 9, 13, 12, 5, 0 | 6 | 0.992065 | 1.004839 |
| L5 | Build | 420 | 5, 9, 13, 1, 4, 7 | — | 1.004437 | 0.997916 |
| L5 | Shared-disk I/O | 20 | 5, 9, 13, 14, 11, 7 | — | 0.995017 | — |
| L5 | GPU activity ∪ build | 660 | 4, 9, 13, 1, 1, 0 | 6 | 0.995275 | 0.991618 |

Ratios are GenerativeQC/GPU4PySCF for throughput and GPU4PySCF/GenerativeQC for dataset GPU-hours. GPU-hours here are the frozen `dataset_estimate` with its measure-stream startup term. Changes are relative to the all-configuration point estimate.

| Level | Window set | Ratio | All configs [95% CI] | Exclusion [95% CI] | Change | Attribution [95% CI] | Change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L3 | GPU activity | DF throughput | 1.6819 [1.6551, 1.7090] | 1.6752 [1.6462, 1.7031] | -0.397% | 1.6790 [1.6523, 1.7059] | -0.172% |
| L3 | GPU activity | Direct throughput | 3.3327 [3.2390, 3.4324] | 3.2835 [3.1893, 3.3845] | -1.478% | 3.3141 [3.2239, 3.4104] | -0.560% |
| L3 | GPU activity | DF dataset GPU-h | 1.6933 [1.6664, 1.7206] | 1.6865 [1.6574, 1.7145] | -0.401% | 1.6904 [1.6636, 1.7175] | -0.170% |
| L3 | GPU activity | Direct dataset GPU-h | 3.3347 [3.2412, 3.4342] | 3.2855 [3.1915, 3.3864] | -1.474% | 3.3161 [3.2261, 3.4122] | -0.558% |
| L3 | Build | DF throughput | 1.6819 [1.6551, 1.7090] | — | — | 1.6666 [1.6404, 1.6930] | -0.909% |
| L3 | Build | Direct throughput | 3.3327 [3.2390, 3.4324] | — | — | 3.3015 [3.2095, 3.4001] | -0.936% |
| L3 | Build | DF dataset GPU-h | 1.6933 [1.6664, 1.7206] | — | — | 1.6781 [1.6518, 1.7047] | -0.898% |
| L3 | Build | Direct dataset GPU-h | 3.3347 [3.2412, 3.4342] | — | — | 3.3036 [3.2117, 3.4021] | -0.932% |
| L3 | Shared-disk I/O | DF throughput | 1.6819 [1.6551, 1.7090] | 1.6825 [1.6553, 1.7094] | +0.036% | 1.6817 [1.6549, 1.7089] | -0.011% |
| L3 | Shared-disk I/O | Direct throughput | 3.3327 [3.2390, 3.4324] | 3.3404 [3.2434, 3.4390] | +0.230% | 3.3327 [3.2390, 3.4324] | +0.000% |
| L3 | Shared-disk I/O | DF dataset GPU-h | 1.6933 [1.6664, 1.7206] | 1.6939 [1.6666, 1.7210] | +0.036% | 1.6931 [1.6662, 1.7204] | -0.011% |
| L3 | Shared-disk I/O | Direct dataset GPU-h | 3.3347 [3.2412, 3.4342] | 3.3423 [3.2455, 3.4408] | +0.230% | 3.3347 [3.2412, 3.4342] | +0.000% |
| L3 | GPU activity ∪ build | DF throughput | 1.6819 [1.6551, 1.7090] | — | — | 1.6654 [1.6393, 1.6921] | -0.976% |
| L3 | GPU activity ∪ build | Direct throughput | 3.3327 [3.2390, 3.4324] | — | — | 3.2933 [3.2013, 3.3917] | -1.182% |
| L3 | GPU activity ∪ build | DF dataset GPU-h | 1.6933 [1.6664, 1.7206] | — | — | 1.6770 [1.6506, 1.7037] | -0.965% |
| L3 | GPU activity ∪ build | Direct dataset GPU-h | 3.3347 [3.2412, 3.4342] | — | — | 3.2954 [3.2035, 3.3937] | -1.177% |
| L5 | GPU activity | DF throughput | 1.3174 [1.2984, 1.3369] | — | — | 1.3201 [1.3009, 1.3399] | +0.205% |
| L5 | GPU activity | Direct throughput | 2.4846 [2.4221, 2.5494] | — | — | 2.4816 [2.4194, 2.5461] | -0.118% |
| L5 | GPU activity | DF dataset GPU-h | 1.3248 [1.3057, 1.3444] | — | — | 1.3275 [1.3083, 1.3474] | +0.203% |
| L5 | GPU activity | Direct dataset GPU-h | 2.4874 [2.4250, 2.5522] | — | — | 2.4845 [2.4223, 2.5489] | -0.118% |
| L5 | Build | DF throughput | 1.3174 [1.2984, 1.3369] | 1.3023 [1.2842, 1.3207] | -1.144% | 1.3152 [1.2963, 1.3347] | -0.164% |
| L5 | Build | Direct throughput | 2.4846 [2.4221, 2.5494] | 2.5480 [2.4961, 2.5986] | +2.551% | 2.4865 [2.4240, 2.5513] | +0.076% |
| L5 | Build | DF dataset GPU-h | 1.3248 [1.3057, 1.3444] | 1.3095 [1.2914, 1.3280] | -1.151% | 1.3226 [1.3036, 1.3422] | -0.163% |
| L5 | Build | Direct dataset GPU-h | 2.4874 [2.4250, 2.5522] | 2.5508 [2.4990, 2.6014] | +2.547% | 2.4893 [2.4268, 2.5541] | +0.075% |
| L5 | Shared-disk I/O | DF throughput | 1.3174 [1.2984, 1.3369] | 1.3170 [1.2977, 1.3368] | -0.028% | 1.3174 [1.2984, 1.3370] | +0.005% |
| L5 | Shared-disk I/O | Direct throughput | 2.4846 [2.4221, 2.5494] | 2.4825 [2.4181, 2.5477] | -0.084% | 2.4846 [2.4221, 2.5494] | +0.000% |
| L5 | Shared-disk I/O | DF dataset GPU-h | 1.3248 [1.3057, 1.3444] | 1.3244 [1.3050, 1.3442] | -0.028% | 1.3249 [1.3058, 1.3445] | +0.005% |
| L5 | Shared-disk I/O | Direct dataset GPU-h | 2.4874 [2.4250, 2.5522] | 2.4853 [2.4210, 2.5505] | -0.084% | 2.4874 [2.4250, 2.5522] | +0.000% |
| L5 | GPU activity ∪ build | DF throughput | 1.3174 [1.2984, 1.3369] | — | — | 1.3207 [1.3017, 1.3404] | +0.256% |
| L5 | GPU activity ∪ build | Direct throughput | 2.4846 [2.4221, 2.5494] | — | — | 2.4953 [2.4328, 2.5603] | +0.433% |
| L5 | GPU activity ∪ build | DF dataset GPU-h | 1.3248 [1.3057, 1.3444] | — | — | 1.3281 [1.3090, 1.3479] | +0.253% |
| L5 | GPU activity ∪ build | Direct dataset GPU-h | 2.4874 [2.4250, 2.5522] | — | — | 2.4982 [2.4357, 2.5631] | +0.432% |

[L3 frozen estimator results](window-check-bb066df/g4p-rounds/l3/ratio-sensitivity.json), [L5 frozen estimator results](window-check-bb066df/g4p-rounds/l5/ratio-sensitivity.json).

## DF route replay and fallback accounting

The traced calls used the measured GQC DF build, method, analytic force endpoint and inputs. Replay traces add synchronization. The route timing distributions below use the original measure records. For the first build, route labels are inferred from the re-measurement replay; the unreplayed streams lack direct L5 trace labels. A replayed stream can contain both fitted and fallback calls.

| Level | GPU start UTC | GPU finish UTC | Actual H100 card-h |
| --- | --- | --- | --- |
| 3 | 2026-12-03T14:17:19Z | 2026-12-03T15:00:34Z | 0.7208 |
| 5 | 2026-12-03T15:00:34Z | 2026-12-03T15:24:46Z | 0.4033 |

Total replay time was 1.1242 H100 card-h from the elapsed GPU-work windows.

The authorized notebook start placed the replay on `qb-prod-gpu089`. The ωB97X notebook remained on `qb-prod-gpu114` at the placement checks.

Source files [route-replay-bb066df/card-hours.json](./route-replay-bb066df/card-hours.json), [route-replay-bb066df/l3-receipts/job-context.txt](./route-replay-bb066df/l3-receipts/job-context.txt), [route-replay-bb066df/l5-receipts/job-context.txt](./route-replay-bb066df/l5-receipts/job-context.txt).

### L3 Re-measurement (DF trace)

The L3 trace covers all 60 measure streams and all 1,200 configurations. Its 16 fallbacks are a complete count.

Production routes were 16 fallback configurations across 15 streams, 1184 fitted across 60 streams, and 0 unknown across 0 streams.

| Route on paired ID | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fallback | GenerativeQC DF | 16 | 3.067 | 3.064 | 2.266 | 3.937 |
| fallback | GPU4PySCF DF | 16 | 2.739 | 2.642 | 2.124 | 3.251 |
| fitted | GenerativeQC DF | 1184 | 1.487 | 1.449 | 0.974 | 1.994 |
| fitted | GPU4PySCF DF | 1184 | 2.526 | 2.531 | 1.910 | 3.092 |
| unknown | GenerativeQC DF | 0 | — | — | — | — |
| unknown | GPU4PySCF DF | 0 | — | — | — | — |

| DF ratio | All configurations [CI95] | After paired fallback removal [CI95] | After-removal CI95 relative width |
| --- | --- | --- | --- |
| Throughput | 1.682 [1.655, 1.709] | 1.702 [1.676, 1.728] | 3.032% |
| Dataset GPU hours | 1.693 [1.666, 1.721] | 1.713 [1.687, 1.739] | 3.031% |

| Route | Converged pairs | Max \|ΔE\| Eh (ID) | Max \|ΔF\| Eh/Bohr (ID) | Frozen E / F caps | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| fallback | 16 | 2.31e-08 (`t1x:C4H5N3/rxn6769:2544`) | 1.087e-05 (`t1x:C4H3NO/rxn9431:53`) | 4e-08 / 5e-05 | None |
| fitted | 1184 | 9.286e-09 (`t1x:C4HNO/rxn3724:131`) | 4.755e-05 (`t1x:C5H10O/rxn9468:443`) | 4e-08 / 5e-05 | None |
| unknown | 0 | — | — | 4e-08 / 5e-05 | None |

Source files [route-replay-bb066df/accounting/bb066df-l3/accounting.json](./route-replay-bb066df/accounting/bb066df-l3/accounting.json).

The memory marker appeared on 15 streams. 15 marked calls belong to the replay fallback set.

The first-marker check counted 60 matching streams. A stream with neither a marker nor a fallback is a match.

Source files [route-replay-bb066df/accounting/bb066df-l3/memory-marker-membership.json](./route-replay-bb066df/accounting/bb066df-l3/memory-marker-membership.json), [route-replay-bb066df/accounting/bb066df-l3/accounting.json](./route-replay-bb066df/accounting/bb066df-l3/accounting.json).

Replay and measure endpoints were paired by stream, role and ID for 1320 calls. Maximum |ΔE| was 3.979e-13 Eh on `t1x:C3H3NO3/rxn6966:2`. Maximum |ΔF| was 7.184e-08 Eh/Bohr on `t1x:C4H3NO/rxn9431:3549`. 0 calls exceeded |ΔE| > 1e-8 Eh or |ΔF| > 1e-6 Eh/Bohr.

Source files [route-replay-bb066df/accounting/bb066df-l3/replay-delta-flags.json](./route-replay-bb066df/accounting/bb066df-l3/replay-delta-flags.json), [route-replay-bb066df/accounting/bb066df-l3/accounting.json](./route-replay-bb066df/accounting/bb066df-l3/accounting.json), [route-replay-bb066df/classification-l3.json](./route-replay-bb066df/classification-l3.json).

**SCF-iteration-slow configurations.** At least 1.5x stream median iterations, among the 20 slowest calls or rxn6966. Known fallbacks are excluded.

| ID | Route | Seconds | SCF iterations | Stream median iterations | Fock builds |
| --- | --- | --- | --- | --- | --- |
| `t1x:C5H10O/rxn9468:443` | fitted | 3.096 | 29 | 19.0 | — |

The linked accounting output includes the twenty slowest GQC DF production calls with iteration count, Fock work and route, plus every fallback ID.

Source files [route-replay-bb066df/accounting/bb066df-l3/scf-iteration-slow.json](./route-replay-bb066df/accounting/bb066df-l3/scf-iteration-slow.json), [route-replay-bb066df/accounting/bb066df-l3/accounting.json](./route-replay-bb066df/accounting/bb066df-l3/accounting.json).

The five slowest calls in `C3H3NO3/rxn6966` are below. The stream median was 1.294 s and 25.0 SCF iterations. The timed records leave the Fock-build counter unset for these calls.

| Configuration | Route | Seconds | SCF iterations | Iterations / stream median |
| --- | --- | --- | --- | --- |
| `t1x:C3H3NO3/rxn6966:38` | fitted | 2.767 | 32 | 1.280 |
| `t1x:C3H3NO3/rxn6966:165` | fitted | 2.556 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:237` | fitted | 2.551 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:309` | fitted | 2.551 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:110` | fitted | 2.507 | 28 | 1.120 |

Source files [route-replay-bb066df/accounting/bb066df-l3/rxn6966-slowest.json](./route-replay-bb066df/accounting/bb066df-l3/rxn6966-slowest.json).

### L3 First measurement (inferred from re-measurement replay)

Production routes were 16 fallback configurations across 15 streams, 1184 fitted across 60 streams, and 0 unknown across 0 streams.

| Route on paired ID | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fallback | GenerativeQC DF | 16 | 3.700 | 3.629 | 2.744 | 4.751 |
| fallback | GPU4PySCF DF | 16 | 2.751 | 2.681 | 2.193 | 3.245 |
| fitted | GenerativeQC DF | 1184 | 2.066 | 1.999 | 1.415 | 2.734 |
| fitted | GPU4PySCF DF | 1184 | 2.575 | 2.573 | 2.048 | 3.069 |
| unknown | GenerativeQC DF | 0 | — | — | — | — |
| unknown | GPU4PySCF DF | 0 | — | — | — | — |

| DF ratio | All configurations [CI95] | After paired fallback removal [CI95] | After-removal CI95 relative width |
| --- | --- | --- | --- |
| Throughput | 1.237 [1.220, 1.255] | 1.248 [1.231, 1.265] | 2.726% |
| Dataset GPU hours | 1.248 [1.230, 1.266] | 1.258 [1.241, 1.275] | 2.728% |

| Route | Converged pairs | Max \|ΔE\| Eh (ID) | Max \|ΔF\| Eh/Bohr (ID) | Frozen E / F caps | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| fallback | 16 | 2.31e-08 (`t1x:C4H5N3/rxn6769:2544`) | 1.087e-05 (`t1x:C4H3NO/rxn9431:53`) | 4e-08 / 5e-05 | None |
| fitted | 1184 | 9.286e-09 (`t1x:C4HNO/rxn3724:131`) | 4.755e-05 (`t1x:C5H10O/rxn9468:443`) | 4e-08 / 5e-05 | None |
| unknown | 0 | — | — | 4e-08 / 5e-05 | None |

Source files [route-replay-bb066df/accounting/9d0b83c-l3/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l3/accounting.json).

The memory marker appeared on 15 streams. 15 marked calls belong to the replay fallback set.

The first-marker check counted 60 matching streams. A stream with neither a marker nor a fallback is a match.

Source files [route-replay-bb066df/accounting/9d0b83c-l3/memory-marker-membership.json](./route-replay-bb066df/accounting/9d0b83c-l3/memory-marker-membership.json), [route-replay-bb066df/accounting/9d0b83c-l3/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l3/accounting.json).

**SCF-iteration-slow configurations.** At least 1.5x stream median iterations, among the 20 slowest calls or rxn6966. Known fallbacks are excluded.

| ID | Route | Seconds | SCF iterations | Stream median iterations | Fock builds |
| --- | --- | --- | --- | --- | --- |
| `t1x:C5H10O/rxn9468:443` | fitted | 4.000 | 29 | 19.0 | — |

The linked accounting output includes the twenty slowest GQC DF production calls with iteration count, Fock work and route, plus every fallback ID.

Source files [route-replay-bb066df/accounting/9d0b83c-l3/scf-iteration-slow.json](./route-replay-bb066df/accounting/9d0b83c-l3/scf-iteration-slow.json), [route-replay-bb066df/accounting/9d0b83c-l3/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l3/accounting.json).

The five slowest calls in `C3H3NO3/rxn6966` are below. The stream median was 1.799 s and 25.0 SCF iterations. The timed records leave the Fock-build counter unset for these calls.

| Configuration | Route | Seconds | SCF iterations | Iterations / stream median |
| --- | --- | --- | --- | --- |
| `t1x:C3H3NO3/rxn6966:38` | fitted | 3.490 | 32 | 1.280 |
| `t1x:C3H3NO3/rxn6966:165` | fitted | 3.213 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:309` | fitted | 3.192 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:237` | fitted | 3.184 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:110` | fitted | 3.113 | 28 | 1.120 |

Source files [route-replay-bb066df/accounting/9d0b83c-l3/rxn6966-slowest.json](./route-replay-bb066df/accounting/9d0b83c-l3/rxn6966-slowest.json).

### L5 Re-measurement (DF trace)

There were **16 observed in the 20 replayed streams**. On those streams, L3 and L5 agreed ID by ID on 400 of 400 configurations. L5 has no direct trace for the remaining 40 streams (800 configurations).

- The L3 replay of the same geometries classified 800 of 800 as fitted and 0 as fallbacks.
- The measured L5 DF memory crossed the 10,000 MiB threshold in 0 of 40 streams. This build retained stack memory after fallback. The indicator includes 800 production readings plus warm-up and repeat-first readings.

The remaining 40 streams are inferred to have no fallback from these two agreeing indicators. The paired-removal throughput ratio is reported under this inference.

[L5 route coverage](route-replay-bb066df/accounting/bb066df-l5/l5-route-coverage.json).

Production routes were 16 fallback configurations across 15 streams, 384 fitted across 20 streams, and 800 unknown across 40 streams.

| Route on paired ID | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fallback | GenerativeQC DF | 16 | 4.452 | 4.258 | 3.158 | 5.648 |
| fallback | GPU4PySCF DF | 16 | 3.820 | 3.743 | 2.997 | 4.494 |
| fitted | GenerativeQC DF | 384 | 2.677 | 2.459 | 1.852 | 3.630 |
| fitted | GPU4PySCF DF | 384 | 3.502 | 3.365 | 2.788 | 4.405 |
| unknown | GenerativeQC DF | 800 | 2.700 | 2.738 | 1.929 | 3.383 |
| unknown | GPU4PySCF DF | 800 | 3.587 | 3.692 | 2.651 | 4.288 |

| DF ratio | All configurations [CI95] | After paired fallback removal [CI95] | After-removal CI95 relative width |
| --- | --- | --- | --- |
| Throughput (after removal under this inference) | 1.317 [1.298, 1.337] | 1.326 [1.308, 1.345] | 2.758% |
| Dataset GPU hours | 1.325 [1.306, 1.344] | 1.333 [1.316, 1.352] | 2.757% |

| Route | Converged pairs | Max \|ΔE\| Eh (ID) | Max \|ΔF\| Eh/Bohr (ID) | Frozen E / F caps | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| fallback | 16 | 2.299e-08 (`t1x:C4H5N3/rxn6769:2544`) | 2.195e-05 (`t1x:C4H3NO/rxn9431:53`) | 4e-08 / 5e-05 | None |
| fitted | 384 | 7.066e-09 (`t1x:C4H3NO/rxn9431:1364`) | 2.438e-05 (`t1x:C4H3NO/rxn9431:3549`) | 4e-08 / 5e-05 | None |
| unknown | 800 | 9.26e-09 (`t1x:C4HNO/rxn3724:131`) | 2.622e-05 (`t1x:C6H10O/rxn9820:1211`) | 4e-08 / 5e-05 | None |

Source files [route-replay-bb066df/accounting/bb066df-l5/accounting.json](./route-replay-bb066df/accounting/bb066df-l5/accounting.json).

The memory marker appeared on 15 streams. 15 marked calls belong to the replay fallback set.

The first-marker check counted 20 matching streams, 40 unreplayed streams. A stream with neither a marker nor a fallback is a match.

Source files [route-replay-bb066df/accounting/bb066df-l5/memory-marker-membership.json](./route-replay-bb066df/accounting/bb066df-l5/memory-marker-membership.json), [route-replay-bb066df/accounting/bb066df-l5/accounting.json](./route-replay-bb066df/accounting/bb066df-l5/accounting.json).

Replay and measure endpoints were paired by stream, role and ID for 440 calls. Maximum |ΔE| was 4.547e-13 Eh on `t1x:C3H3NO3/rxn6966:201`. Maximum |ΔF| was 2.345e-10 Eh/Bohr on `t1x:C7H14/rxn5889:1060`. 0 calls exceeded |ΔE| > 1e-8 Eh or |ΔF| > 1e-6 Eh/Bohr.

Source files [route-replay-bb066df/accounting/bb066df-l5/replay-delta-flags.json](./route-replay-bb066df/accounting/bb066df-l5/replay-delta-flags.json), [route-replay-bb066df/accounting/bb066df-l5/accounting.json](./route-replay-bb066df/accounting/bb066df-l5/accounting.json), [route-replay-bb066df/classification-l5.json](./route-replay-bb066df/classification-l5.json).

**SCF-iteration-slow configurations.** At least 1.5x stream median iterations, among the 20 slowest calls or rxn6966. Known fallbacks are excluded.

No configuration met this selection.

The linked accounting output includes the twenty slowest GQC DF production calls with iteration count, Fock work and route, plus every fallback ID.

Source files [route-replay-bb066df/accounting/bb066df-l5/scf-iteration-slow.json](./route-replay-bb066df/accounting/bb066df-l5/scf-iteration-slow.json), [route-replay-bb066df/accounting/bb066df-l5/accounting.json](./route-replay-bb066df/accounting/bb066df-l5/accounting.json).

The five slowest calls in `C3H3NO3/rxn6966` are below. The stream median was 2.370 s and 25.0 SCF iterations. The timed records leave the Fock-build counter unset for these calls.

| Configuration | Route | Seconds | SCF iterations | Iterations / stream median |
| --- | --- | --- | --- | --- |
| `t1x:C3H3NO3/rxn6966:128` | fitted | 3.900 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:309` | fitted | 2.963 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:165` | fitted | 2.960 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:237` | fitted | 2.959 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:110` | fitted | 2.487 | 27 | 1.080 |

Source files [route-replay-bb066df/accounting/bb066df-l5/rxn6966-slowest.json](./route-replay-bb066df/accounting/bb066df-l5/rxn6966-slowest.json).

### L5 First measurement (inferred from re-measurement replay)

Production routes were 16 fallback configurations across 15 streams, 384 fitted across 20 streams, and 800 unknown across 40 streams.

| Route on paired ID | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fallback | GenerativeQC DF | 16 | 6.186 | 5.919 | 4.336 | 7.882 |
| fallback | GPU4PySCF DF | 16 | 3.748 | 3.697 | 2.955 | 4.423 |
| fitted | GenerativeQC DF | 384 | 4.161 | 3.860 | 2.788 | 5.784 |
| fitted | GPU4PySCF DF | 384 | 3.418 | 3.282 | 2.660 | 4.363 |
| unknown | GenerativeQC DF | 800 | 4.260 | 4.349 | 2.872 | 5.472 |
| unknown | GPU4PySCF DF | 800 | 3.514 | 3.574 | 2.635 | 4.228 |

| DF ratio | All configurations [CI95] | After paired fallback removal [CI95] | After-removal CI95 relative width |
| --- | --- | --- | --- |
| Throughput | 0.821 [0.810, 0.833] | 0.825 [0.814, 0.836] | 2.699% |
| Dataset GPU hours | 0.827 [0.815, 0.838] | 0.830 [0.819, 0.842] | 2.710% |

| Route | Converged pairs | Max \|ΔE\| Eh (ID) | Max \|ΔF\| Eh/Bohr (ID) | Frozen E / F caps | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| fallback | 16 | 2.299e-08 (`t1x:C4H5N3/rxn6769:2544`) | 2.194e-05 (`t1x:C4H3NO/rxn9431:53`) | 4e-08 / 5e-05 | None |
| fitted | 384 | 7.066e-09 (`t1x:C4H3NO/rxn9431:1364`) | 2.438e-05 (`t1x:C4H3NO/rxn9431:3549`) | 4e-08 / 5e-05 | None |
| unknown | 800 | 9.26e-09 (`t1x:C4HNO/rxn3724:131`) | 2.622e-05 (`t1x:C6H10O/rxn9820:1211`) | 4e-08 / 5e-05 | None |

Source files [route-replay-bb066df/accounting/9d0b83c-l5/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l5/accounting.json).

The memory marker appeared on 15 streams. 15 marked calls belong to the replay fallback set.

The first-marker check counted 20 matching streams, 40 unreplayed streams. A stream with neither a marker nor a fallback is a match.

Source files [route-replay-bb066df/accounting/9d0b83c-l5/memory-marker-membership.json](./route-replay-bb066df/accounting/9d0b83c-l5/memory-marker-membership.json), [route-replay-bb066df/accounting/9d0b83c-l5/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l5/accounting.json).

**SCF-iteration-slow configurations.** At least 1.5x stream median iterations, among the 20 slowest calls or rxn6966. Known fallbacks are excluded.

No configuration met this selection.

The linked accounting output includes the twenty slowest GQC DF production calls with iteration count, Fock work and route, plus every fallback ID.

Source files [route-replay-bb066df/accounting/9d0b83c-l5/scf-iteration-slow.json](./route-replay-bb066df/accounting/9d0b83c-l5/scf-iteration-slow.json), [route-replay-bb066df/accounting/9d0b83c-l5/accounting.json](./route-replay-bb066df/accounting/9d0b83c-l5/accounting.json).

The five slowest calls in `C3H3NO3/rxn6966` are below. The stream median was 3.770 s and 25.0 SCF iterations. The timed records leave the Fock-build counter unset for these calls.

| Configuration | Route | Seconds | SCF iterations | Iterations / stream median |
| --- | --- | --- | --- | --- |
| `t1x:C3H3NO3/rxn6966:128` | fitted | 5.515 | 28 | 1.120 |
| `t1x:C3H3NO3/rxn6966:237` | fitted | 4.898 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:309` | fitted | 4.876 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:165` | fitted | 4.858 | 34 | 1.360 |
| `t1x:C3H3NO3/rxn6966:38` | fitted | 4.011 | 27 | 1.080 |

Source files [route-replay-bb066df/accounting/9d0b83c-l5/rxn6966-slowest.json](./route-replay-bb066df/accounting/9d0b83c-l5/rxn6966-slowest.json).
