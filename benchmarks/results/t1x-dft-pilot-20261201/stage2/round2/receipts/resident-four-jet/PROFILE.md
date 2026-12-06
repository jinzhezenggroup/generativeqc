# D9 kernel profile

D9 is the declared N′ + F4 + fitted SCF and force XC tile arm at
`fcf4366d5d6158c71deea0a0ca53bd6bb5bf8d05`. The library SHA-256 is
`acc64ab96a43aabb636d3228be9399031d0d43e22b0aadc3eb0cdb0049afd211` and the
native identity is `02463eff5686488e942d09a6a3c81d2fb2f778043400bfa98ec09338549b58d1`.
The capture used four separate cold E+F diagnostic calls on one H100. Nsight
Systems recorded CUDA, NVTX and OS runtime. The binary emitted no NVTX markers,
so the reducer aligned native progress timestamps to the Nsight session clock
using its exported POSIX monotonic clock mapping. GPU busy is the union of
kernel intervals across streams. Idle excludes both kernels and transfers.
Native progress attaches fences to traced subregions, so the wall and wait
times include profiler overhead. These captures are for attribution only.
[Native identity](profile/native.json) · [Data](profile/profile-summary.json) ·
[Raw archive SHA-256](profile/raw.sha256)

| Column | Structure | Grid points | Physical Fock builds | SCF / force tile |
| --- | --- | ---: | ---: | ---: |
| L3/9 | `t1x:C6H12O/rxn5941:9` | 216,486 | 14 | 8,192 / 8,192 |
| L3/103 | `t1x:C5H12O2/rxn6065:103` | 216,450 | 11 | 8,192 / 8,192 |
| L5/9 | `t1x:C6H12O/rxn5941:9` | 583,326 | 14 | 8,192 / 8,192 |
| L5/103 | `t1x:C5H12O2/rxn6065:103` | 583,326 | 11 | 8,192 / 8,192 |

## SCF

Each entry is wall ms / kernel busy ms / launches. The mid-SCF build is
physical build 7 on frame 9 and build 6 on frame 103. The gross XC owner row
includes native subregions and their gaps. Chemical phases correspond to
`src/dft/cuda_ks.cpp` and the tile loop in
`src/dft/cuda_xc_kernels.cuh:225–390` at D9. [Data](profile/profile-summary.json)

| Phase | L3/9 | L3/103 | L5/9 | L5/103 |
| --- | ---: | ---: | ---: | ---: |
| SCF and final proof before force | 597.83 / 389.47 / 7,964 | 511.24 / 307.45 / 6,455 | 1,334.24 / 908.28 / 12,374 | 1,074.83 / 723.76 / 9,920 |
| Mid-SCF build | 39.60 / 27.95 / 503 | 42.95 / 28.09 / 503 | 88.90 / 64.79 / 818 | 90.86 / 65.64 / 818 |
| Mid-SCF J + K + erf | 2.04 / 0.63 / 11 | 2.67 / 0.74 / 11 | 2.03 / 0.63 / 11 | 2.15 / 0.73 / 11 |
| J | 0.29 / 0.05 / 5 | 0.39 / 0.05 / 5 | 0.31 / 0.05 / 5 | 0.31 / 0.05 / 5 |
| Full-range K | 0.74 / 0.29 / 3 | 0.91 / 0.34 / 3 | 0.72 / 0.29 / 3 | 0.78 / 0.34 / 3 |
| erf K | 0.70 / 0.29 / 3 | 0.93 / 0.35 / 3 | 0.70 / 0.29 / 3 | 0.76 / 0.34 / 3 |
| XC including orchestration | 31.01 / 21.81 / 191 | 33.30 / 22.11 / 191 | 80.51 / 58.66 / 506 | 82.46 / 59.70 / 506 |
| XC compute owner | 29.89 / 21.81 / 191 | 31.85 / 22.11 / 191 | 77.67 / 58.66 / 506 | 79.73 / 59.70 / 506 |
| Other build work, including DIIS and eigensolve | 6.56 / 5.52 / 301 | 6.98 / 5.24 / 301 | 6.36 / 5.50 / 301 | 6.25 / 5.20 / 301 |

The detailed XC rows use native wall intervals and named CUDA kernels. A
kernel launched on another stream can overlap a native subregion. The
reduction kernels have no separate native wall interval. Deferring their
wall accounting to the owner also avoids charging trace waits twice.
[Data](profile/profile-summary.json)

| Mid-SCF XC work | Metric | L3/9 | L3/103 | L5/9 | L5/103 |
| --- | --- | ---: | ---: | ---: | ---: |
| Four-jet AO values and gradients, `ao_radial_kernel_4` | Wall / busy / launches | 5.45 / 2.64 / 27 | 5.63 / 2.74 / 27 | 14.54 / 6.99 / 72 | 15.86 / 7.25 / 72 |
| Density and gradient, `occupied_density_products` and `occupied_density_features` | Wall / busy / launches | 5.19 / 2.26 / 54 | 6.14 / 2.35 / 54 | 13.50 / 6.02 / 144 | 14.10 / 6.29 / 144 |
| Functional, `automatic_evaluate_points` | Wall / busy / launches | 1.96 / 0.95 / 27 | 2.24 / 0.95 / 27 | 5.74 / 2.66 / 72 | 5.31 / 2.64 / 72 |
| Potential, `compact_potential_panels` and `tiled_potential` | Wall / busy / launches | 15.35 / 13.68 / 54 | 15.32 / 13.77 / 54 | 39.70 / 36.83 / 144 | 40.11 / 37.17 / 144 |
| Totals, `accumulate_compensated_xc_totals` and `fold_compensated_xc_totals` | Busy / launches | 2.27 / 28 | 2.30 / 28 | 6.16 / 73 | 6.35 / 73 |
| Trace event synchronizations | Host wall / calls | 21.99 / 136 | 21.46 / 136 | 58.72 / 361 | 60.04 / 361 |
| Trace event creates or destroys | Host wall / calls | 0.28 / 272 | 0.41 / 272 | 0.76 / 722 | 0.74 / 722 |
| CUDA stream/device synchronizations inside owner | Host wall / calls | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| CUDA allocation and release inside owner | Host wall / calls | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| GPU idle in XC compute owner | Total / longest gap ms | 8.08 / 0.55 | 9.73 / 0.26 | 19.00 / 0.45 | 20.02 / 0.92 |

Potential assembly uses the generated symmetric lower-triangular tile
contraction and scatter without a separate symmetrization launch
(`python/generativeqc_compiler/dft/xc_contraction_cuda.py:632–637`).
`tiled_potential` alone used 35.993 and 36.284 ms of L5 device time. L5 raw
AO kernels account for 11.908% and 12.144% of XC owner kernel busy time, and
8.676% and 8.792% of gross XC wall time. R1 cannot reach the cohort target
alone under its unchanged admission. Those fractions distinguish physical
kernel work from waits inserted by the profiling run.
[Data](profile/profile-summary.json)

## Force

The DF slots are native host intervals with overlapping kernel intervals
clipped to the slot. The XC force grid runs on a separate stream, and some
grid kernels are still outstanding during the one-electron bridge. Force
rows that use a GPU dispatch-to-completion envelope overlap the native rows.
The one-electron bridge includes the kinetic/nuclear-attraction and overlap
responses with the stationary D/W weights. The final proof prepares the
energy-weighted density before the force step. The shared stationary geometry
kernel fuses AO motion and grid weight response. This capture cannot isolate
their wall times, or isolate the host cost of nuclear and Pulay assembly
inside the bridge and terminal residual. See
`src/dft/cuda_stationary_controller.cpp:389–401,494–539,583–633`,
`src/dft/cuda_ks.cpp:5325–5441`, and
`src/scf/fock_prepared.cpp:1151–1178`. [Data](profile/profile-summary.json)

| Phase | Metric | L3/9 | L3/103 | L5/9 | L5/103 |
| --- | --- | ---: | ---: | ---: | ---: |
| Total stationary force | Wall / busy / launches | 577.45 / 103.18 / 5,709 | 591.72 / 130.05 / 6,468 | 692.01 / 167.83 / 6,069 | 630.57 / 194.57 / 6,828 |
| DF full-range J+K | Wall / busy / launches | 285.74 / 24.79 / 1,650 | 291.18 / 24.70 / 1,654 | 311.43 / 24.84 / 1,650 | 272.14 / 24.77 / 1,654 |
| DF full-range K | Wall / busy / launches | 268.22 / 16.07 / 1,585 | 273.71 / 15.78 / 1,589 | 294.42 / 16.09 / 1,585 | 255.40 / 15.82 / 1,589 |
| DF full-range J | Wall / busy / launches | 17.52 / 8.72 / 65 | 17.48 / 8.92 / 65 | 17.01 / 8.75 / 65 | 16.74 / 8.94 / 65 |
| DF erf K | Wall / busy / launches | 128.79 / 36.56 / 3,835 | 139.64 / 63.57 / 4,590 | 138.36 / 36.61 / 3,835 | 132.17 / 63.42 / 4,590 |
| XC higher AO jets, `ao_radial_kernel_10` | Envelope / busy / launches | 40.83 / 4.69 / 27 | 41.06 / 4.70 / 27 | 108.96 / 12.62 / 72 | 108.43 / 12.65 / 72 |
| XC density jets, point XC and geometric response | Envelope / busy / launches | 41.18 / 32.09 / 162 | 41.43 / 32.09 / 162 | 109.06 / 86.60 / 432 | 108.62 / 86.53 / 432 |
| One-electron bridge host span | Wall / all busy in span / launches | 44.97 / 38.97 / 205 | 44.82 / 38.98 / 205 | 114.90 / 99.26 / 541 | 111.01 / 100.51 / 549 |
| Wall outside DF and one-electron bridge | Wall / busy / launches | 117.95 / 2.85 / 19 | 116.08 / 2.80 / 19 | 127.32 / 7.11 / 43 | 115.25 / 5.87 / 35 |
| Force GPU idle | Total / longest gap ms | 473.47 / 87.09 | 460.87 / 83.26 | 522.17 / 89.88 | 434.03 / 81.72 |

The XC force group comprises `audit_contraction`,
`cooperative_feature_kernel`, `stationary_evaluate_points`, the stationary
grid-owner map, `geometry_cooperative_kernel` and `geometry_reduce`.
The first two kernels together used 1.84/1.83 ms at L3 and 4.87/4.87 ms at
L5 (frames 9/103), with 27 or 72 calls each. The point functional used
1.10/1.11 ms and 3.04/3.03 ms. Fused motion and Becke weight response used
26.02/26.04 ms and 70.26/70.34 ms. Its terminal reduction used 3.09/3.06 ms
and 8.30/8.16 ms. The implicit-nucleus kernel belongs to the one-electron
bridge, where its two launches total about 3.3 ms in each profile
(`src/scf/cuda/one_electron_gradient_launch.cuh:293–310`).
Nuclear repulsion itself used one `nuclear_all_kernel` launch of
0.2384–0.2396 ms. The single named `occupied_weighted_density_kernel` used
0.0056–0.0059 ms before the force span; that excludes its surrounding matrix
work and final proof.
[Data](profile/profile-summary.json)

## Preparation and call total

The nominal grid construction wall is a dispatch envelope. `source_setup`
includes non-kernel shell metadata, source preparation and both metric
integral kernels. Metric factorization is a separate phase. The first solver
setup and CUDA initialization are part of these cold diagnostic calls.
The compiled XC and force owners were loaded from the verified AOT build.
There were zero recorded file-access events during the native preparation
spans. No separately marked JIT or cache lookup span is available. Host basis
and provider work outside named scopes remains in the residual.
[Data](profile/profile-summary.json) · [Native identity](profile/native.json)

| Phase | Metric | L3/9 | L3/103 | L5/9 | L5/103 |
| --- | --- | ---: | ---: | ---: | ---: |
| Total native call through cleanup | Wall / busy / launches | 1,706.20 / 542.89 / 15,002 | 1,582.26 / 487.79 / 14,252 | 2,578.17 / 1,135.57 / 20,222 | 2,207.56 / 977.74 / 18,527 |
| Preparation | Wall / busy / launches | 517.87 / 50.24 / 1,329 | 464.17 / 50.28 / 1,329 | 536.10 / 59.46 / 1,779 | 490.49 / 59.42 / 1,779 |
| Grid construct, partition, normalize | Envelope / busy / launches | 4.84 / 1.43 / 212 | 6.14 / 1.44 / 212 | 13.75 / 3.79 / 572 | 13.28 / 3.84 / 572 |
| AO discovery and selection | Wall / busy / launches | 60.28 / 4.05 / 54 | 54.72 / 4.00 / 54 | 53.52 / 10.76 / 144 | 53.25 / 10.68 / 144 |
| One-electron integrals | Wall / busy / launches | 10.68 / 2.32 / 4 | 10.69 / 2.30 / 4 | 10.04 / 2.36 / 4 | 9.93 / 2.34 / 4 |
| Shell/basis and DF source setup | Wall / busy / launches | 123.98 / 10.60 / 2 | 125.41 / 10.25 / 2 | 115.18 / 10.62 / 2 | 114.18 / 10.24 / 2 |
| Metric factorization and eigensolve | Wall / busy / launches | 212.82 / 14.50 / 342 | 150.81 / 14.53 / 342 | 193.42 / 14.54 / 342 | 151.81 / 14.54 / 342 |
| Raw three-centre generation | Wall / busy / launches | 16.58 / 14.06 / 130 | 16.96 / 14.49 / 130 | 16.45 / 14.12 / 130 | 17.02 / 14.51 / 130 |
| Metric whitening and projection | Wall / busy / launches | 1.35 / 0.49 / 6 | 1.39 / 0.49 / 6 | 1.28 / 0.49 / 6 | 1.29 / 0.49 / 6 |
| Initial guess and state | Wall / busy / launches | 5.42 / 2.58 / 569 | 6.04 / 2.58 / 569 | 4.83 / 2.56 / 569 | 5.64 / 2.56 / 569 |
| Other preparation | Wall / busy / launches | 86.74 / 1.64 / 222 | 98.15 / 1.65 / 222 | 141.38 / 4.01 / 582 | 137.37 / 4.05 / 582 |
| Preparation GPU idle | Total ms | 463.66 | 409.73 | 469.45 | 424.09 |

## Repeated work and candidates

- **AO evaluations repeat on identical inputs.** The four-jet panels depend
  on geometry, quadrature and active AO mapping. `xc_ao` in
  `src/dft/cuda_xc_kernels.cuh:228–256` runs once per tile on every profiled
  Fock build. Reusing those panels is the direct optimization. Density
  projection, functional evaluation, potential and compensated totals
  consume the current density or its derivatives and must run again.
- **R1's unchanged point-batch prerequisite is decisive.**
  `src/dft/cuda_ks.cpp:2696–2702` also requires at least 524,288 grid
  points and at most 256 AOs (`ks_tile_policy.hpp:26–27`).
  `src/dft/cuda_xc.cpp:520–541,609–629` requires the point-batch owner for
  retention. The automatic-AOT binding publishes a single-point launcher and
  a null qualified batch launcher, including when the program is supplied
  explicitly (`python/generativeqc_compiler/dft/ao_cuda.py:1210–1212`,
  `src/dft/cuda_xc.cpp:295–298`). Its existing batch callback has layout
  qualification only. Extending the already single-tile resident reader
  would need a separately approved lifetime and resource design. A candidate
  could populate once before evaluation, preserve the per-tile map and
  ordering, and demonstrate allocation refusal with the bounded tile still
  available. The traced raw saving if every eligible subsequent build
  eliminated its AO launches entirely is about 91 and 73 ms on the two L5
  controls, before cache write/read costs or cohort weighting.
- **Vxc is the largest grid-scaling compute slot.** L5 spends 36–37 ms per
  build on the same potential assembly *operation* on different densities.
  The generated indexed GEMM alternative is qualified for a different
  regime, currently at least 512 AOs
  (`python/generativeqc_compiler/dft/xc_lowering_profile.py:20–39`,
  `xc_potential_lowering.py:69–83`). The mapped-XC crossover note
  `2026-10-05-mapped-xc-density-crossover.md:28–47` records the earlier
  rejection of small-tile indexed density GEMM. On the profiled L5 jobs,
  meeting 30 ms across the endpoint requires roughly 2.14–2.73 ms saved per
  physical build. The potential slot is large enough to qualify the
  existing symmetric FP64 GEMM and scatter path in a separate diagnostic arm.
  This arithmetic is sizing rather than an observed saving.
- **Force motion and Becke contraction are the other large growing device
  slot.** Its phased alternative is guarded for at least 48 atoms, cached
  all-point lanes and qualified hardware
  (`src/dft/native_stationary_runtime.cuh:21–36`,
  `python/generativeqc_compiler/method/stationary_native_cuda.py:366`,
  Agent Note `2026-10-19-functional-independent-phased-becke.md:19–29`).
  The generated cooperative work is fused with Becke response. The profile
  gives its budget, but cannot predict a 30 ms saving from enabling a
  different schedule here.

#3414's exclusion was a qualification boundary for the fitted pure-GGA
endpoint. Its PR and associated note tie safety to immutable geometry,
quadrature and AO maps, the complete memory account and allocation fallback.
They give no exchange-specific correctness reason. This is separate from the
automatic point provider's explicit batch qualification boundary.
[#3414](https://github.com/jinzhezenggroup/generativeqc/pull/3414) ·
[`2026-12-01-resident-df-j-and-compact-gga-panels.md`](https://github.com/jinzhezenggroup/generativeqc/blob/8d88a7c2facdc919fff9776351916d9ec5e364b8/.agents/notes/implemented/performance/2026-12-01-resident-df-j-and-compact-gga-panels.md)
