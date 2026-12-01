# Published GPU benchmark artifacts

## HF/DFT paper figures and CCSD(T)/CBS series

| Calculation | Measurements and reproduction | Figure |
|---|---|---|
| HF/DFT, H100 and RTX 5090 | [Three-process paper datasets](paper-hfdft-cold3-20261115/README.md) | [H100](../../assets/paper-hfdft-cold3-h100.svg), [RTX 5090](../../assets/paper-hfdft-cold3-rtx5090.svg) |
| HF/DFT, H100 | November 2026 repetitions on [`a6d5a3c00`](paper-hfdft-cold3-20261118/README.md), [`cddde09a0`](paper-hfdft-cold3-20261119/README.md), and [`471ea1a0a`](paper-hfdft-cold3-20261120/README.md) | [November 18](../../assets/paper-hfdft-cold3-20261118-h100.svg), [November 19](../../assets/paper-hfdft-cold3-20261119-h100.svg), [November 20](../../assets/paper-hfdft-cold3-20261120-h100.svg) |
| DF-CCSD(T)/CBS, RTX 5090 | [QM7 C1–C7 endpoints and independent checks](cbs-routine-standard-20261025/README.md) | [DF-CCSD(T)/CBS](../../assets/readme-cbs-performance.svg) |

## Other campaigns

The [combined #3064/#3065 RTX 5090 refresh](readme-rtx5090-composed-20261111/README.md)
retains all 512 fresh HF/DFT E+force calls, both engines' [per-pair errors](readme-rtx5090-composed-20261111/errors.md)
and the [direct](../../assets/readme-direct-defaults.svg) and
[density-fitted](../../assets/readme-df-defaults.svg) figures.
The [H100 counterpart on `46942b9f0`](readme-h100-20261117/README.md) retains the
same 512-call matrix, its [per-pair errors](readme-h100-20261117/errors.md),
and [direct](../../assets/readme-direct-defaults-h100.svg) and
[density-fitted](../../assets/readme-df-defaults-h100.svg) figures; the
[H100 cohort on `a7241b4fd`](readme-h100-20261112/README.md) is the pre-#3111/#3112
ωB97M-V baseline, and the [cohort on `5533417aa`](readme-h100-20261111/README.md)
records the #3069 DF ωB97M-V fix.

The [final 2026-10-25 default-only refresh](readme-refresh-20261025/README.md)
retains all 128 populations / 512 complete E+F calls under the #2786 framework,
with one measured source, both engines, all independent accuracy failures shown,
and unchanged CCSD(T)/CBS. The [preceding pure-Coulomb campaign](r2scan-endpoints-20261025/README.md)
retains its implementation qualification and original figures.

The [2026-10-25 README comparison](df-dft48-work-20261025/README.md)
remeasures all eight HF/DFT methods in Direct and DF with native Standard/Fast
and one GPU4PySCF default SCF profile. Both engines include complete moving-grid
force response. The report retains common independent accuracy gates, actual
work, failed populations and the [remaining configuration differences](df-dft48-work-20261025/conditions.md).
The [previous repaired comparison](readme-repaired-20261021/README.md) and
[earlier comparison](readme-unified-20261021/README.md) retain their original
tables and verified published-Git snapshots.

The [initial 2026-10-20 default-grid refresh](readme-defaults-20261020/README.md)
retains 765 complete cold/warm E+F calls across all eight HF/DFT methods,
including public Standard/Fast modes. That frozen native source rejected the
reference's default g-shell auxiliary basis; those failures remain explicit. These are stock
latencies with different force-response conventions, not qualified speedups.

The [2026-10-20 CCSD(T)/CBS Fast campaign](readme-cbs-fast-20261020/README.md)
compares complete Standard/Fast QM7 C1–C7 calls with the same binary and GPU
within each pair. Fast combines relaxed convergence with default FP32 DF-CCSD
preconvergence and FP64 physical checks/response. Constituent and
composite energy/full-force differences pass the declared allowances; independent
C2 directional checks and single-observation timing limits remain explicit.

The [2026-10-16 shared Fast qualification](shared-fast-20261016/README.md)
separates shared J/K, nonlocal packet and native-force gains from remaining
small-system slowdowns, with source-bound independent accuracy and work counts.

The [2026-10-15 combined #2531/#2532 HF/DFT refresh](readme-refresh-20261015/README.md)
reports native Direct/DF E+F timings against unchanged historical GPU4PySCF
references, with independent accuracy checks, SCF work and cache-priming receipts.
Its 2026-10-17 native-only ωB97M-V DF/96 supplement adds a complete cold endpoint
with explicit memory allowances; the five-repeat warm population timed out.

The [2026-10-15 r²SCAN-3c qualification](r2scan3c-final-validation-20261015/README.md)
records independent Direct/DF numerics and complete 3/12/48/96-atom cold/moved
endpoints, including work-confounded results and the limits of default enablement.

The [2026-10-14 master WB97M-V refresh](readme-wb97mv-20261014/README.md)
retains native direct cold/warm populations through 96 atoms and DF through
48 atoms. Missing reference accuracy is explicit and does not suppress DF/48;
only the incomplete DF/96 point is omitted, with negative evidence retained separately.
The 2026-10-15 correction remeasures native 3/12-atom points after explicit
compilation-cache priming in separate processes, retaining the original outliers.

The [2026-10-14 full DF-HF/RI-JK CBS campaign](readme-cbs-full-20261014/README.md)
measures complete QM7 C1–C7 E+F with consistent fitted analytic response and
shared JKFIT/correlation auxiliaries. It follows independent small-system
qualification and retains the earlier budget-refused campaign separately.

The [2026-10-13 DF-CCSD(T)/CBS campaign](readme-cbs-20261013/README.md) measures
complete GPU energy + analytic-force endpoints for fixed QM7 C1–C7 alkanes,
with cc-pV[D,T]Z MP2 correlation extrapolation and a DZ DF-CCSD(T) correction.
It retains exact RHF references, shared same-basis work, independent directional
force checks, and explicit incomplete/unchecked outcomes.

The [2026-10-13 HF/DFT comparison](readme-dft-20261013/README.md) measures complete
cold/warm direct and density-fitted endpoints based on master `e0ad22036` for HF, PBE, PBE0,
B3LYP, r2SCAN, r2SCAN-3c, M06-2X and ωB97M-V. The report distinguishes original
master measurements from the force-memory fix reruns. It retains independent numerical
checks, per-repeat SCF work and unsuccessful outcomes in unchanged live
summaries. The superseded report, ancillary receipts, figures and tables are
recoverable through its verified merged-Git snapshot.

The [2026-09-22 endpoint investigation](readme-20260922/README.md) retains
matched GPU HF, partial DFT and internal CCSD(T) measurements from master
`572fbd6d` through a verified merged-Git snapshot. It is historical diagnostic
evidence, **not qualified for README publication**: correctness, completeness
and capability blockers stopped that campaign. Its stopped and unsupported
paths have no inferred native timings or later scientific qualification.

## Adding and maintaining evidence

Keep a short, reviewable summary of scope, acceptance thresholds, observed
results, source/environment identity and reproduction commands beside each
archive. Full traces, repeated per-node checks, state dumps and historical
machine scripts belong in checksum-verified external storage, not expanded JSON
diffs or new source-controlled run bundles. The
[historical checkout archive](retention-checkout/README.md) documents the retained
release snapshot and offline Git recovery route.
Preserve distinct cases, budgets, runs and failures; compression must not
change original bytes or weaken scientific gates. Keep small test-required
reference fixtures directly usable, with their provenance and licenses.

For each PR, report implementation, test, and evidence/data line deltas
separately, plus archive sizes. Record the archive SHA-256, member hashes and
source commit in a manifest; verify restoration before removing originals.
Source identity can use immutable Git commits/blobs instead of duplicate
source trees, provided all referenced bytes remain recoverable. Run new
experiments into fresh `build/` directories, never into historical archives.

The merged [RCCSD A](rccsd-148-a/README.md), [B](rccsd-148-b/README.md),
[C](rccsd-148-c/README.md) and [fixed-density XC](xc-integration-162/README.md)
records use the standard-library `python -m tools.unpack_evidence` verifier.
Their manifests inventory the archived files; their READMEs retain results and
commands. Archive hashes establish integrity, not independent authentication
or renewed scientific acceptance. Git history still retains the old expanded
files; this layout reduces current checkout and review burden.


The [CG01 protocol controls](cg01/README.md) record independent small-reference
stability, CPU/CUDA HF endpoints, and a separate CUDA compilation smoke check.
They demonstrate the shared validation schema without claiming a speedup.

The [CG08 TensorIR CPU records](cg08/README.md) check typed tensor fragments,
serialization, and conservative rewrites against independent coordinate loops.

The [issue #179 response records](response-179/README.md) check the shared
matrix-free RHF response operator, explicit tiny-matrix/finite-rotation
oracles, bounded GMRES/block/recycled multi-RHS solves, and real RTX 5090 DF
J/K actions.  The records also state the CPKS/`#162` fail-closed boundary.

The [issue #135 f-shell matrix](f-shell-135/README.md) records all-34 release
resources and independent GPU numerics, actual f-containing molecular endpoints,
scoped FPPS acceptance, and the unsupported bounded-batch boundary. Development
measurements retain their original source identity and are verified by hashes.

The current build provenance snapshot is available in
[`build-ledger-current.json`](build-ledger-current.json).  It records the
repository state, host/toolchain versions, CMake CUDA architecture values,
Ninja per-output timings, cache configuration, and explicit placeholders for
scenarios that require a controlled clean checkout.  Regenerate it with:

```bash
PYTHONPATH=. python benchmarks/build_ledger.py \
  --build-dir build --repository . \
  --output benchmarks/results/build-ledger-current.json
```

These JSON files retain raw synchronized timing samples, accuracy differences,
the clean source commit, package versions, and CUDA device metadata. The two
engines use the same case-specific AO representation, SCF tolerances,
energy-plus-gradient workload, and allocated RTX 5090. VibeQC submits one
homogeneous fixed-topology batch; GPU4PySCF 1.8.1 retains one warm object per
system and invokes its single-system interface sequentially inside the same
batch timing boundary.

<!-- BEGIN GENERATED PARITY TABLE -->
## Historical 96/192-AO parity snapshot

This snapshot records VibeQC source `a5473bf`, with five interleaved warm
samples per engine. The 192-AO batch-4 artifact is retained in Git history.

| AO | Batch | Artifact | Source | Samples | Ordinary VibeQC / GPU4PySCF | Iteration-matched branch | Matched speedup | Max dE | Max dF |
| ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 96 | 1 | [`rtx5090-a5473bf-water-tetramer-def2-svp-spherical-b1`](rtx5090-a5473bf-water-tetramer-def2-svp-spherical-b1.json) | `a5473bf` | 5 | 416.829 ms / 1948.937 ms | 3 | 3.579x | 1.71e-12 Eh | 1.76e-11 Eh/bohr |
| 96 | 4 | [`rtx5090-a5473bf-water-tetramer-def2-svp-spherical-b4`](rtx5090-a5473bf-water-tetramer-def2-svp-spherical-b4.json.gz) | `a5473bf` | 5 | 1194.954 ms / 7260.944 ms | unavailable (unmatched) | n/a | 3.24e-12 Eh | 1.66e-11 Eh/bohr |
| 192 | 1 | [`rtx5090-a5473bf-water-octamer-s4-def2-svp-spherical-b1`](rtx5090-a5473bf-water-octamer-s4-def2-svp-spherical-b1.json.gz) | `a5473bf` | 5 | 2495.702 ms / 2219.326 ms | unavailable (unmatched) | n/a | 8.75e-12 Eh | 5.49e-11 Eh/bohr |
| 192 | 4 | [`rtx5090-a5473bf-water-octamer-s4-def2-svp-spherical-b4`](https://github.com/jinzhezenggroup/generativeqc/blob/ba2307029540fd8eb24c56b8c53bbd882a1d601a/benchmarks/results/rtx5090-a5473bf-water-octamer-s4-def2-svp-spherical-b4.json) | `a5473bf` | 5 | 10558.560 ms / 7401.350 ms | unavailable (unmatched) | n/a | 1.27e-11 Eh | 2.44e-10 Eh/bohr |

When a shared branch exists, the speed gate uses its iteration-matched median. Otherwise the ordinary median is explicitly labeled unmatched and remains a timing observation rather than a parity claim.
<!-- END GENERATED PARITY TABLE -->

## Issue #41 384-AO direct parity

The final five-repeat, interleaved ABBA comparison uses direct SCF on both
engines and selects the shared one-iteration warm branch. VibeQC reaches
`2.234283 s` versus GPU4PySCF 1.8.1 at `2.133739 s`, a `1.047121x` ratio that
passes the issue's `<=1.05x` gate. The maximum paired differences are
`1.82e-11 Eh` in energy and `3.15e-08 Eh/bohr` in force.

A clean completion-audit replay from metadata-only commit `2335e71` leaves the
native implementation unchanged and independently passes at `2.236320 s`
versus `2.144024 s`, or `1.043048x`. Its
[`raw artifact`](rtx5090-2335e71-issue-41-completion-evidence.json.gz) publishes
all five ABBA samples per engine, per-replay iterations and final residuals,
the fixed engine-local warm-start policy, CUDA and host compiler versions, and
the post-measurement GPU clocks, power, temperature, and performance state.

| Result | Issue baseline | Final | Change |
| --- | ---: | ---: | ---: |
| VibeQC endpoint | 3.181492 s | 2.234283 s | -29.77% |
| VibeQC minus GPU4PySCF | 1.038310 s | 0.100545 s | -0.937765 s |
| 96-AO VibeQC guard | 0.149300 s | 0.149290 s | -0.0068% |
| 192-AO VibeQC guard | 0.630290 s | 0.612374 s | -2.84% |

The accepted batch promotes Fock schedules for `dppp`, `dpss`, `ppps`,
`dsps`, and `pppp`; it also retains the accepted multi-shell force schedules.
The [final component ledger](rtx5090-1b385af-issue-41-final-384ao-parity.json)
contains the endpoint, device-component attribution, shell-class work ledger,
and top kernels. Static PTXAS and cuobjdump maxima are recorded alongside the
production schedules in `production_shell_classes.json`.

## Current 192-AO batch-1 device profile

The clean current-head Nsight Systems capture isolates the
`vibeqc/warm/energy-plus-force` NVTX range. Profiling overhead raised the host
interval, so the capture is used for device attribution rather than endpoint
timing. The top three contributors account for 97.93% of recorded kernel time:

| Component | Kernel time | Share | Launches |
| --- | ---: | ---: | ---: |
| Two-electron force | 898.338 ms | 62.65% | 31 |
| Direct J/K and Fock transforms | 453.942 ms | 31.66% | 20 |
| One-electron force | 51.903 ms | 3.62% | 1 |

The complete classification, top individual kernels, register counts, and
local-memory observations are in the
[`7cab59c` component artifact](rtx5090-7cab59c-water-octamer-s4-warm-component-profile.json).

## Order-aware direct-Fock scheduling

Commit `10d2b6f` launches only the virtual AO subtiles reachable by each total
angular order: one for orders 0--3, three for order 4, six for order 5, and
eight above it. The generic order-5 force queue is also compacted separately
from the fused `dppp` AOT queue. On the 192-AO batch-1 component capture, the
direct-Fock launch domain through order 8 falls from 87.25 million to 15.47
million one-warp blocks. Summed direct-Fock kernel time falls from 1938.755 ms
to 1442.984 ms, a 25.6% reduction. Force kernels are essentially unchanged,
confirming that their persistent workers made empty queue claims cheap while
the fixed-capacity Fock grids paid materially for virtual blocks.

Final-density profiling still finds 9.87 million active-domain blocks inside
the 15.47-million fixed Graph domain at 192 AOs, leaving a 36.2% capacity tail
for a later persistent or device-indirect Fock scheduler. Low-order shell
classes also use far fewer than 32 AO-component lanes per warp, so packed
shell-class workers remain a larger follow-up opportunity than further queue
claim micro-tuning.

### Active high-order queue experiment

Issue #2 tested exact generic queues and bounded high-order workers against the
fixed-capacity fallback on the 192-AO batch-1 gate. Orders 6, 7, and 8 retained
only 379,680/64,800/5,504 active subtiles inside capacity grids of
916,480/204,800/24,704 blocks, so the candidate eliminated almost all rejected
or no-op claims without a host readback.

The tail was not a material device-time bottleneck. The best order-specific
grid-stride configuration changed direct-Fock plus two-electron-force time from
1380.963 ms to 1380.514 ms (0.03%) and the iteration-matched two-cycle endpoint
from 2559.929 ms to 2546.095 ms (0.54%). Static workers, per-subtile and
per-tile work stealing, and a device-dispatched exact grid were also rejected;
the latter cannot coexist with the device-launch SCF Graph. Production dispatch
therefore remains unchanged. Raw domains, five endpoint samples per mode, and
the Nsight component totals are retained in the
[`0ef0900` experiment artifact](rtx5090-0ef0900-issue-2-active-queue-experiment.json).

## 96-AO warm component profile

One CUDA-profiler-range capture per engine isolates a warm batch-1
energy-plus-force execution after the cold plan/object has already completed.
The exact acceptance workload and tolerances are unchanged.

The one-electron force subsequently moved from one scalar AO-pair worker to
one warp per AO pair with nuclear centers treated as point-charge auxiliary
tasks. Five same-binary captures reduce the component from 20.043 to 2.181 ms
at 96 AOs (`9.19x`) and from 55.676 to 6.384 ms at 192 AOs (`8.72x`). The
96-AO kernel is now below the 5 ms target. Same-binary endpoint medians improve
by `4.6%` and `2.4%`, and the full 96/192-AO batch-1/4 accuracy matrix passes.
The raw samples and resource usage are retained in the
[`e2c9d5c` cooperative one-electron artifact](rtx5090-e2c9d5c-issue-4-cooperative-one-electron-force.json).

| Component | VibeQC kernel time | GPU4PySCF kernel time | VibeQC minus GPU4PySCF |
| --- | ---: | ---: | ---: |
| Direct J/K | 487.953 ms | 501.613 ms | -13.659 ms |
| Two-electron force | 354.977 ms | 311.187 ms | +43.790 ms |
| Eigensolver | 31.257 ms | 5.823 ms | +25.435 ms |
| One-electron force | 22.065 ms | 2.519 ms | +19.546 ms |
| VibeQC one-electron values and Schwarz | 0.000 ms | n/a | n/a |

VibeQC records 56 kernel launches and a 1.523 s kernel span; GPU4PySCF records
4,419 launches and a 1.515 s kernel span. Launch count is therefore not the
primary explanation for the gap. Direct J/K kernel time remains comparable.
Order 2 now stores only one center's pair-coefficient gradients, evaluates
three full centers, and restores the fourth from translation. Its kernel falls
from 188 registers and 864 stack bytes to 169 registers and 624 stack bytes,
and from 88.488 ms to 65.231 ms. Three additional isolated captures bracket it
at 64.708--65.402 ms.

Orders 4--6 now generate each subset coefficient and its first-center
gradient in one matching traversal instead of materializing the full pair
expansion and revisiting every matching for three Cartesian derivatives.
Their resources fall from `215/226/255` registers and
`1472/2064/3376` stack bytes to `207/218/224` registers and
`880/992/1216` bytes. Five captures bracket order 4 at 54.125--55.164 ms,
order 5 at 47.453--47.572 ms, and order 6 at 28.988--29.164 ms. The clean
complete force pass reaches 354.977 ms, 2.7% below `2c0ee1a`.

The largest remaining isolated force gap is order 5 at 47.572 ms versus
26.380 ms. Order 1 follows at +17.900 ms, while orders 6--8 together cost
55.355 ms versus GPU4PySCF's 41.315 ms fallback. Outside the two-electron
force, eigensolver and one-electron-force gaps are +25.435 and +19.546 ms.
GPU4PySCF executes common classes through generated Rys `ip1` kernels with
cooperative workers and shared primitive-pair intermediates. The next primary
targets are therefore eigensolver, order-5 cooperative contraction,
one-electron force, and order 1 rather than direct-J/K tuning. See the
[`93f6eee` component artifact](rtx5090-93f6eee-water-tetramer-warm-component-profile.json)
for the full per-order breakdown and capture metadata. Its VibeQC values come
from clean `93f6eee`; the unchanged GPU4PySCF values come from the matching
clean 1.8.1 capture previously published with `c28b1e9`.

The closed order-zero/one primitive derivative now evaluates only three
independent Gaussian centers and reconstructs the fourth from translational
invariance. Order one falls from 222 to 176 registers at the same 208-byte
stack footprint; order zero falls from 194 to 192 registers. Five
two-iteration captures span 52.835--53.849 ms for order one and
28.720--29.430 ms for order zero. The clean complete force pass reaches
353.017 ms. Formal clean endpoint runs pass both accuracy limits but still
miss parity at `0.917x` for batch 1 and `0.913x` for batch 4; the latter has a
3/3/2/2 final SCF-iteration split and is not an iteration-matched speed
comparison. See the
[`962f0bd` component artifact](rtx5090-962f0bd-water-tetramer-warm-component-profile.json)
for resource usage, repeated component samples, and raw endpoint timings.

Commit `32af069` replaces the realistic-size cyclic Jacobi path with FP64
`cusolverDnXsyevBatched`. Device and host workspaces are fixed during setup,
the device arena is also bound as the cuBLAS workspace, and the provider stays
inside the device-launch/tail-launch SCF Graph. The superseded cyclic kernel
was removed. A standalone Graph probe verified computed eigenvalues and a
successful device-tail relaunch at all four acceptance sizes:

| AO count | Batch | Xsyev Graph time | Device workspace | Host workspace |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 1 | 2.744 ms | 1,335,960 B | 0 B |
| 96 | 4 | 2.513 ms | 5,341,920 B | 0 B |
| 192 | 1 | 4.170 ms | 2,589,336 B | 0 B |
| 192 | 4 | 5.316 ms | 10,355,424 B | 0 B |

On the production 96-AO batch-1 capture, cuSOLVER provider kernels sum to
2.612 ms, down from the previous VibeQC cyclic kernel's 31.226 ms and below the
matching GPU4PySCF eigensolver's 5.823 ms. The eigensolver gap is therefore
closed. The formal end-to-end matrix still misses the 96-AO parity gate:

| AO count | Batch | VibeQC warm | GPU4PySCF warm | Speedup | Max dE | Max dF | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 96 | 1 | 1397.063 ms | 1351.642 ms | 0.967x | 1.76e-12 Eh | 2.01e-12 Eh/bohr | accuracy pass, speed fail |
| 96 | 4 | 5803.771 ms | 5421.947 ms | 0.934x | 3.47e-12 Eh | 2.82e-12 Eh/bohr | accuracy pass, speed fail |
| 192 | 1 | 13475.169 ms | 2218.889 ms | 0.165x | 1.93e-12 Eh | 5.30e-11 Eh/bohr | accuracy pass; speed deferred |
| 192 | 4 | 66719.807 ms | 7763.699 ms | 0.116x | 8.87e-12 Eh | 2.36e-10 Eh/bohr | accuracy pass; speed deferred |

VibeQC-only repeated samples give 1.397 s at batch 1 (seven repeats) and
5.605 s at batch 4 (five repeats). Remaining 96-AO work is now dominated by
the two-electron and one-electron force paths rather than diagonalization.
The concise raw summary is
[`rtx5090-32af069-xsyev-provider-gates.json`](rtx5090-32af069-xsyev-provider-gates.json).

A separate 192-AO batch-1 capture explains the large-size endpoint. Its
2-iteration warm execution takes 11.320 s: the device-tail SCF Graph occupies
4.179 s, the two post-SCF direct-J/K rebuilds sum to 4.045 s, and the
two-electron force costs 2.976 s. One-electron force is 53.6 ms and Xsyev is
only 3.90 ms. Relative to the 96-AO capture, visible direct J/K and
two-electron force grow by 8.25x and 8.43x respectively when AO count doubles.
The formal 192-AO batch-4 point is additionally branch-sensitive: its systems
take 8/3/4/2 iterations, versus 3 iterations at batch 1. This is why complete
DF J/K remains the prerequisite for activating the 192-AO speed gate.

## Current exact shell-class results

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup | Max energy error | Max force error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`sdf18-direct`](rtx5090-8300dff-sdf18-direct-b16.json) | 16 | 67.709 ms | 2499.369 ms | 36.91x | 6.35e-14 Eh | 4.87e-14 Eh/bohr |
| [`water-def2-svp`](rtx5090-8300dff-water-def2-svp-b8.json) | 8 | 1202.903 ms | 7300.320 ms | 6.07x | 1.72e-12 Eh | 5.29e-13 Eh/bohr |
| [`water-def2-svp-spherical`](rtx5090-320ead9-water-def2-svp-spherical-b8.json) | 8 | 2313.694 ms | 7331.882 ms | 3.17x | 1.78e-12 Eh | 4.24e-13 Eh/bohr |
| [`water-def2-tzvp`](rtx5090-e303ca4-water-def2-tzvp-b4.json) | 4 | 2069.985 ms | 12084.960 ms | 5.84x | 1.21e-12 Eh | 9.24e-13 Eh/bohr |
| [`water-def2-tzvp-spherical`](rtx5090-1575a46-water-def2-tzvp-spherical-b4.json) | 4 | 911.532 ms | 12099.769 ms | 13.27x | 1.01e-12 Eh | 8.81e-13 Eh/bohr |
| [`oh-def2-svp-uhf`](rtx5090-6d3b9ec-oh-def2-svp-uhf-b8.json) | 8 | 571.419 ms | 7244.466 ms | 12.68x | 1.24e-12 Eh | 2.11e-13 Eh/bohr |
| [`oh-def2-svp-spherical-uhf`](rtx5090-f44fdf7-oh-def2-svp-spherical-uhf-b8.json) | 8 | 1369.543 ms | 7304.363 ms | 5.33x | 1.09e-12 Eh | 4.13e-11 Eh/bohr |

The RHF artifacts were recorded from clean commit
`8300dff71090c8ef705532f964c58f14a7e4b0cb`; the named-basis UHF artifact was
recorded after adding its workload at clean commit
`6d3b9eccd812421098d73c80ca704d13dbbd4884`. The real-spherical artifact was
recorded from clean commit
`320ead906eb0b0e3335aa1b9e2893f066dd02eee`. The real-spherical UHF artifact
was recorded after the open-shell cold-guess fix at clean commit
`f44fdf7d6d84e92ef7405e09643a69f78c627e52`. The current 43-AO def2-TZVP
artifact was recorded after the closed order-4 recurrence at clean commit
`1575a4693821a0c41f5f52b1aabeb4ab81c2329c`. All were measured on 2026-08-24.
The matching Cartesian def2-TZVP artifact was recorded from clean commit
`e303ca4aae9930dafd9f52bde813a030953a09cc`.
They establish performance only for these exact homogeneous batch workloads;
they are not a claim of broad VibeQC leadership.

## Prior closed order-3 baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-89d9e90-water-def2-tzvp-spherical-b4.json) | 4 | 963.050 ms | 12123.476 ms | 12.59x |

The clean `89d9e902c77141f8a8ff2dd0c1357c6202ef1c57` baseline used closed
recurrences through total order three but retained generic order-4 Hermite and
Coulomb workspaces. Keeping it beside the closed order-4 artifact makes the
5.3% VibeQC warm-time reduction independently auditable.

## Prior closed order-2 baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-1041d86-water-def2-tzvp-spherical-b4.json) | 4 | 1027.326 ms | 12158.679 ms | 11.84x |

The clean `1041d865c0f995214baec917f8f3c725a25ac903` baseline used closed
recurrences through total order two but retained generic order-3 Hermite and
Coulomb workspaces. Keeping it beside the closed order-3 artifact makes the
6.3% VibeQC warm-time reduction independently auditable.

## Prior closed order-1 baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-f260de0-water-def2-tzvp-spherical-b4.json) | 4 | 1090.931 ms | 12137.277 ms | 11.13x |

The clean `f260de081a009f391537f6697b672aa9e98b6a87` baseline used the closed
`(p s | s s)` recurrence but retained generic total-order-2 Hermite and
Coulomb workspaces. Keeping it beside the closed order-2 artifact makes the
5.8% VibeQC warm-time reduction independently auditable.

## Prior generic order-1 baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-f644916-water-def2-tzvp-spherical-b4.json) | 4 | 1137.845 ms | 12106.988 ms | 10.64x |

The clean `f644916918a946e24f869145244db16296d54628` baseline used the generic
Hermite coefficient arrays for `(p s | s s)`. Keeping it beside the closed
order-1 artifact makes the 4.1% VibeQC warm-time reduction independently
auditable.

## Prior 256-thread direct-tile baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-b4a13fa-water-def2-tzvp-spherical-b4.json) | 4 | 1561.725 ms | 12136.266 ms | 7.77x |

The clean `b4a13fab29828429a92f224c1fe3ec98ddf27677` baseline launched one
256-thread block per compact descriptor. Keeping it beside the virtual
one-warp artifact makes the 27.1% VibeQC warm-time reduction independently
auditable.

## Prior sparse spherical contraction baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-a057e82-water-def2-tzvp-spherical-b4.json) | 4 | 4303.961 ms | 12124.321 ms | 2.82x |

The clean `a057e82af019912818e26f91d0dfba1d9861e316` baseline contracted sparse
real-spherical expansion terms inside every direct quartet. Keeping it beside
the `b4a13fa` Cartesian-source artifact makes the 63.7% VibeQC warm-time reduction
independently auditable.

## Prior spherical force baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`water-def2-tzvp-spherical`](rtx5090-40cef2f-water-def2-tzvp-spherical-b4.json) | 4 | 5644.454 ms | 12095.489 ms | 2.14x |

The clean `40cef2f1f06d812b401993e1da2f3dceb8b3167a` baseline used one scalar
forward recurrence per Cartesian axis. Keeping it alongside the `a057e82`
artifact makes the 23.8% three-component force-propagation reduction
independently auditable.

## Prior angular-order baseline

| Artifact | Batch | VibeQC warm median | GPU4PySCF warm median | Scoped speedup |
| --- | ---: | ---: | ---: | ---: |
| [`sdf18-direct`](rtx5090-b042488-sdf18-direct-b16.json) | 16 | 78.346 ms | 2503.287 ms | 31.95x |
| [`water-def2-svp`](rtx5090-b042488-water-def2-svp-b8.json) | 8 | 1536.982 ms | 7340.873 ms | 4.78x |

The baseline artifacts came from clean commit
`b04248846e1d5a4eafb481121cfca6b6160bd10f`. Keeping both generations makes
the exact shell-class improvement auditable from raw samples.

Reproduce them from the repository root after building the CUDA library:

```bash
export PATH=/group/software/cuda-12.9.1/bin:$PATH
export LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64:/group/software/cuda-12.9.1/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export CUPY_CACHE_DIR=/tmp/cupy-sm120-$SLURM_JOB_ID
export PYTHONPATH=$PWD/python
export VIBEQC_LIBRARY=$PWD/build/libvibeqc.so.0.1.0

uv run --isolated \
  --with cupy-cuda12x==14.2.0 \
  --with gpu4pyscf-cuda12x==1.8.1 \
  --with pyscf==2.14.0 \
  python benchmarks/compare_gpu4pyscf_batch.py \
  --case sdf18-direct --batch 16 --repeats 5 \
  --minimum-speedup 30 \
  --maximum-energy-error 3e-12 \
  --maximum-force-error 3e-12 \
  --output result.json
```

Use `--case water-def2-svp --batch 8` or
`--case oh-def2-svp-uhf --batch 8` for the named-basis workloads, with
conservative minimum speedups of 5x and 10x respectively. The standard pure
basis workload uses `--case water-def2-svp-spherical --batch 8`, a 2.5x
minimum-speedup gate, and a `3e-11 Eh/bohr` force gate to cover parallel
reduction-order variation. Its UHF counterpart uses
`--case oh-def2-svp-spherical-uhf --batch 8`, a 4x gate, and a
`3e-9 Eh/bohr` force gate that covers the arbitrary orientation of the
degenerate pi hole; the recorded maximum error is `4.13e-11 Eh/bohr`. The
larger pure workload uses `--case water-def2-tzvp-spherical --batch 4`, a 10x
gate, and `3e-12`/`3e-11` energy/force gates. Its Cartesian counterpart uses
`--case water-def2-tzvp --batch 4` and a 5x minimum-speedup gate. The harness
records all gate thresholds and failures in the JSON before exiting with
status 2 on a failed gate. On a Slurm cluster, run the command inside an
allocation that owns exactly one GPU.

The [issue #169 external basis contracts](external-basis-169/README.md) archive
offline data provenance, independent overlap/kinetic and HF gates, supported
synthetic Fe ions, explicit high-l/ECP rejection, and CPU/CUDA prepared endpoints.

The [fixed-amplitude GPU RCCSD record](rccsd-149-a/README.md) preserves
#149 A validation and frozen sources in a verified lossless archive.
