# Transition1x ωB97X measure protocol draft

## Measure design

Follow the sampling, timing and statistics in [PROTOCOL.md](PROTOCOL.md)
and the job layout in [the ωB97M-V re-measurement](PROTOCOL-remeasure-draft.md).
Each level uses the same 60 held-out reaction streams and 20 production
configurations per stream, for 1,200 attempts per arm. The four arms are
GenerativeQC DF, GPU4PySCF DF, GenerativeQC Direct and GPU4PySCF Direct.
The method is restricted ωB97X with spherical 6-31G(d), the pinned
def2-universal-JKFIT auxiliary for DF, analytic forces with grid response
and the engines' default SCF stopping criteria. XC level 3 is primary and
level 5 is the pre-specified second condition. ωB97X has no VV10 term or
nonlocal grid.

Use one dedicated H100 per level. Each measure stream and arm gets a fresh
process, empty kernel caches, one math thread and an uncounted warm-up.
Rotate the arm order by stream. Time each production energy-and-force
endpoint and retain whole-process time, including setup. Both levels
include the short-tune start-up pair (`startup-empty` and
`startup-warm`). L3 also includes `threads-1` and `threads-8` on the
short tune streams. Use the warm-cache start-up and one-time compilation
terms for the dataset GPU-hours projection.

Estimate configuration-weighted, QC-passed steady labels per H100 hour
and report the paired percentile intervals from the frozen
within-bin stream bootstrap. At each level, if the 95% throughput-ratio
interval for either J/K treatment has relative width above 25%
(`(upper − lower) / estimate`), run the entire pre-specified extension
block with the same settings and combine all 108 streams. Apply the
criterion to interval width alone. An extension would need its own
paid-Job approval.

## Pinned build and source drift

Both levels use revision `589b5c13e5328cdb108712a7b17f0d97cde2325e`
(tag `589b5c1`), the build on which the
[goal-round tune and freeze](RESULTS-wb97x-589b5c1.md) completed.

| Artifact | SHA-256 or identity |
| --- | --- |
| Pinned source archive | `d5ff9cc082fb96e0ab009195e60184c17741ddfe4a589000954f98d0e48d9984` |
| Native library SHA-256 | `b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0` |
| Native source identity | `1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4` |

Each Job verifies the shared library SHA-256 and both configured
identities against the build receipt before timing. The reference is the
unchanged GPU4PySCF 1.9.3 `g4p-latest-20261202/site`. The ωB97X and
ωB97M-V results come from two differently configured builds. The ωB97X
build includes the `libxc_262154_rks` native stationary profile and the
`WB97X` automatic XC catalog alongside the two legacy stationary profiles.
The `bb066df` ωB97M-V build has the two legacy profiles and no automatic
XC catalog.

At the preparation fetch, `origin/master` was
`bf3c888e0065b8f6a122b620b6a44c890830ebe3` (2026-12-04T07:05:47Z).
The following drift was **read from source, not measured**. The full Git
path inventory is in `R/build-589b5c1/measure-prep/drift.txt`.

| Commit | Files relevant to the ωB97X paths and scope of the change |
| --- | --- |
| `a6521726e` (#3518) | Shared `src/integrals/s_integrals.cpp` and `cmake/GenerativeQCGeneratedSources.cmake` acquire X2C and post-HF/F12 work. The additions operate on those endpoints. |
| `d384d4881` (#3523) | `src/scf/cuda/direct_jk.cpp`, `direct_coulomb.cpp`, the new `direct_rys_values` and `direct_rys_derivatives` files and `direct_rys_tables.cuh`, and `cmake/GenerativeQCCuda.cmake` add a through-f Rys Direct engine and fused range-separated J/K. WB97X Direct and the DF exact-LR fallback share Direct machinery. `src/dft/cuda_ks.cpp` changes a VV10 seed condition, and `python/generativeqc_compiler/integral/one_electron_derivatives_cuda.py` and `method/stationary_composite_resources.py` also change. The realized route and cost on the Transition1x workload are unmeasured. |
| `b8fbb539e` (#3524) | `python/generativeqc_compiler/tensor/native_dynamic*.py` and `cmake/GenerativeQCGeneratedSources.cmake` add precision-placement contracts with DF-CC consumers. No ωB97X J/K owner file changes in this commit. |
| `4feb97f6e` (#3519) | Shared `src/molecule/basis.{cpp,hpp}` and `src/integrals/s_integrals.{cpp,hpp}` change around F12 and relativistic integral work. |
| `4cb1a9bea` (#3525) | `python/generativeqc_compiler/xc/libxc_bulk_capabilities.py`, `common/paths.py`, `common/provenance.py`, `method/stationary_native_cuda.py` and `tools/generate_native_stationary_cuda.py` change source and capability caching or generation. These can affect initialization and packaging for the Libxc-backed DF and Direct paths. |
| `c9a304ae7` (#3526) | `.github/workflows/ci.yml`, CI tests and the CLI cache snapshot helper change build and CI scheduling. |
| `bf3c888e0` (#3527) | `.github/workflows/wheels.yml`, `python/ci/prepare-wheel-build.sh` and Python shard selection change CI and wheel packaging. The campaign uses the pinned staged library. |

## Frozen gates and engine-agreement caps

G1 requires converged SCF. G2 requires finite energy and forces. G3 bounds
the largest absolute component of the summed force. G4 bounds the largest
absolute component of the net torque about the geometry centroid. G3 is
fixed at `1e-8 Eh/Bohr`. G4 doubles the largest tune value at that level
and rounds up to one significant digit. The same doubling and rounding
rule produces each engine-agreement cap from the largest paired tune
difference within its J/K treatment.

| XC level | G3 (Eh/Bohr) | G4 (Eh) | DF caps (Eh / Eh/Bohr) | Direct caps (Eh / Eh/Bohr) |
| --- | ---: | ---: | --- | --- |
| L3 | 1e-8 | 2e-3 | 4e-8 / 5e-5 | 5e-9 / 5e-5 |
| L5 | 1e-8 | 4e-4 | 4e-8 / 5e-5 | 5e-9 / 5e-5 |

The freeze files are under `R/work-wb97x-589b5c1/stream`. The SHA-256
manifest is `R/analysis/retune-wb97x-589b5c1/frozen-sha256.txt`.

| File | SHA-256 |
| --- | --- |
| `gates-measure-wb97x-l3-589b5c1.json` | `929bd003006f423329af6867fc9c2ab904b5916371cae29f504f057fd8f16e96` |
| `caps-measure-wb97x-l3-589b5c1.json` | `4e9c79f1f61c730e3dc83be51bc0c4a786eb5de750e2034b7100faf6a9df1bbd` |
| `gates-measure-wb97x-l5-589b5c1.json` | `41a633f8977fbac500789476b390dbea64ed266e911c8757cdf2decb5a27297d` |
| `caps-measure-wb97x-l5-589b5c1.json` | `25eb21cde18b2d108132bb845d9128eee4aa1a9a81350c50f18601b098fc0dde` |

## Failures, route accounting and labels

Keep refusals, non-returns and unconverged or QC-failed structures in
the attempted-label denominators with their elapsed time. A force
refusal fails the endpoint even if energy was available. Report the
sampled → returned → converged → QC-passed chain and failure IDs.
There is no recomputation of failed timed attempts. Report
engine-agreement cap exceedances by ID independently of QC.

After both Jobs, run an untimed replay of the returned GQC DF endpoints
on the same build and settings. The frozen timed worker does not expose
the native long-range route. Read it from the replay's KS diagnostic,
join by level, stream, structure ID and role, and check energy and forces
against the timed records. Report exact LR counts and IDs for production
separately from warm-up and repeat-first calls. Report replay failures or
unclassified IDs explicitly. Keep the timed records and denominators
intact. Failed timed endpoints keep their original failure records.

Use the published Transition1x ωB97X/6-31G(d) labels. For QC-passed
structures, use the same CODATA 2014 conversions and stream-centered
statistics as the tune analysis. Report each reaction's mean
label-minus-computed energy offset, offset-removed energy RMS and max,
and Cartesian force-component RMS and max. Use matched IDs for
engine-to-engine comparisons within each treatment and Direct-to-DF
comparisons within each engine. Retain the paired coverage, per-stream
offsets and pooled RMS and maxima.

## Isolation

While the measure Jobs are timing, no session of this project runs builds
or other GPU jobs on the platform, and none does bulk shared-disk I/O.
Poll only small status and exit receipts. Record other project qz
activity during the window and include any overlap in the results.
Start route replay, bulk result transfer and CPU analysis after both
timed Jobs finish.

## Reporting and pre-launch commitments (added 2026-12-04 after peer check)

1. **Report everything.** This is the first ωB97X measurement on the measure block. Both J/K treatments, both grid levels, all four ratios with their intervals and all chains are reported under the registered estimator, whatever the values. Level 3 is the primary condition. The tune-block PASS of goal round 1 was the condition for starting this measurement. It is not a prediction of the measure-block result. If a measure-block ratio has a 95% lower bound at or below 1, that is reported as it is. Any later optimization followed by a re-measurement of the same block keeps this round, and the README names the later run as a second measurement. Whether to re-measure is the user's decision.
2. **Caps.** The DF energy cap of 4e-8 Eh comes from the one exact-LR tune structure (`t1x:C6H12O/rxn5941:1941`, engine difference 1.687e-8 Eh). The candidate cap from the 274 fitted pairs of the baseline round, which could not be frozen, was 3e-8 Eh. Both values are reported.
3. **Binary identity.** Before timing starts, each Job checks that three sources agree on the library SHA-256 (`b70a24a6…`) and the native source identity (`1bf369e6…`): the shared build copy, the campaign config and the build receipt. On a mismatch the Job does not time.
4. **GPU4PySCF.** PyPI (`gpu4pyscf-cuda12x`) was checked on the submission day. If it lists a release newer than 1.9.3, that is recorded, and the measurement still uses 1.9.3, because the gates and caps were frozen on it. The day-of-submission check is recorded in the pre-launch record.
5. **Acceptance C tests.** `tests/python/test_wb97x_df_cuda_forces.py` and `tests/python/test_libxc_range_cuda.py` at `589b5c13e` are byte-identical to `7f27810b9`. Their SHA-256 values begin `fc72408e` and `18dafc5d`.
6. **Quiet period.** While the two Jobs run, no session of this project runs builds, GPU jobs or bulk shared-disk I/O on the platform. The pilot session tells the paper session and the HORM session when the Jobs actually start and when they end. Activity by the user's own Codex sessions and by njzjz-bot is not known and is described as unknown.
7. **Extension and replay.** If the extension rule triggers, it is reported first and nothing is submitted. The post-hoc route replay is untimed, and its card-hours are reported.

**Drift that touches the measured paths (decision, 2026-12-04).** `d384d4881` (#3523) merged after `589b5c1`. It adds a through-f Rys Direct engine and fused range-separated J/K, and it touches the ωB97X Direct path and the DF exact-LR fallback. The measure block stays pinned to `589b5c1` and is not rebuilt. Goal round 1 and the freeze ran on that binary, and switching builds would require a new goal round. The README states that master changed the Direct range-separated engine after this measurement, that the change was not measured on a newer build, and that the results describe `589b5c1` only. The head is fetched again at submission and recorded. Later merges do not stop the measurement unless they are correctness fixes on these two paths.

**Freeze record.** This commit holds the four frozen gate and cap files (`stream/{gates,caps}-measure-wb97x-l{3,5}-589b5c1.json`) and `build-589b5c1/`: the campaign config (SHA-256 `9cf39447…`), the build receipt, the acceptance receipt, `frozen-sha256.txt` and the work-script `SHA256SUMS`. All of them are committed before any measure-block data exists. Each Job also has a wall-time limit of 12 h (`--max-time 12`).

### Stage-2 final native route readback

The following applies to the stage-2 final run. The replay procedure
above describes the first measurement on `589b5c1`.

For each printed arm and grid, report the configuration counts for #3577
geometry-only Direct erf recomputation and #3575 retained exact DF erf
correction, and the corresponding incumbent selections. Also report
packed-single separately for the full-range and erf value owners, including
which packed owners were selected by the compact rule A. Report B's executed
capacity-sized panel, and C's executed 8,192-point SCF tile, matched force
tile and indexed Vxc. List below-8,192 descents among eligible fitted calls
separately from ordinary ineligible calls. Report missing selections and
non-returns separately from observed non-engagement.

Use the original untraced worker `records.jsonl` and check the worker and
library digests against the final build receipt. CUDA trace and DF progress
trace destinations stay unset. The final run visits the block once.
The native compact-workload gate separates calls outside the shared
envelope from in-envelope declines in the A, B and C counts. The indexed-Vxc
counts come from actual physical XC builds. The worker
also records provisional occupied-XC builds and fixed-density warm rebase
builds, which reuse XC. The matched force count comes from the executed
stationary force tile. Per-owner counts use the published value owner
after route selection. The report groups by printed method, arm and grid,
checks production ID coverage against the final run ledger, and marks
the native counters inapplicable to GPU4PySCF.

The stated basis bounds put four-atom structures at no more than 56 AOs
and structures with at least 21 atoms at no fewer than 126 AOs. Both fall
outside the applicability limits. Counts come from the original worker
records. Measure and extension shapes remain unopened before their runs.

[Worker readback](stream/ks_execution_readback.py) ·
[Report](stage2/round2/notebook-prep/final-route-report.py)
