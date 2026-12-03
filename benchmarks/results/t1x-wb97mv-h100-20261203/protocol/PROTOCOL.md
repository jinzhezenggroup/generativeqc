# Transition1x DFT label-production pilot: measurement protocol

Status: frozen for the ωB97M-V/6-31G(d) measure block on 2026-12-02, before
any measure process started (see "Formal measurement: ωB97M-V" at the end,
which takes precedence over earlier sections where they differ). Sections
written for ωB97X stay as the record of the tune-block work and apply
unchanged if ωB97X is run later with the same scripts.

## Question

How closely do GenerativeQC and GPU4PySCF 1.9.0 agree with each other and with
the published Transition1x labels at ωB97X/6-31G(d), and how many
quality-controlled energy-and-force labels does each produce per H100 hour?

## Data

- Schreiner, Bhowmik, Vegge, Busk and Winther, *Sci. Data* 9, 779 (2022),
  DOI `10.1038/s41597-022-01870-w`; figshare `10.6084/m9.figshare.19614657.v4`,
  file `Transition1x.h5`, 6,623,929,000 bytes, MD5
  `faab0413cf6b042b6d50e6272dea9a8c` (equal to the figshare record), SHA-256
  `6a20f8a3f49c50d462270d10d4c44ca102e788072e2096a91d70b5a0f598b629`.
  The figshare API lists the data licence as MIT.
- Label provenance: ORCA 5.0.2 driven by ASE 3.22.1 (paper, Code
  availability). The author script `scripts/neb.py` passes
  `orcasimpleinput="wB97X 6-31G(d)"` and no block input, so ASE 3.22.1 writes
  `! engrad wB97X 6-31G(d)` and `%scf maxiter 200 end`. ASE stores
  `E_h * Hartree` in eV and `-gradient * Hartree / Bohr` in eV/Å with its
  CODATA 2014 constants. The analyses convert labels back with those factors.
- ORCA 5.0 switches RIJCOSX on by default for hybrid functionals (FACCTS ORCA
  5.0 tutorial). The auxiliary basis ORCA picks for a Pople basis, its default
  grid, the SCF thresholds of an `engrad` job and the definition behind the
  `wB97X` keyword were not confirmed from a primary source, and ORCA was not
  run in this pilot.
- `prep/inventory.py` found 10,073 reactions, 9,624,594 configurations, 171
  formulas, float64 arrays, all finite, 4 to 23 atoms. Every reaction has
  `n = 10 + 8k` configurations (106 to 6,794, median 562): the first saved
  NEB iteration holds ten images and each later one the eight interior images.

## Label reproduction on the tune block

GPU4PySCF 1.9.0, ωB97X (Libxc 464), `conv_tol = 1e-10`, 95 tune structures
(reactant, product, transition state and five sampled configurations of each
of the 12 tune reactions), all converged. Differences are label minus
computed (`protocol/protocol_g4p.py`, `protocol/protocol_analyze.py`,
`protocol/records-v1/`).

| Variant | Energy offset per reaction (Eh) | Offset-removed energy, RMS / max (Eh) | Forces, RMS / max (Eh/Bohr) |
| --- | --- | --- | --- |
| Spherical d, exact J/K, level 3 | −3.2e-4 to −1.8e-4 | 3.2e-5 / 1.05e-4 | 7.9e-5 / 4.0e-4 |
| Spherical d, fitted J/K (def2-universal-JKFIT), level 3 | −2.7e-4 to −1.2e-4 | 2.9e-5 / 1.03e-4 | 7.5e-5 / 4.0e-4 |
| Cartesian d, exact J/K, level 3 | +3.0e-3 to +5.8e-3 | 2.3e-4 / 9.3e-4 | 1.8e-4 / 1.7e-3 |
| Spherical d, exact J/K, level 5 | −3.2e-4 to −1.9e-4 | 3.6e-5 / 9.1e-5 | 8.9e-5 / 6.5e-4 |

- The labels were computed with spherical d functions.
- Exact and fitted J/K are equally close to the labels and differ from each
  other by 6.4e-6 Eh (offset-removed RMS) and 1.3e-5 Eh/Bohr (RMS). Deviation
  from the labels cannot choose between the two arms.
- PySCF's built-in 6-31G* gives the same results as the BSE snapshot to
  1.6e-8 Eh (offset-removed) and 1.5e-7 Eh/Bohr.
- Fitted J with exact K: the `density_fit(only_dfj=True)` path of GPU4PySCF
  1.9.0 raised `AttributeError: 'Mole' object has no attribute 'shape'` on
  all 95 structures. It is not used as evidence and was not pursued.
- The remaining deviation, about 3e-5 Eh and 8e-5 Eh/Bohr RMS, is 19 and 6.5
  times the rMD17 values. The label protocol (RIJCOSX and ORCA's default
  grids) is not reproduced by either engine, so the paper states the
  deviation instead of "at the dataset's published level".

## Streams and sample (`prep/sample.py`, manifest schema 3)

- One stream is one reaction: a fixed atom list, configurations in the order
  of the published array.
- Bins by atom count: 4–9, 10–11, 12–13, 14–15, 16–17, 18–23.
- Measure block: 60 streams, allocated to bins in proportion to their
  published configurations with at least four per bin (5, 9, 13, 15, 11, 7).
  Reactions are drawn with probability proportional to their number of
  configurations (randomly ordered systematic sampling). Within a reaction, 20
  configurations are drawn by systematic sampling over the published order.
  Every published configuration of a bin therefore has the same inclusion
  probability. 1,200 configurations in total.
- Tune block: 12 streams (two per bin) drawn the same way from the remaining
  reactions, plus the reactant, product and stored transition state of each.
  It sets gates and reproduces the protocol. It is not used for estimates.
- Extension block: 48 streams (eight per bin), reserved.
- Blocks are disjoint by reaction. Seed 20261201.
- Every stream names its relaxed reactant as a warm-up structure.

## Engines and arms

Both engines receive the same Bohr coordinates, the same BSE 6-31G(d) snapshot
in the spherical representation, Treutler/Becke grids of the same level,
analytic forces with grid response, one math thread, a fresh process and
empty kernel caches per stream.

| Arm | Coulomb and exchange | GenerativeQC | GPU4PySCF 1.9.0 |
| --- | --- | --- | --- |
| Direct | exact J and K | `density_fitting="none"` | no `density_fit` |
| DF | fitted J and K, def2-universal-JKFIT snapshot | `density_fitting="cuda"` | `density_fit(auxbasis=...)` |

The two arms are reported in full and side by side. A throughput statement in
the paper either holds in both arms or names the arm it is limited to.

In the Direct arm GPU4PySCF 1.9.0 spends 7 to 10 s per structure from 8 to 19
atoms. Phase timers and cProfile on an 8-atom and a 19-atom tune structure,
with the GPU to itself, put that time in the exact-exchange build
(`gpu4pyscf/scf/jk.py`, `get_k`): 0.47 to 0.50 s per build for both sizes
and for B3LYP and ωB97X, against 0.02 to 0.04 s for each Coulomb build and
XC integration (`protocol/g4p_direct_profile.py`,
`tune/quick6/g4p-direct-profile-*.json`). Eight math threads do not change
it. A Direct ratio is quoted with this sentence.

Reference program release. The tune work used GPU4PySCF 1.9.0 (PySCF 2.14.0,
CuPy 13.4.1; `build-1cb7b7b16/reference-sites.json`). PyPI carried 1.9.3 on
2026-12-01. With only the `gpu4pyscf` package exchanged (same CuPy, PySCF and
`gpu4pyscf-libxc` 0.8.1), 1.9.3 against 1.9.0 on four tune streams (88
structures, default thresholds, level 3) changed the mean seconds per
structure by +0.6% (DF) and +1.1% (Direct) for ωB97X in back-to-back runs,
with the same cycle counts, energies equal to 2e-12 Eh and forces to
5e-8 Eh/Bohr (`tune/quick7/`). For B3LYP the 1.9.0 streams are from an
earlier chain and the changes, −3.6% and +1.0%, are within run-to-run
variation. The release notes of 1.9.1 to 1.9.3 list no change to the
exact-exchange build. **Open**: the measure block uses the latest GPU4PySCF
release on PyPI on the day it starts, installed fresh with its resolved
dependencies (a fresh install on 2026-12-01 takes `gpu4pyscf-libxc` 0.9.0,
which was not tested here). That stack gets its own tune pass, timing and
label deviation, before the scripts are frozen, and this file records the
versions.

Grid level: level 3 is the primary condition and level 5 a second condition
fixed in advance. Both are run in full on the measure block with the same
arms, and the throughput ratios and the differences between the engines are
reported side by side. The choice uses two criteria that do not involve
speed, evaluated with GPU4PySCF 1.9.0 ωB97X, exact J/K, `conv_tol = 1e-10`,
on 95 tune structures (`protocol/records-v1/g4p-all-analysis.json`):

| | Level 3 | Level 5 |
| --- | --- | --- |
| Offset-removed energy deviation from labels, RMS / max (Eh) | 3.2e-5 / 1.05e-4 | 3.6e-5 / 9.1e-5 |
| Force deviation from labels, RMS / max (Eh/Bohr) | 7.9e-5 / 4.0e-4 | 8.9e-5 / 6.5e-4 |
| Net torque, median / 99th percentile / max (Eh) | 3.1e-4 / 8.8e-4 / 9.5e-4 | 2.0e-5 / 1.1e-4 / 1.7e-4 |

The two levels differ from each other by 4.1e-5 Eh/Bohr RMS and 5.5e-4
maximum in the forces. The criteria point in opposite directions: level 3 is
no farther from the published labels than level 5, and level 5 is closer to
rotational invariance. Reproducing the dataset takes precedence, so level 3
is primary. Each level has its own gates, set from its own net-torque
distribution and frozen together before the first measure process.

Stopping thresholds: both engines run at their defaults, which are nominally
the same rule. GenerativeQC Standard stops at |ΔE| < 1e-9 and
‖2 C_virᵀ F C_occ‖_F < √1e-9 for the qualified CUDA RKS models
(`src/dft/ks_stopping_policy.hpp`, `docs/user/application_precision.md`);
GPU4PySCF uses `conv_tol = 1e-9` and `conv_tol_grad = √conv_tol`, and its
largest final orbital-gradient norm on the tune structures was 3.1e-5.
Iteration counts are not compared: a GenerativeQC ωB97M-V count of 21 was 17
provisional Fock builds with a frozen VV10 potential and 4 full builds.

The achieved convergence was measured on the DF arm, 95 tune structures, as
the distance from a tight GPU4PySCF reference (`conv_tol = 1e-12`,
`conv_tol_grad = 1e-8`), and the two programs were compared with both tight
(GenerativeQC `energy_tolerance = 1e-12`, `density_tolerance = 1e-10`)
(`stream/residual_analyze.py`, `tune/quick4/`, `tune/quick5/`):

| Functional | Arm against the tight reference | Energy, max (Eh) | Force component, max / RMS (Eh/Bohr) |
| --- | --- | --- | --- |
| B3LYP | GPU4PySCF default | 2.7e-10 | 4.5e-6 / 4.6e-7 |
| B3LYP | GenerativeQC default | 1.3e-10 | 4.9e-6 / 5.6e-7 |
| B3LYP | GenerativeQC tight | 4.1e-11 | 1.7e-8 / 1.1e-9 |
| ωB97M-V | GPU4PySCF default | 1.5e-9 | 1.6e-5 / 7.9e-7 |
| ωB97M-V | GenerativeQC default | 1.0e-8 | 1.5e-5 / 1.2e-6 |
| ωB97M-V | GenerativeQC tight | 1.0e-8 | 5.0e-8 / 7.0e-9 |
| ωB97X | GPU4PySCF default | 1.2e-9 | 1.1e-5 / 7.1e-7 |

At the defaults the two programs sit at the same distance from the reference
in the forces. The ωB97M-V DF energies of the two programs differ by up to
1.0e-8 Eh (median 1.7e-9) at tight thresholds as well, so that difference is
not a convergence effect; its origin was not traced. The tight reference did
not converge within 50 cycles on 1 (ωB97M-V) and 2 (ωB97X) of the 95
structures, which are left out of those rows.

**Open**: the same table for GenerativeQC ωB97X on the build that carries it.
If its default arm is not at the GPU4PySCF default's distance from the
reference, the thresholds are revisited before the measure block.

Thread count: one math thread for both engines. On four tune streams (88
structures, B3LYP, level 3) eight threads changed the mean seconds per
structure by −7% for GenerativeQC DF and by −3%, +1% and 0% for GPU4PySCF DF,
GenerativeQC Direct and GPU4PySCF Direct; the notebook's CPU quota was 20
cores (`tune/quick3/quick3-b3lyp-threads-1-vs-8.json`). Identical one-thread
runs hours apart differed by 0 to 2% per arm and by about 1% in the engine
ratio (`tune/repeat-variation/`), so only the GenerativeQC DF change is
resolved. The check is repeated on the build that carries CUDA ωB97X, inside
the same Job as the one-thread streams, and reported as a sensitivity.

Tune figures from different chains carry this 1 to 2% of run-to-run
variation.

## Timing

- The stream process computes the warm-up structure first; it is recorded and
  never counted.
- Steady state: the 20 sampled configurations, wall time around each
  energy-and-force call.
- Whole process: interpreter entry to the last production record (import,
  construction, warm-up and the 20 configurations). With 20 configurations
  per stream this overstates the start-up share of a real reaction and is
  reported as such.
- Arm order rotates with the stream index.
- Kernel caches. Measure-block processes start from empty CuPy, runtime and
  JIT cache directories, as in rMD17, and their whole-process figures are
  labelled "empty cache". Production would compile each kernel once and keep
  the disk cache across processes, so the start-up overhead used in the
  dataset estimate comes from separate warm-cache streams: tune streams run
  from the second process on with one persistent cache directory per engine
  and arm. The one-time compilation cost (empty-cache start-up minus
  warm-cache start-up) is reported as its own item and counted once.

  Rehearsal on the tune block with B3LYP on `1cb7b7b16` (12 streams, warm-up
  plus three structures, `tune/quick4/quick4-startup.json`); start-up overhead
  per process in seconds:

  | Arm | Empty caches | Persistent cache, processes after the first | One-time compilation |
  | --- | --- | --- | --- |
  | GenerativeQC DF | 3.2 | 3.1 | 0.0 |
  | GenerativeQC Direct | 4.3 | 4.3 | 0.1 |
  | GPU4PySCF DF | 20.0 | 6.9 | 13.1 |
  | GPU4PySCF Direct | 25.3 | 13.2 | 12.2 |

  With a persistent cache the overhead did not drift with the process index.
  The first structure of a GPU4PySCF process still costs 4 s more than a
  steady one. Over the 10,073 published reactions the warm start-up comes to
  9 and 12 GPU hours (GenerativeQC DF and Direct) and 19 and 37 GPU hours
  (GPU4PySCF), under 1% of the steady part in every arm. The figures are
  measured again with ωB97X on the build that carries it.

## Quality gates

G1 converged; G2 energy and forces finite; G3 maximum absolute net-force
component; G4 maximum absolute net-torque component about the centroid. A
label counts when all four pass. A failed or unconverged attempt keeps its
time and is not recomputed with other settings.

**Open**: G3 and G4 thresholds, set from the tune block (which includes
separated-fragment products) separately for grid levels 3 and 5 and frozen in
`stream/gates-measure-l3.json` and `stream/gates-measure-l5.json`. The net
torque is a property of the grid, not of the engine: on the same structures
the two engines agree in its maximum to 3e-6 Eh. Tune maxima so far: net force
5e-12 Eh/Bohr in every run; net torque at level 3, 9.5e-4 Eh (ωB97X,
GPU4PySCF, 95 structures) and 5.7e-4 (B3LYP, both engines, 275); at level 5,
1.7e-4 (ωB97X, GPU4PySCF, 95) and 3.0e-5 (B3LYP, both engines, 95).

Threshold rule, fixed before any measure data exists: G3 is 1e-8 Eh/Bohr at
both levels, as in rMD17. G4 at each level is twice the largest net torque
of the ωB97X tune structures at that level over both engines on the measured
build, rounded up to one significant digit. With the GPU4PySCF values above
that gives 2e-3 Eh at level 3 and 4e-4 Eh at level 5; the GenerativeQC ωB97X
values enter when they exist.

For the formal measurement, this rule uses the tune maximum of the formal method (see the draft below).

## Estimates (`stream/stream_analyze.py`)

With N_b published configurations and R_b published reactions in bin b, and
per bin the mean over streams of the stream's mean steady seconds t_b, pass
fraction p_b and warm-cache start-up overhead o_b (whole-process seconds minus
the summed production seconds, from the warm-cache streams):

- seconds per attempted label: T = Σ_b (N_b / N) t_b;
- QC-passed labels per GPU hour: 3600 · (Σ_b (N_b / N) p_b) / T;
- dataset GPU hours: (Σ_b N_b t_b + Σ_b R_b o_b) / 3600 plus the one-time
  compilation cost, with the three terms shown.

`stream/dataset_hours.py` applies the warm-cache start-up term and adds the
one-time compilation cost to the measure-block steady estimate.

Engine ratios are GenerativeQC over GPU4PySCF within one arm and are ratios of
these estimates, never means of per-stream or per-bin ratios. Intervals are
95% percentile intervals from 10,000 bootstrap replicates that resample
streams within bins, with the same resampled streams for both engines.

The chain sampled → returned → converged → QC-passed, P50 and P90 steady
seconds, peak device memory and failures are reported per arm and bin. Peak
device memory is reported for both arms of both engines.

Peak memory is read from device-wide `nvidia-smi` samples, so each stream
needs the GPU to itself. On the tune block GenerativeQC Direct sat near 20 GB
in every stream and GenerativeQC DF near 2 GB, with one exception: the
ωB97M-V DF stream `C6H12O/rxn5941` rose from 2.3 to 13.4 GB at one structure
and stayed there, in each of three runs, with unchanged results
(`tune/quick6/memory-by-structure-*.txt`). The cause was not traced.

## Accuracy

Per arm and stream, for QC-passed structures: the energy offset (mean of label
minus computed), the offset-removed energy deviation and the Cartesian force
deviation, each as maximum and RMS. The offset-removed deviation is a
per-structure statistic inside one stream and is not a bound on the energy
difference between two arbitrary structures. The same statistics are reported
between the two engines and between the Direct and DF arms of each engine.

## Extension rule

After the measure block, if the 95% interval of the labels-per-GPU-hour ratio
in either arm has a relative width (upper minus lower, divided by the
estimate) above 25%, the whole extension block is run with the same settings
and all 108 streams enter the estimates. The decision uses the interval width
only.

## Scope of this revision

GenerativeQC `1cb7b7b16` does not run ωB97X on CUDA
(`NotImplementedError: KS semilocal primitive graph has no qualified native
lowerer`), and neither does `9d0b83c23`. Tune-block work at `1cb7b7b16` used
GPU4PySCF for ωB97X and both engines for B3LYP and ωB97M-V. The measure block
runs ωB97M-V (next section).

## Formal measurement: ωB97M-V (frozen 2026-12-02)

**Functional.** The user chose ωB97M-V/6-31G(d) on 2026-12-02, before any
measure-block data existed. GenerativeQC's CUDA ωB97X cannot yet compute forces
for 6-31G(d): open PR #3420 covers energies and s/p Direct forces only, and
issue #3444 tracks spherical-d forces and density fitting. ωB97M-V is the
range-separated hybrid available on GPU with analytic forces in both programs.
Endpoint availability determined the choice, not tune-block throughput ratios.
The scripts take the method as an argument, so ωB97X can be run with this
protocol once its CUDA force endpoint exists. The published labels are
ωB97X; ωB97M-V results are compared between the two programs, not with the
labels.

**Builds.** GenerativeQC origin/master `9d0b83c23` (latest master when the
measure Jobs were prepared, 2026-12-02 07:07 UTC), built with the
`build-1cb7b7b` flags (receipts in `build-9d0b83c/`, library sha256
`478662bd…`, AOT audit PASS). GPU4PySCF 1.9.3, freshly
installed with gpu4pyscf-libxc 0.9.0, CuPy 14.2.0, PySCF 2.15.1 and
cutensor-cu12 2.8.1 (PyPI latest on 2026-12-02); the 1.9.0 reference site is
removed from that arm's paths. The re-tune below is this stack's tune pass.

**Conditions.** Treutler/level-3 XC grid is the primary condition and level 5
the pre-specified second condition; both run in full on the 60 measure
streams (WARMUP, all four arms, one thread, empty caches, default stopping
thresholds) and are reported in full whatever their outcome. One Job per
level on one H100 of `开发区-H100-cuda13.2版本-183核` (1 GPU, 20 CPU, 200 GiB),
both engines and both arms on the same card. The level-3 Job also runs the
warm-cache start-up pair and the 1-against-8-thread pair on the tune block
(`remote/run_h100_measure.sh`); dataset GPU hours apply the warm-cache
start-up term with `stream/dataset_hours.py`.

**VV10 grid.** Treutler level 3 in both programs at both XC levels, set
explicitly (`NLC_GRID=3`), the default of both programs. Recorded per arm in
`summary.json` (`vv10_grid`). For C6H12O/rxn5941: GenerativeQC 216,486 points
(shared with the XC grid at level 3, separate at level 5); GPU4PySCF 216,576
(`nlcgrids.level` 3). The XC grids differ by the same small count (216,486
against 216,576 at level 3, 583,326 against 583,424 at level 5).

**Re-tune (tune block, 12 streams, 275 configurations per arm, all
QC-passed; `tune/retune-9d0b83c/`).** Level 3 on notebook `gqc-dft-t1x-1201`,
level 5 in Job `t1x-wb97mv-retune-l5`. Preliminary configuration-weighted
labels per GPU hour, GenerativeQC against GPU4PySCF: level 3 DF 1,712 against
1,385 (1.24), Direct 1,085 against 365 (2.97); level 5 DF 848 against 1,032
(0.82), Direct 659 against 371 (1.78). From level 3 to level 5 GenerativeQC
adds about 2.15 s per structure in both arms and GPU4PySCF DF about 0.9 s;
the cause is under investigation (`remote/run_h100_diag8.sh`) and does not
change this protocol.

**Quality gates (frozen by the rule written before measure data).** G1, G2
as before; G3 net force 1e-8 Eh/Bohr; G4 net torque twice the largest tune
net torque over the four arms at that level, rounded up to one significant
digit: level 3 1e-3 Eh (tune maximum 4.98e-4), level 5 2e-4 Eh (5.38e-5).
Files `stream/gates-measure-wb97mv-l3.json`, `stream/gates-measure-wb97mv-l5.json`.

**Engine-agreement caps** (same rule, per J/K treatment; reported for every
measure structure, exceedances listed by ID, QC status unchanged): level 3 DF
4e-8 Eh and 5e-5 Eh/Bohr, Direct 2e-9 Eh and 4e-5 Eh/Bohr; level 5 DF 4e-8 Eh
and 5e-5 Eh/Bohr, Direct 3e-9 Eh and 5e-5 Eh/Bohr. Tune maxima: level 3 DF
1.70e-8 / 2.32e-5, Direct 9.6e-10 / 1.54e-5; level 5 DF 1.69e-8 / 2.20e-5,
Direct 1.37e-9 / 2.04e-5. Files `stream/caps-measure-wb97mv-l{3,5}.json`. The
DF energy difference of up to about 2e-8 Eh is an implementation-level
difference between the programs (it stays with tight thresholds) and is
reported as such.

**Device memory.** Each record carries the process's GPU memory after the
structure (`device_memory_mib_after`, device-wide fallback
`gpu_memory_used_mib_after`); each process samples nvidia-smi every 200 ms.
`stream/memory_peaks.py` reports per-stream peaks and the first structure
above twice the stream's first value. On the tune block at both levels
GenerativeQC DF rose from about 2 GB to 11.6 GB (sampled 13.4 GB) at
`t1x:C6H12O/rxn5941:1941` and stayed there, as on `1cb7b7b16`; no other jump.
Any jump on the measure block is reported by ID.

**Analysis.** `remote/run_measure_analysis.sh` on the qz CPU notebook:
`stream_analyze.py`, `engine_agreement.py` with the caps, `memory_peaks.py`,
`startup_analyze.py`, `dataset_hours.py`, `compare_runs.py` (threads).
The extension rule above applies per level.

---

# Re-measurement after #3461

The tune-block diagnostics diag8–diag11 ran from 08:40 to 11:23 UTC on
2026-12-02, while the first formal run was in progress and before any
formal result was available. The diagnostics examined the cost of level-5
ωB97M-V using tune structures. The coordinator will re-measure the frozen
protocol on the first freshly fetched `origin/master` selected after
#3470 merged as `60dcb8bfc`. This change grows the automatic SCF tile from
256 to 1024 points for qualifying small FP64 CUDA nonlocal RKS workloads
and retains the force tile and bounded 256-point allocation retry.

The proposal-grid candidate `4bee18637` was evaluated and rejected before
this re-measurement (issue #3461, comment 7349082793). The A/B/C comparison
and its tests also ran on the tune block on notebook `gqc-dft-t1x-1201`,
a different H100 from the measure Jobs, during the first run. They used no
measure-block data.

The re-measurement uses GenerativeQC revision
`bb066dfaff93a3b644ece1c64928ef153f2b5048` (tag `bb066df`, fetched
2026-12-02T17:39:04Z), source archive SHA-256
`01cbc4d7486e5852b93ed934d472e670f51b4f81b1137a6ac370abdb4deccce9`,
native source identity
`637e0dc09e25fa4dee121c55f02381a7250c9881e659ef9a9bec5aec21a57f21`,
native library SHA-256
`cfc4cf2d1459cc0a00b15001880bdbea67d842d4e0943b21fcc5cd57bb195480` and
AOT audit PASS for `b3lyp_rks` and `wb97mv_rks`
(`build-bb066df/build-receipts/aot-audit.json`).

This build is pinned for the re-tune, freeze and both measure Jobs. It was
not rebuilt when `origin/master` moved during the re-measurement. Commits
after `bb066df` are not measured. The head was `8f681438e` when the L5
re-tune Job was submitted (2026-12-02T19:13:40Z) and `9ef9807aa3051fc3591d791c088aa2eb1c530f03` (fetched 2026-12-03T04:42:57Z) when the
measure Jobs were submitted. The source reading
below covers the 28 commits in `bb066df..9ef9807aa` (fetched
2026-12-03T04:42:18Z). No measurement on a newer build checks it.

- None of them changes `src/dft/nonlocal_correlation`, `ks_tile_policy.hpp`
  or `cuda_xc.cpp`.
- `cuda_ks.cpp` and `cuda_fock_execution.cpp` do change.
- #3474 extends the CUDA KS host-memory leases and admission accounting to
  the ωB97M-V Direct and fitted DF paths, including the VV10 workspace and
  the radial Fock host capacity. It does not describe a kernel or schedule
  change.
- #3464 (complete CUDA RI-J/K for ωB97X), #3452 and #3453 (ωB97X forces)
  change files that the ωB97M-V path shares: `cuda_ks.cpp`,
  `dft_method.cpp`, `dft_method_preparation.cpp` and `resources_ks.py`.
- The #3420 runtime changes are gated on Libxc range-point recipes, which
  exclude ωB97M-V. #3420 also turns the automatic Libxc CUDA catalog on by
  default in CUDA builds.
- The reading did not establish whether the compiler and generator commits
  (#3483, #3493, #3496, #3497 and the stationary and automatic CUDA
  generators) alter the generated ωB97M-V kernels.

In the first run, the GQC DF device-memory jump affected 15 of 60 streams.
It is not explained, and #3474 changes host admission on that path. The
`bb066df` behaviour on this point therefore says nothing about later
revisions. The start-up figures in particular hold for `bb066df` only,
because a larger library can change load time. Each measure Job verifies
the library SHA-256 and native source identity against the campaign config
and build receipt before timing starts (`build-identity.txt`).
The basis, GPU4PySCF 1.9.3 reference stack, manifest, sampling and block
separation, Direct and DF arms, H100 conditions, analytic force and grid
response, default stopping thresholds, and warm-up, cache, thread, timing
and analysis rules follow the 2026-12-02 freeze. XC level 3 remains the
primary condition and level 5 the pre-specified second condition, both with
Treutler VV10 level 3. The measure cohort remains the same 60 streams and
1,200 configurations per arm for each level. The extension rule still
applies per level. Engine differences use the same paired ωB97M-V
endpoints.

Both levels run the warm-cache start-up pair (`startup-empty` and
`startup-warm`) on the tune block inside their respective measure Jobs.
Dataset GPU hours use the same warm-cache start-up rule at both levels.
The one-against-eight-thread pair remains specific to level 3.

During the first run, both measure Jobs stalled for about 5.6 minutes
between 14:28 and 14:34 UTC on 2026-12-02 while an unfiltered rsync walked
cache trees on the qz shared disk (`measure/RESULTS.md`, “Stall”). Shared-disk
metadata load was the likely cause. While any re-tune or measure run is
timed, avoid bulk reads and writes on the shared disk, compilation on shared
paths, and other GPU work on the same card. Poll only small receipts and
pull only small files. Every rsync from qz must include
`--exclude='*-cache' --exclude='pytest-cache-*' --exclude=basis`.

Before either re-measurement Job starts, repeat the tune block on the new
build and freeze the tagged gates and caps at both levels. G1 and G2 are
unchanged. G3 remains 1e-8 Eh/Bohr. G4 is twice the largest absolute
net-torque component across the four tune arms at that level, rounded up to
one significant digit. Within each J/K treatment, apply the same rule to
the maximum absolute energy and force-component differences between the
two engines. Record cap exceedances by structure ID independently of QC.

| XC level | Tune maximum torque (Eh) | G4 (Eh) | DF caps (Eh / Eh/Bohr) | Direct caps (Eh / Eh/Bohr) |
| --- | --- | --- | --- | --- |
| 3 | 4.98e-4 | 1e-3 | 4e-8 / 5e-5 (maxima 1.70e-8 / 2.32e-5) | 2e-9 / 4e-5 (maxima 9.62e-10 / 1.54e-5) |
| 5 | 5.38e-5 | 2e-4 | 4e-8 / 5e-5 (maxima 1.69e-8 / 2.20e-5) | 3e-9 / 5e-5 (maxima 1.37e-9 / 2.04e-5) |

The gates and caps equal the `9d0b83c` freeze at both levels. In the
achieved-convergence passes on the 95 protocol structures, the tight
GPU4PySCF Direct reference reached G1 on 64 structures, against 66 on
`9d0b83c` with the same GPU4PySCF 1.9.3 stack. The tight DF reference
reached it on 94 in both runs. The residual comparisons against the Direct
reference therefore use 64 structures
(`tune/retune-bb066df/resid-*.json`). Every tune
arm returned, converged and passed QC on 275 of 275 production
configurations in 12 streams at each level
(`tune/retune-bb066df/tune-l{3,5}-analysis.json`).

Tagged gate/cap SHA-256 values: L3 gates
`1d479eb501f26495b23aeb820006c726dd56d627afa29bfe660d49d08803597c`, L3 caps
`7e9793274de38aab9273a50df4189c0229c85ed242faec8432c0063a9fc6fa37`, L5 gates
`499d7b2680ebc0eadc7be7a385da96750b8c18fd91773eb6782f2801d843fa84`, L5 caps
`03286f2f963cae9d9612f4146f382ec483007f34f11ad588302f1c3bb6d85008`.
Tune provenance: `runs/retune-wb97mv-bb066df/tune-l3` (notebook
`gqc-dft-t1x-1201`, 19:13:27–20:49:09 UTC) and
`runs/retune-wb97mv-bb066df/tune-l5` (Job `t1x-wb97mv-retune-l5-bb066df`,
19:14:34–21:06:47 UTC). Codex ran the build, smoke and both re-tunes. Codex
reached its usage limit at 22:33 UTC, and the coordinator ran the analyses and
the freeze at about 22:45 UTC on the CPU notebook. Coordinator freeze commit
`5a9d0ec84` (drift record `c0d4eea2d`). Measure Job IDs and start times
`t1x-wb97mv-remeasure-l3-bb066df` (`job-fd48830a-7309-4cf1-925d-7bd4b1c1b644`, started 2026-12-03T04:45:26Z) and
`t1x-wb97mv-remeasure-l5-bb066df` (`job-0150a763-3c4d-498f-8b5d-c1b667b56510`, started 2026-12-03T04:44:24Z).

The first formal run on `9d0b83c` is retained with its original inputs,
freeze and outputs and will be reported alongside the re-measurement. Both
builds will be identified in the report, with both levels and both J/K
treatments shown for each.

## Rule for the pre-submission re-measurement (added 2026-12-03)

The re-measurement on `bb066df` overlapped other work on the platform:
- the #3503 diagnostics and fix validation;
- the ωB97X build, smoke and tune runs;
- a HORM probe Job from another session.

The GPU4PySCF round-to-round control showed in-window contrasts of 1.5–5% at level 3. When the measure block is run again before submission, one rule is fixed in advance: **while the timed Jobs run, no session of this project runs other builds or GPU jobs on the platform, and none does bulk shared-disk I/O.** Every session records its qz activity during that period, and the README lists it as known other activity.
