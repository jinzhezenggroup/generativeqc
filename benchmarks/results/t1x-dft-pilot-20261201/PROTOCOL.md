# Transition1x DFT label-production pilot: measurement protocol

Status: draft, not frozen. The measure block has not been run. Items marked
**open** are fixed before the first measure process starts, and this file is
committed in that state.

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
atoms. Phase timers and cProfile on an 8-atom and a 19-atom tune structure
put that time in the exact-exchange build (`gpu4pyscf/scf/jk.py`, `get_k`):
0.8 to 0.9 s per build, independent of molecule size, against 0.03 to 0.05 s
for each Coulomb build and XC integration (`protocol/g4p_direct_profile.py`;
the profile shared the GPU with another process, and the timed B3LYP streams
give about 0.6 s per SCF cycle). A Direct ratio is quoted with this sentence.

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

**Open**, each chosen on the tune block and recorded here with its evidence
before the measure block:

- Stopping thresholds, with a residual alignment check as in the rMD17 v2
  supplement (final AO commutator and orbital-gradient norms of both engines
  on the tune block). The two defaults are nominally the same rule:
  GenerativeQC Standard stops at |ΔE| < 1e-9 and
  ‖2 C_virᵀ F C_occ‖_F < √1e-9 for the qualified CUDA RKS models
  (`src/dft/ks_stopping_policy.hpp`, `docs/user/application_precision.md`),
  and GPU4PySCF at `conv_tol = 1e-9`, `conv_tol_grad = √conv_tol`. Iteration
  counts are not compared, because GenerativeQC counts guess and provisional
  Fock builds. The check is the distance of each default arm from tight
  references of both engines (`stream/residual_analyze.py`).

Thread count: one math thread for both engines. On four tune streams (88
structures, B3LYP) eight threads changed the mean seconds per structure by
−7% (GenerativeQC DF), −3% (GPU4PySCF DF), +1% (GenerativeQC Direct) and 0%
(GPU4PySCF Direct); the notebook's CPU quota was 20 cores
(`tune/quick3/quick3-b3lyp-threads-1-vs-8.json`). The check is repeated on
the build that carries CUDA ωB97X and reported as a sensitivity.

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

## Quality gates

G1 converged; G2 energy and forces finite; G3 maximum absolute net-force
component; G4 maximum absolute net-torque component about the centroid. A
label counts when all four pass. A failed or unconverged attempt keeps its
time and is not recomputed with other settings.

**Open**: G3 and G4 thresholds, set from the tune block (which includes
separated-fragment products) separately for grid levels 3 and 5 and frozen in
`stream/gates-measure-l3.json` and `stream/gates-measure-l5.json`.

## Estimates (`stream/stream_analyze.py`)

With N_b published configurations and R_b published reactions in bin b, and
per bin the mean over streams of the stream's mean steady seconds t_b, pass
fraction p_b and warm-cache start-up overhead o_b (whole-process seconds minus
the summed production seconds, from the warm-cache streams):

- seconds per attempted label: T = Σ_b (N_b / N) t_b;
- QC-passed labels per GPU hour: 3600 · (Σ_b (N_b / N) p_b) / T;
- dataset GPU hours: (Σ_b N_b t_b + Σ_b R_b o_b) / 3600 plus the one-time
  compilation cost, with the three terms shown.

Engine ratios are GenerativeQC over GPU4PySCF within one arm and are ratios of
these estimates, never means of per-stream or per-bin ratios. Intervals are
95% percentile intervals from 10,000 bootstrap replicates that resample
streams within bins, with the same resampled streams for both engines.

The chain sampled → returned → converged → QC-passed, P50 and P90 steady
seconds, peak device memory and failures are reported per arm and bin. Peak
device memory is reported for both arms of both engines.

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
lowerer`). Tune-block work at this revision uses GPU4PySCF for ωB97X and both
engines for B3LYP and ωB97M-V. The measure block waits for the CUDA ωB97X
endpoint and uses the master revision that carries it.
