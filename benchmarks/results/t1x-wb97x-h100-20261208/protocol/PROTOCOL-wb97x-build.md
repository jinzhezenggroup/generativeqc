# ωB97X tune-block timing (draft, not frozen)

Transition1x labels are ωB97X/6-31G(d) from ORCA 5.0.2 at its default
settings. GenerativeQC can now compute CUDA ωB97X energies and analytic
forces with spherical d functions: #3420, #3464, #3452 and #3453 are
merged. This step times both programs on the tune block and compares them
with the published labels. Running the measure block with ωB97X is a
separate decision for the user. Nothing here enters the ωB97M-V tables.

## Build

- **Source.** GenerativeQC `origin/master`, fetched again right before
  the build and again before any paid submission. The source reading used
  `2a72c310e`, fetched 2026-12-03T07:53:43Z. The revision that is actually
  built is recorded in `build-<tag>/`.
- **Recipe.** Same as `build-bb066df`: H100, CUDA 12.9, g++-12, OpenBLAS,
  sm90, sccache 0.16.0. Record `--show-stats` before and after the build.
- **Configuration.** Record the following in this directory's README,
  item by item against the bb066df build, in the same layout as the HORM
  pilot. The paper's SI cites this list.
  - The explicit stationary-profile list. It must include
    `libxc_262154_rks`, the ωB97X force profile. The bb066df list,
    `b3lyp_rks;wb97mv_rks`, does not have it.
  - Whether the automatic Libxc CUDA catalog is on, and whether that is
    the default on this revision.
  - The static functional selection, which must include `WB97X`.
  - The AOT audit result.
  - Every other configure option that differs from bb066df.
- **Identity.** Each run verifies the library SHA-256 and the native
  source identity against the campaign config and the build receipt
  before timing starts.
- **Reference stack.** GPU4PySCF 1.9.3, reused unchanged from the
  `g4p-latest-20261202` site that the ωB97M-V re-measure used.

## Functional identity

GenerativeQC `wb97x-rks` is Chai and Head-Gordon (2008), Libxc
registration 464 `HYB_GGA_XC_WB97X`:

- ω = 0.3 bohr⁻¹;
- short-range exact exchange 0.157706, long-range 1.0;
- no dispersion correction and no VV10.

The GPU4PySCF arm uses the same Libxc registration. That was checked from
source at `2a72c310e`. The smoke confirms that both engines agree on
energies.

## Smoke (before the tune block)

Run a few tune structures, all four arms, at both grid levels. Record:

- energy and force success for each arm;
- the incidence of force refusals, where the energy succeeds and the
  force response is refused;
- per-process device memory and the CUDA context stack limit after each
  structure.

The source reading predicts that every GenerativeQC ωB97X Direct process
reaches the same through-d order-8 long-range force kernel as the
ωB97M-V exact-LR fallback, so it would keep about 11 GB of stack backing
from the first structure (issue #3503). This is reported in its own
sentence once measured. It does not change the timing definition. If the
paper reports peak device memory, it must state it.

## Failure rule (fixed before any ωB97X timing)

An attempt counts as a label only when it returns both the energy and the
forces and passes the gates. An attempt whose energy succeeds but whose
force response is refused is a failed attempt. It stays in the
denominator chain (sampled → returned → converged → QC-passed) and its
time stays in the attempted-label time. It is never recomputed with other
settings.

The ωB97X DF path fits both radial parts explicitly and has no
automatic long-range retry. The ωB97M-V route accounting therefore does
not apply. Refusals of the fitted metric response are recorded by
structure ID.

## Tune block

The design is the same as the ωB97M-V re-tune
(`PROTOCOL-remeasure-draft.md`):

- 12 tune streams, 275 production configurations per arm;
- arms GQC DF, GPU4PySCF DF, GQC Direct and GPU4PySCF Direct;
- one H100, one math thread, empty caches, default stopping thresholds;
- Treutler XC level 3 as the primary condition and level 5 as the second
  condition, with no nonlocal grid.

Tight references run on the 95 protocol structures:

- GPU4PySCF `1e-12:1e-8`;
- GenerativeQC `1e-12:1e-10`.

Gates G1–G3 are unchanged. G4 is twice the largest net-torque component
across the four tune arms at that level, rounded up to one significant
digit. Within each J/K treatment, the caps follow the same rule applied
to the differences between the two engines. Cap exceedances are recorded
by structure ID, independently of QC.

## Comparison with the published labels

The method is the same as rMD17, applied to:

- the 95 protocol structures (reactant, product, transition state and
  five sampled configurations for each of the 12 tune reactions);
- all QC-passed tune production structures.

The comparison covers each engine and J/K arm at each level. For each
stream:

1. the energy offset, defined as the mean of label minus computed;
2. the offset-removed energy deviation, RMS and maximum;
3. the Cartesian force-component deviation, RMS and maximum.

The same three statistics are reported between the two engines, and
between the Direct and DF arms of each engine.

**Prior values.** These come from GPU4PySCF 1.9.0 ωB97X on the 95
protocol structures. They are not B3LYP values and contain no
GenerativeQC result (`PROTOCOL.md`, "Label reproduction";
`protocol/records-v1/`):

| Variant (spherical d) | Energy offset per reaction (Eh) | Offset-removed energy, RMS / max (Eh) | Forces, RMS / max (Eh/Bohr) |
| --- | --- | --- | --- |
| Exact J/K, level 3 | −3.2e-4 to −1.8e-4 | 3.2e-5 / 1.05e-4 | 7.9e-5 / 4.0e-4 |
| Fitted J/K, level 3 | −2.7e-4 to −1.2e-4 | 2.9e-5 / 1.03e-4 | 7.5e-5 / 4.0e-4 |
| Exact J/K, level 5 | −3.2e-4 to −1.9e-4 | 3.6e-5 / 9.1e-5 | 8.9e-5 / 6.5e-4 |

**Expectation.** Neither engine reproduces the label protocol (ORCA
RIJCOSX and ORCA's default grids). GenerativeQC ωB97X should therefore
sit at about the same distance from the labels as GPU4PySCF: about 3e-5
Eh offset-removed and 8e-5 Eh/Bohr RMS in the forces. The difference
between the two engines should be much smaller than that.

## Budget (upper estimate, H100 card-hours)

Scaled from the bb066df ωB97M-V re-tune:

| Step | Card-hours |
| --- | --- |
| Build | about 1 (on the notebook) |
| Smoke | small |
| L3 tune | ≤ 1.6 |
| L5 tune | ≤ 1.9 |

The tune estimates exclude the L3 protocol-subset convergence passes and
queue time.

## Open before submission

- Send claude-fix-paper the protocol, the card-hours and the freeze
  information.
- Get the user's confirmation for the paid Jobs.
