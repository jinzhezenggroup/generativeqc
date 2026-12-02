# Decision: keep WB97M-V Standard cold proposals on the default grid only

Status: rejected
Date: 2026-12-02

## Problem

CUDA WB97M-V on a Treutler level-5 XC grid with a level-3 VV10 grid fails the
`default_model_grid` test in `src/dft/cuda_ks.cpp`. That owner then loses two
things the level-3 owner gets: the anchor-first cold start and the Standard
inner threshold. On Transition1x molecules (6-31G(d), 88–122 AOs), level 5 used
17–27 Fock builds per structure, while GPU4PySCF needed 10–12 SCF cycles
(issue #3461). One hypothesis was that restoring the level-3 schedule at
level 5 would remove the extra provisional Focks.

## Rejected candidate

Treat XC Treutler 5 with VV10 Treutler 3 as a standard nonlocal proposal grid.
This applies the anchor-first start and the Standard inner threshold that the
default grid already uses. Two CUDA convergence cases covered it, one Direct and
one DF (def2-universal-JKFIT). The candidate was built and measured but not
merged.

## Evidence

The matched comparison ran on an H100 80 GB HBM3 against the same base
(`7d324f748`), with the same image, toolchain and build script for both builds.
Each arm ran four Transition1x streams (warm-up plus three structures), one
process per molecule, one CPU thread, empty caches and VV10 level 3. At each
XC level the arms ran in the order A B C C B A, where C was the small-owner
tile change. The table gives the median seconds per
structure over the six production structures (candidate/base ratio). Molecules
are listed in the order C2H2N4, C4H6O2, C5H10O2, C6H12O.

| Level 5 endpoint | Candidate / base |
| --- | --- |
| DF energy | 0.92 / 1.00 / 1.05 / 1.05 |
| Direct energy | 0.88 / 0.98 / 1.00 / 1.13 |
| DF energy + forces | 0.93 / 1.01 / 1.03 / 1.05 |
| Direct energy + forces | 0.90 / 0.99 / 1.01 / 1.10 |

At level 5 the candidate followed the level-3 schedule exactly:

| Arm | Provisional Focks (A → B) | Target Focks (A → B) |
| --- | --- | --- |
| DF | 15–23 → 13–18 | 3–4 → 4 |
| Direct | 15–23 → 10–15 | 3–4 → 4–7 |

A target Fock at level 5 costs about 2.3× a provisional one. A linear fit of
diagnostic C6H12O DF structure times against the two Fock counts gives 0.184 s
per provisional and 0.418 s per target. Trading a few
provisional Focks for more targets therefore saved nothing, and the largest
molecule got slower.

The Standard inner threshold also moved the level-5 endpoints away from the
base's tighter stopping. The largest differences were 3e-10 Eh and
8e-6 Eh/Bohr. Every structure still passed its gates.

Level 3 was unchanged: ratios 0.99–1.01, identical counts, and differences
≤3e-13 Eh. The default-grid gate already admits level 3.

An earlier diagnostic disabled the cold-seed proposals entirely, giving
continuous SCF. That cut Focks to 11–15 but was slower on every arm: DF was
2–40% slower and Direct 1.7–3.4×.

## Decision

Keep the default-grid gate. The level-5 cost came from per-Fock XC work at the
small-owner SCF tile, not from the number of Fock builds. That is fixed by
`../implemented/performance/2026-12-02-small-nonlocal-scf-tiles.md`.

## Revisit when

- Target nonlocal Focks become much cheaper relative to provisional ones, for
  example after the VV10 pair or feature kernels change.
- A matched comparison with the 1024-point small-owner tile in both arms shows
  a complete-endpoint gain at level 5 within the Standard gates. This
  combination was not measured.

## References

- Issue #3461 and its diagnostic comments (traces, continuous-SCF and
  explicit-tile runs).
- `src/dft/cuda_ks.cpp` (`standard_nonlocal_proposal_model`,
  `default_model_grid`).
