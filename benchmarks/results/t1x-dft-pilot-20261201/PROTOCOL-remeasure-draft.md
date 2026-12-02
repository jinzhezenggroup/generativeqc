# Re-measurement after #3461

The tune-block diagnostics diag8–diag11 ran from 08:40 to 11:23 UTC on
2026-12-02, while the first formal run was in progress and before any
formal result was available. The diagnostics examined the cost of level-5
ωB97M-V using tune structures. The coordinator will re-measure the frozen
protocol on the first freshly fetched `origin/master` selected after both
#3461 changes merge.

- **perf(dft): admit Standard WB97M-V cold proposals on the Treutler 5/3
  grid** ([PR number]). The Standard CUDA cold-proposal model admits the
  canonical XC/VV10 5/3 pair alongside 3/3. The final Standard convergence
  test and FP64 endpoint are unchanged.
- **perf(dft): enlarge automatic CUDA SCF tiles for small nonlocal RKS**
  ([PR number]). The automatic SCF tile grows from 256 to 1024 points for
  qualifying small FP64 CUDA nonlocal RKS workloads. The force tile and
  bounded 256-point allocation retry remain in place.

The re-measurement uses GenerativeQC revision `[full revision]` (tag
`[tag]`), source archive SHA-256 `[hash]`, native source identity
`[hash]`, native library SHA-256 `[hash]` and AOT audit `[receipt]`.
The basis, GPU4PySCF 1.9.3 reference stack, manifest, sampling and block
separation, Direct and DF arms, H100 conditions, analytic force and grid
response, default stopping thresholds, and warm-up, cache, thread, timing
and analysis rules follow the 2026-12-02 freeze. XC level 3 remains the
primary condition and level 5 the pre-specified second condition, both with
Treutler VV10 level 3. The measure cohort remains the same 60 streams and
1,200 configurations per arm for each level. The extension rule still
applies per level. Engine differences use the same paired ωB97M-V
endpoints.

Before either re-measurement Job starts, repeat the tune block on the new
build and freeze the tagged gates and caps at both levels. G1 and G2 are
unchanged. G3 remains 1e-8 Eh/Bohr. G4 is twice the largest absolute
net-torque component across the four tune arms at that level, rounded up to
one significant digit. Within each J/K treatment, apply the same rule to
the maximum absolute energy and force-component differences between the
two engines. Record cap exceedances by structure ID independently of QC.

| XC level | Tune maximum torque (Eh) | G4 (Eh) | DF caps (Eh / Eh/Bohr) | Direct caps (Eh / Eh/Bohr) |
| --- | --- | --- | --- | --- |
| 3 | [max] | [gate] | [energy / force] | [energy / force] |
| 5 | [max] | [gate] | [energy / force] | [energy / force] |

Tagged gate/cap SHA-256 values `[L3 gates / L3 caps / L5 gates / L5 caps]`.
Tune provenance `[L3 and L5 tune roots]`. Coordinator freeze commit
`[revision]`. Measure Job IDs and start times `[L3]` and `[L5]`.

The first formal run on `9d0b83c` is retained with its original inputs,
freeze and outputs and will be reported alongside the re-measurement. Both
builds will be identified in the report, with both levels and both J/K
treatments shown for each.
