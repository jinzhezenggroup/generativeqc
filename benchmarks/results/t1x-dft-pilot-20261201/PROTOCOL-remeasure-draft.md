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
