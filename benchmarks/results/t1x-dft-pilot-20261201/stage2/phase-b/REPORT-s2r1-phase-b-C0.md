# ωB97X stage 2, round 1 · Phase B

Track 0 begins with two draft PRs. Track 1 requires the notebook status check. Validation and checkpoint receipts follow below.

## Track 0

Fetched `origin/master` at 2026-12-05T07:29:13Z. Both Track 0 branches start at
`b76b717f6c8a1f59763543a8ad7dc62cc3605dcc`. Read-only overlap searches did
not find an open dedicated patch for either change. Issues
[#3565](https://github.com/jinzhezenggroup/generativeqc/issues/3565) and
[#3566](https://github.com/jinzhezenggroup/generativeqc/issues/3566) track the
shard audit and Python work export.

The pilot's optional worker patch adds only the three precision counters in
`describe()`, outside the engine interval. It is a patch artifact. The frozen
worker still has SHA-256
`26be517d3a1334001f319870114c013ac549945cdc079cb9e69d786d214eed7a`.
The archived phase-A report now includes the dated #3512/#3544 correction.

| Track 0 | Issue | Draft PR | Head |
| --- | --- | --- | --- |
| A · automatic XC package audit | [#3565](https://github.com/jinzhezenggroup/generativeqc/issues/3565) | [#3567](https://github.com/jinzhezenggroup/generativeqc/pull/3567) | `fc07d538b4a2f696a2aae56674536f4470ac3123` |
| E · CUDA KS work export | [#3566](https://github.com/jinzhezenggroup/generativeqc/issues/3566) | [#3568](https://github.com/jinzhezenggroup/generativeqc/pull/3568) | `efd281a26f054961f2f97cfc29e39474b681a240` |

GitHub readback showed both PRs open and in draft with an empty reviewer list.

PR A matches numbered generator translation units in
`tools/audit_stationary_aot_package.py:172`. Tests cover a missing generated
directory, zero numbered units, malformed source and stationary-symbol checks.
The qz source-only check ran the WB97X generator with
`--functional WB97X --stationary-profile libxc_262154_rks`. It emitted 32
numbered units. The incumbent failed with
`ValueError: generated automatic XC CUDA shards do not register functional 0x4000a`.
The fix found the `range_4000a_point_provider` stationary binding. The real
build tree and linked-library audit are still pending. Source
`track0-qz-generated-audit.txt`.

PR E publishes the existing native work counters from the scalar and batch
adapters, including prepared execution and the native spin-root result.
`Result.fock_builds` is optional. The three precision fields retain a certified
zero and represent unavailable counts with `None`. Source
`python/generativeqc/_api_types.py:233`,
`_calculator_native.py:254–292`, `_calculator_execution.py:1337,1631`
and `_spin_root_native.py:400`. The implementation adds no device work.
The separate worker patch remains an unapplied artifact. The coordinator's
subsequent registration at `00d8a283d` specifies a broader diagnostic-only
record change and requires one worker hash across gate, re-measure and
extension. The running worker still has the frozen hash above.

The focused qz CPU run of
`tests/python/test_stationary_aot_package_audit.py` and
`tests/python/test_cuda_ks_result_work.py` gave **13 passed, 13 skipped**.
Five skips required a host C++ compiler and ccache, and eight required explicit
CUDA qualification. Source `track0-qz-focused.txt`.
The first broader invocation used source only and produced
`ModuleNotFoundError: No module named 'numpy'` in the audit CLI subprocess
and `GENERATIVEQC native library was not found; set GENERATIVEQC_LIBRARY, install a native wheel, or build in ./build`
in tests that require a native CPU library. The focused rerun provisioned an
isolated qz Python environment and selected the two new or changed test files.
Track 0 Ruff and Git whitespace checks passed.

PR A becomes ready after reproducing the failure and passing the full audit
on the same real CUDA build tree with a positive inspected-unit count. Use the
original `589b5c1` recipe. A gate build needs that audit or the full three-part
replacement acceptance. PR E becomes ready after running
`GENERATIVEQC_RESOURCE_CUDA_TEST=1 python -m pytest -q -rs tests/python/test_cuda_ks_result_work.py`
against the notebook library and confirming actual native count publication.
Review requests and merge monitoring follow those checks.

## Track 1 · Local diagnostics

The one allowed status call at `2026-12-05T07:35:08Z` used
`inspire --no-env-file --account default notebook status gqc-dft-t1x-wb97x-1203 --workspace 分布式训练空间`.
It exited 10 with `Error: Not logged in; run inspire login.` Source
`notebook-status.txt`. No platform retry, login or restart was attempted.

The branches below start from `b76b717f6c8a1f59763543a8ad7dc62cc3605dcc`.
All are local. Each patch passed `git diff --check` and an independent
`git apply --check` on the baseline source. They await their first build.
The heads and portable diffs are in `stage2/phase-b/`.

| Prototype | Local head | Diagnostic and evidence to collect |
| --- | --- | --- |
| P1(a) · exact erf recompute | `a31f77ca1afaec4310b358902297366b3b482ba8` | `GENERATIVEQC_DIAG_BOUNDED_ERF=1` selects the standalone `launch_bounded_shell_range_exchange_source` on qualified restricted through-d strict owners. Report generated versus canonical route, screened counts, same-density raw K and exchange energy, and complete Direct and fallback DF endpoints. The branch explicitly takes the independent enqueue if the joint RSH dispatch would intercept it. |
| P1(b) · replay | same head | `GENERATIVEQC_DIAG_ERF_REPLAY=df` admits existing exact-LR GPU replay if its capacity quote fits. The quote includes live free bytes minus the imminent force envelope and reserve, unpromised device-ledger bytes and the existing source/lease quote. Host and disk replay are excluded from the comparison. Count populated and replayed buckets, any bounded recompute and peak live bytes. `direct-control` is an information-only comparison. |
| P2 · refusal ordering | `0c07de74cfcc2668af52c056be9f4563e564cc49` | `GENERATIVEQC_DIAG_EARLY_ERF_REFUSAL=1` exits at the original metric-response refusal before three-centre materialization and keeps the validated primary DF provider. It intercepts only the incumbent initial-geometry automatic fallback. Check accepted and refused routes, E and E+F, retained identity, replay refusal and the original exact proof. |
| P3 · fitted response | `a213e1ea53f0a6258a4a23606bac187adba2d6f5` | `GENERATIVEQC_DIAG_ERF_RAW_LEASE=1` quotes the existing two-tensor owner inside the existing value allowance, preserving the response allowance, packed occupied capacity and source identity. It lends immutable physical A alongside the validated occupied factor for spectral response. `GENERATIVEQC_DIAG_ERF_RESPONSE_TILE_128=1` tests 128-point derivative panels separately with the existing workspace and bounded downsizing. Measure both switches alone and together. |
| P4 · three-centre preparation | `bd8c078350c269dfc8832c311692ef8891f4e66d` | Attributes full-range and erf materialization, raw-generation regions, packed outputs and Hermite tile use. This is a build-ready attribution patch. The joint traversal and its paired timing are still open. |
| P5 · compact Direct XC | `c25fa4d8b8de1ecf2908f74e19e71113f86c2271` | `GENERATIVEQC_DIAG_COMPACT_DIRECT_XC=1` reuses the automatic tile selector for compact, all-electron, spherical through-d FP64 Direct RKS with gradient-dependent XC, no kinetic-energy-density term and enough live memory. The total AO count bounds the active panel width. The production Direct force tile and explicit plans stay on their original path. Check headroom and allocation fallback, actual tile sizes, AO visits and paired L3/L5 endpoint times. [#3521](https://github.com/jinzhezenggroup/generativeqc/issues/3521) is open and [#3522](https://github.com/jinzhezenggroup/generativeqc/pull/3522) is merged. |

P1(a) follows the master dispatcher at `src/scf/cuda/direct_jk.cpp:1796,1934,2341`
and the bounded erf launcher at `src/scf/cuda/direct_coulomb.cpp:883`.
The historical notes
`.agents/notes/proposed/2026-10-03-spd-canonical-range-exchange.md:9–36` and
`.agents/notes/proposed/2026-10-04-canonical-shared-rsh-values.md:11–32`
document why canonical SPD range values were preferred. They replaced ordered
public-AO recurrence with symmetry-reduced geometry-only candidates while
preserving the prepared generated full-range path and its memory priority.
The legacy bounded generated path was kept opt-in in `11d6d7455` (#1688).
The current generated erf action introduces density-weighted screening. Its
selection is a C1 review stop even if the numerical and performance checks pass.

The P1(b) quote is at `src/dft/cuda_ks.cpp:786–808`. The earlier review's
Direct census reports 22.319 million canonical candidates before screening
against 19.747 million evaluated. The array upper bound uses Cartesian AO
counts with `p = n(n+1)/2` and `p(p+1)/2` unique values. This is about
`n⁴/8` before screening. The earlier refusal-sample maximum of 285.2 MiB
covers value storage only. Sources
`stage2/phase-a/local/review1-profile.json`, the design review §1 and the
existing canonical layout in `src/scf/cuda/direct_jk.cpp`. Direct replay
would make that part of the Direct arm in-core. Adoption is a C1 hard stop
requiring the paper's Direct definition and the user's decision. The eligible
production experiment is replay for the independent exact DF correction.

Turning on both P1 switches today would still populate replay through the
canonical source. A density-screened Fock dispatch returns contracted K, so it
cannot populate an immutable geometry-owned ERI cache. The combined P1
prototype needs a producer that can fill the canonical eligible set or a
verified superset with the same checked lifetime and quote. Report standalone
P1(a) and canonical-populate P1(b) first. Identify the producer explicitly
before reporting any combined saving.

P2 reuses the primary in `src/methods/dft_method.cpp:3537–3562` and aborts
discardable LR values in `src/scf/cuda/df_plan_setup.cpp:914`. P3 uses the
capacity check in `src/scf/fock_prepared.cpp:748`, the owner-checked bridge
in `src/scf/cuda/df_gradient_bridge.cu:1083–1090` and the bounded panel
choice in that file at line 1713. The pre-existing response workspace still
charges the retained and discarded subspace work separately. The 63.8 ms
raw regeneration slot and roughly 70 ms derivative slot are headroom from
review 1. Both changes can touch staging, so their endpoint benefits require
a paired combined case.

P4 adds the radial attribution in `src/scf/cuda/df_source.cpp:167–183`
and `src/scf/cuda/df_plan_setup.cpp:168–172`. Before a joint implementation,
check whether both owners use compatible raw traversals or whether one is
already using Hermite materialization. The next prototype should share
geometry and primitive scheduling while retaining independent full and erf
radial evaluations, screening, and output accumulation. Compare the packed
matrices independently on identical geometries, keep separate metric factors,
and include the full owner lifetime in the quote. The 212 ms L3 slot from
review 1 covers raw generation across both owners and bounds the lever, with
only the shared fraction available to save. L5 needs its own trace.

### Resume validation

Use the isolated profile-worker patch and `prototype_pairs.py` from the
archive. They enforce the registered manifest hash, check stream and counted
configuration membership, exclude both reserved blocks and warm-ups, and
select the eight endpoint controls, the 54 staged development refusals and
tune frame 1941. The endpoint controls include tune frames 0 and 9.
The wrapper creates a fresh arm process and cache per call, uses `THREADS=1`,
alternates incumbent and candidate order at L3 and L5, and holds plain calls
and traced attribution in separate invocations. It records the exact command
and both start and exit before stopping on a failed invocation. Syntax, Ruff
for the new wrapper and patch application passed. Live execution awaits login.

At resume, fetch master, record drift, build the common base and diagnostics
container-locally with a verified local compiler cache and record library
identities. Check node placement and GPU contention before each window. Run
plain pairs at least three times and add repetitions if spread overlaps the
candidate saving. Record executed route, iterations, actual Fock and phase
counts, peak live scope and cap comparisons. For P1 compare raw K and
`Tr(D K)` at the same converged and trial densities with canonical and
independent exact erf, then compare stationary E+F with Direct or mixed-route
reference as appropriate. The mixed route keeps fitted full J/K and exact LR,
so reference differences isolate the operator actually changed. For P2–P5
also verify that low capacity keeps their existing bounded path and that
ordinary fitted and existing exact operations retain their route identities.
A non-return, incompatible route or cap violation is reported with the exact
command and failure. Every GPU or build window uses the `s2r1-` ledger prefix.

Keep P6 conditional on P1 and P5 leaving Direct short. Any incremental
variant needs a full-density closure, the unchanged final proof and Claude's
checkpoint before a PR. F2 is an ablation only if P1 and P2 leave the L3 exact
endpoint above about 2.5 s. F3 remains outside the approved queue. P1 through
P4 have no new speed or numerical measurements. The prior projected targets
remain about 117 ms L3 and 187 ms L5 on fitted DF, about 2.3 s on exact-route
L3, and at least 117 ms L3 and 504 ms L5 savings for Direct. Source
`stage2/phase-a/local/review1-projection.json` and review 1 §§5–6.

## Checkpoint C0

**Blocked: platform login, ready to build the local diagnostic branches.**
Track 0 issues and drafts are open. Track 1 is paused before any build,
timing or GPU validation. P4 has a runnable attribution patch and awaits
the actual shared traversal. The combined generated-populate/replay prototype
also awaits a suitable value producer. C1, C2 and the gate run are pending.
H100 windows on this turn were zero, for **0 GPU card-hours**. No window row
was added.
