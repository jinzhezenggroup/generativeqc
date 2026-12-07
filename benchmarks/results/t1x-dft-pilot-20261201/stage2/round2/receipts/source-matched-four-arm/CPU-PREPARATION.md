# Source-matched arm and result copy-out preparation

Fresh master was `a0db0526fecd6c9bab2a9299e3a4987081f16b7e` at the
00:22:51 UTC fetch on 2026-12-07. The pilot and the five relevant branch
worktrees held no in-progress Git operation. The two qualification refs
and the two rebased PR refs share the same respective heads.

| Arm | Revision | Parent-arm diff |
| --- | --- | --- |
| M | `a0db0526f` | Upstream baseline |
| A | `aff2c253b` | [A against M](A-minus-M.patch.gz) |
| AC, C′ | `63468fd70` | [C′ against A](C-minus-A.patch.gz) |
| ACB, B′ | `3e8eda893` | [B′ against C′](B-minus-AC.patch.gz) |

C′ uses A's shared helper and selection copy-out. Its delta adds the
paired fitted tile and potential policy, its qualification, and the
force-tile result. B′ adds the packed erf panel policy, its
qualification, and its executed-width result. The inherited helper,
layout admission and copy-out stay single-owned. The exact parent paths
and the inter-arm conflict readback are in [arm-sources.json](arm-sources.json).
The rebased refs were pushed by lease at 00:23:23 UTC. Their readback
includes the qualification aliases. [Remote heads](remote-arm-refs.tsv)

## Copy-out included in the endpoint

For the recorded standard precision policy, `dft_stream.py:189–203`
starts the interval before `PrecisionCalculator.singlepoint`.
`python/generativeqc/precision_policy.py:860–869,1126–1151` dispatches
the scalar calculation. Its result adapter calls
`read_ks_diagnostic` before exposing the Python Result
(`python/generativeqc/_calculator_execution.py:1585–1603`). The
diagnostic constructor runs `_execution_selection` at
`python/generativeqc/ks_diagnostics.py:241–263,348–365`.
The parallel batch adapter constructs its item diagnostic inside execute
as well (`python/generativeqc/batch.py:2611–2634`).
The worker's later `describe()` serializes the dictionary already attached
to the result (`stream/dft_stream.py:218–232`).

The native getter reads an already-published host object and copies one
array to caller storage. There are no CUDA calls, device probes,
synchronizations, or allocations in the native getter
(`src/api/c_api_calculation.cpp:681–687`,
`src/api/ks_diagnostic.hpp:13–20`). A's
`adapt_result` copies the existing prepared-state decision into
`compact_range_df_eligible` at
`src/methods/dft_method.cpp:113–131,4192–4195,4317–4319`.
The flag is the twentieth 64-bit value, after the 19 original fields.
The registered worker, SHA-256
`75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`,
already serializes all available keys.

The qz CPU probe uses A's native copy routine over a completed synthetic
result and the production Python ctypes decoder. Across 25,000 warm
calls, the median was 5.276 µs, p99 was 8.880 µs and the observed ceiling
was 46.012 µs per decode, including timer overhead. This is an empirical
host bound on qz. It covers the 160-byte selection copy and decoding,
while the H100 whole-endpoint measurements cover the cold call and
any additional result-building work. [Probe result](copy-out-qz.json)

## CPU tests and handoff

The qz policy and copy-out tests passed on the three exact trees
before device qualification. [A](host-A.txt), [AC](host-AC.txt), [ACB](host-ACB.txt)

After A squash-merges, rebase C′ onto merged A, then B′ onto merged C
if B qualifies. A parent-only rewrite leaves the compared PR paths
byte-identical. The final comparison uses the AC tree if B parks or
the ACB tree if it opens. Any touched-path difference requires the
42-control-level qualification on the final build.
