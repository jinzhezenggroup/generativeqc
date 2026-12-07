# Compact XC before opening

The C′ [rebase receipt](C-base.tsv) records its new parent, the
verified A merge `3b8432d65537aaefea3e825a826fd68dd48c36d5`.
The [increment check](C-increment.json) compares C′ with the
qualified `0207d7211..112707e0f` increment. Only approved A context
moves within C′'s full-context patch.

Core-b at the rebased `02cb8befd` head reproduced 144 setup errors
in `test_ks_mixed_retry_handoff.py`. The native probe compiler
reported `error: ‘struct Xc’ has no member named ‘layout’`. C′
reports the executed tile from the layout on the traced XC path.
The host double now exports that accessor with the incumbent tile.
All strict retry and cleanup assertions still run.

The only follow-up commit is
`abb0362243ac2a88bffe6e45e3bd98e730d00a14`. Its diff changes
just that test, with no production-file differences from
`02cb8befd`. [The focused qz receipt](C-fixture-receipt.json)
records the old compile failure and 315 passing cases from the
mixed-retry, fixed-density and preliminary-control modules on the
new source against the source-identical CPU library. Full qz
partitions are running on the final head.

[The CUDA ownership receipt](C-ownership-readback.json) measures
the executed provider interface against merged A. The compact
provider reuses the existing point kernels and indexed symmetric
potential implementation. The inventory classifies the one-line
net runtime header change, with no scientific-source or manifest
ownership changes.

## Final qz partitions and PR

[The final CI replay](C-qz-final-core.json.gz) records all three
workflow commands, exact test counts, package hashes and exits on
`abb036224`. Pre-commit exited 0.

| Partition | Passed | Skipped | Exit |
| --- | ---: | ---: | ---: |
| core-a | 21,869 | 6,360 | 0 |
| core-b | 22,750 | 6,006 | 0 |
| core-c | 14,426 | 3,879 | 0 |

The rebased ref was pushed with a lease on its old head. [#3582](https://github.com/jinzhezenggroup/generativeqc/pull/3582)
opened at 10:50:57Z against the merged A base and requested
`njzjz-bot`. See [the open readback](C-open.json) and the
[published body](C-published-body.md).

## Native batch exclusion review

[CodeRabbit](https://github.com/jinzhezenggroup/generativeqc/pull/3582#pullrequestreview-6220025891)
identified that the direct adapter's batch and unqualified cases
supplied the same flag. The revised host test runs the native
potential-preparation implementation with the emitted adapter. The
same 8,192-point shape selects indexed GEMM with an unbatched point
launcher and the incumbent provider when a batch launcher exists.
The remaining adapter and resource cases stay covered.

The [review test receipt](C-native-batch-review.json) records
98 passing lowering and tile tests, a passing pre-commit check, and
a deliberate guard-bypass fixture with one failure and one pass.
Only the batched case failed in the bypass fixture. The diagnostic
source was restored. Commit `88e71e218` changes only
`test_cuda_lowering_profile.py`. Its production tree and CUDA
ownership are identical to the already-qualified C′ head.
The refreshed hosted checks and qz partitions are running.

## Approved-head qz replay and hosted retry

The [reviewed-head qz receipt](C-qz-review-core.json.gz) records
three passing full workflow partitions and pre-commit on `88e71e218`.

| Partition | Passed | Skipped | Exit |
| --- | ---: | ---: | ---: |
| core-a | 21,869 | 6,360 | 0 |
| core-b | 22,750 | 6,006 | 0 |
| core-c | 14,428 | 3,879 | 0 |

[`njzjz-bot` approved the tested head](https://github.com/jinzhezenggroup/generativeqc/pull/3582#pullrequestreview-6220392111)
at 11:29:52Z. GitHub's first GCC job reached the 30-minute job
limit during CTest. The log reported 48 of 174 cases passed,
zero failures and `The operation was canceled.` The bot started
an unchanged same-head retry. The [CI receipt](C-hosted-infra-retry.json)
records the workflow and both attempts. A qz replay uses the
same CTest command against the approved source.

The [native qz replay](C-qz-native-replay.json) completed all 174
CTest cases in 823.04 seconds, with 1,002 seconds from configure
through CTest. It returned exit 8 with the same three failures
recorded earlier on unchanged `a0db0526f`, including the same
1.094e-12 Eh RHF-F12 difference. The hosted cancellation did not
reproduce on qz. No code, thresholds or workflow limits changed.

## Green retry and an earlier queue-tree conflict

The unchanged hosted GCC retry passed. All three protected checks
were green. The approved exact head entered the squash queue at
12:19:52Z. The queue reported `UNMERGEABLE` against its earlier
synthetic base `670cc909b`, with no synthetic C′ head. An independent
`git merge-tree` is clean against the fetched master `423ef3152`
and reports content conflicts against the queue base in
`src/dft/cuda_xc.cpp` and `src/dft/ks_tile_policy.hpp`.

The queued #3584 changes timed local-AO preparation on the qualified
workload. Its low-FP64 tile branch remains separate from C′, but its
resident-AO branch omits both the old exchange exclusion and the
point-batch-arena requirement. The earlier D9 census recorded zero
resident bytes on all 42 calls. Its selected-point tables span
95,632–606,002 points and 191,044,608–2,309,759,360 four-jet bytes.
They meet the new shape and fixed ceiling. Actual admission still
checks the live-memory limit and allocation success. The scheduler
change can replace the recurrent AO evaluator with resident reads
at the same XC execution path C′ changes. These are source checks
and size calculations. The queued tree has no H100 qualification
for this stack. [Queue and source receipt](C-queue-overlap.json)
