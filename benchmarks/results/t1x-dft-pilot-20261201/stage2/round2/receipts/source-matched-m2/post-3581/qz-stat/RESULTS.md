# qz core-b filesystem reproduction

The full core-b replay on `69798d3c0` exited 1 at
`tests/python/test_native_runtime_cache.py::test_replay_runtime_artifact_verifies_without_probing_compiler_or_launcher`.
The binary-integrity assertion reported `Failed: DID NOT RAISE ValueError`.
The complete original stdout has SHA-256
`c3392d76214dc7d9154731486dcc72f9c16ad374b79ec3c3e397106bf46bbcee`.
[Failure excerpt](initial-core-b-failure.txt)

The same test was in core-a before #3581 and moved to core-b when
GitHub's test shard selection changed. The existing qz high-resolution
stat fixture was previously enabled in core-a and core-c. Fast,
same-length header writes on qz's regular overlay can share the same
device, inode, size, mtime and ctime tuple. A stale header digest then
makes the final replay a clean miss before it reaches the binary
integrity assertion. Four of six overlay repeats reproduced the
failure. All six repeats using the existing high-resolution fixture
passed. The direct stat census saw 393 of 400 matching tuples for
distinct bytes on the overlay and zero of 400 on the fixture mount.
[Reproduction](reproduction.tsv) · [Filesystem census](stat-tuple-census.tsv)

The same source head, wheel and scientific code go through the full
core-b partition again. The qz runner enables its existing targeted
fixture in core-b and retains pytest's normal test selection. The
repository test, its assertions and the production source are unchanged.
[Replay driver](replay-core-b-stat.sh)

The replay passed all 19,270 core-b cases selected by the workflow.
The selected-test and selection-argument files are byte-identical to
the initial replay. Core-a passed 17,748 tests and core-c passed
22,045. Pre-commit exited 0. The combined receipt preserves the
original successful core-a and core-c runs and the clean core-b
replay on the same `69798d3c0` package. The local replay wrapper SHA-256
is `029c84eae07e1e720b613a90c50753e35df07fa718f84de36bc2234493e66b63`.
[Full qz receipt](../C2-qz-final-core.json.gz)
