# PR A follow-up

PR [#3580](https://github.com/jinzhezenggroup/generativeqc/pull/3580)
opened at `0207d7211`. The approved correction is `5ca8b58a6`.
The follow-up fixture-only commit is `78472ee77`.

The erf owner now requests the compact deficient layout only when the
primary has completed compact full-rank admission. Its incumbent request
applies after primary rank refusal, allocation refusal or independent
streamed promotion. Storage and compact-policy engagement remain separate
per-owner fields. The host test injects the two refusals through
preparation, checks ordinary streamed promotion, and exercises native
copy-out for each outcome.

The qualification and plain timing records confirm primary compact
admission on every observed candidate. Both candidate arms in the
42-control-level device qualification report full primary metric rank
and admitted response. The fix changes selection in the declined-primary
case, which is outside the source-matched timing controls. See
[source record checks](A-qualification-primary.json).

The eager path counts a successful fused exact long-range submission
once. The standalone fallback records its own work. The host readback
test covers successful, unsupported and failed fused submissions,
as well as short-range and fitted corrections. Solve entry resets the
selection with the early work census so a fallible seed preparation
cannot expose old selection evidence.

The hosted failures are from [workflow run
47749878974](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47749878974).

| Workflow partition | Original setup errors | Fixtures |
| --- | ---: | --- |
| [core-a](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47749878974/job/146401535769) | 86 | Fixed-density profiling |
| [core-b](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47749878974/job/146401535751) | 152 | Mixed retry and automatic phase-source policy |
| [core-c](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47749878974/job/146401535735) | 82 | Preliminary CUDA control and occupied projection reservation |

The host doubles now implement the current selection, potential
provider, active source and radial-submit interfaces. The projection
probe exercises the allocator and retry state with the revised planner
inputs. Its existing capacity and budget cases remain covered. The
focused qz run passed 338 tests, and the repeat pre-commit run passed
after repository formatting.

## Full workflow reproductions

Both revisions use the pull-request environment and command in
`.github/workflows/ci.yml`, including both shard selectors, the nightly
marker exclusion, the native and safe diagnostic plugins and four xdist
workers. The hosted CPU package imports GLIBC 2.38 symbols. The qz
Ubuntu 22.04 image provides glibc 2.35, so qz builds the CPU package
for each tested revision with the workflow wheel script. The qz build
uses its private GCC 12.3 toolchain and system archive dependencies.
The pinned CPU Torch wheel and compiler-cache release were staged
locally. Qz linker setup exposes the same SciPy OpenBLAS provider to
the CLI and pytest. These adaptations apply to the host environment.

The first complete qz replay used the resident Ubuntu 22.04 userspace.
The [six-run receipt](A-qz-jammy.json.gz) preserves the command lines,
package hashes, collection inputs, counts and JUnit outcomes.

| Partition | Published head, failed / setup errors | Initial fixed head, failed / setup errors | Hosted fixture errors reproduced and removed |
| --- | ---: | ---: | ---: |
| core-a | 31 / 116 | 32 / 30 | 86 |
| core-b | 81 / 193 | 81 / 41 | 152 |
| core-c | 36 / 237 | 37 / 155 | 82 |

The optional-LR admission host double in core-c also needed the
completed primary diagnostic and the paired-request helper. The old
double failed compilation for both missing members. The updated
double passed its original allocation, response and cleanup test.
Pre-commit passed at `78472ee77`.

The full qz runs exposed missing system compiler tools, incomplete
Git history and filesystem timestamp behavior. The private Ubuntu
24.04 userspace supplies the hosted runner's compiler family and CMake
3.31.6. The original tree equals GitHub's workflow merge tree
`2b1a147e4`; its hosted wheel was verified and is usable inside
the Ubuntu 24.04 environment. All 62 historical members required by
the failed offline checks were staged as the original Git objects.

Two independent artifact-identity tests also failed when qz's local
filesystem gave a same-size overwrite and restored mtime the same
ctime as the initial file. Both tests pass with the unmodified
assertions when their tiny mutable inputs use the shared filesystem's
observed ctime behavior. The standalone replay and both adapter cases
passed together on qz. Build products and caches stayed local.

## Passing qz CI partitions

The final CPU wheel and all three pull-request partitions ran on
`78472ee77614173123b50880c1c7c6722385a1de`. The
[final qz receipt](A-qz-final-core.json.gz) records each full command,
the package and JUnit hashes, and the original exit counts. Pre-commit
also exited 0 at this head.

| Partition | Passed | Skipped | Subtests passed | Exit |
| --- | ---: | ---: | ---: | ---: |
| core-a | 21,869 | 6,360 | 2,590 | 0 |
| core-b | 22,750 | 6,006 | 165 | 0 |
| core-c | 14,413 | 3,879 | 11,468 | 0 |

The Ubuntu 24.04 qz runner uses ccache 4.14 on the ordinary core PATH,
as the original hosted job does. The Python wheel's sccache stays
installed in the unactivated venv. The qz userspace needed a Python
launcher for subprocess probes, the CMake executable suite, Clang's
AddressSanitizer package and the 770 offline-retention members from
the two declared Git inventories. Both ctime fixtures case-select
only the placement of their small writable inputs. Collection,
selection, markers, assertions and four xdist workers stayed intact.

The first core-a run with this PATH hit three missing CTest invocations
and a transient `ProcessLookupError` while an unrelated PID exited
during `Path('/proc').glob('[0-9]*/stat')`. The unchanged CTest and
guard modules then passed 13 and 7 focused cases. The full core-a
partition ran alone after core-b and core-c exited, with the CMake tool
suite present, and passed. These reruns made no branch changes.

A was pushed at the head and time in [the review readback](A-follow-up.json).
Both inline threads have replies and are resolved. The early reset
finding has its own reply and the PR body records the review changes
and CPU counts. The protected checks have restarted on the fixed head.

## Hosted checks and ownership description

[All three required checks](A-hosted-first-green.json) were green on
the fixed head at the 08:17:08Z readback. The requested reviewer
`njzjz-bot` was still pending.

CodeRabbit's [follow-up review](https://github.com/jinzhezenggroup/generativeqc/pull/3580#pullrequestreview-6217527263)
asked for the standard CUDA ownership description. The PR body now
includes the checked scope from [the ownership receipt](A-ownership-readback.json).
The two inventoried readback headers add four runtime lines and
remove two. Scientific source and manifest ownership are unchanged.
The follow-up edit changed only the PR description.

## First merge-queue attempt

The bot approved the fixed head at 08:42:28Z and queued it. The
first queue commit `1265a0246` carried the same tree as the fixed A
head. Its [GCC job](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47782912834/job/146506021534)
reported 28 of 174 CTest cases passed before the job-level 30-minute
limit. The exact final error was `The operation was canceled.`
The [aggregate check](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47782912834/job/146522034882)
then reported `cpu → ⬜ cancelled [required to succeed]`.
The same tree's [pre-queue GCC job](https://github.com/jinzhezenggroup/generativeqc/actions/runs/47774801260/job/146479460123)
completed CTest successfully.

The approved head and all required PR checks were unchanged. A was
requeued at 09:14:57Z via the ordinary squash queue with the head
pinned. The new queue commit `3b8432d6` has the same parent and tree
as the first. See the [queue receipt](A-queue-retry.json).
A CPU-only GCC reproduction was started on qz while the retry runs.

## Native GCC check on qz

The [qz CTest comparison](A-qz-gcc-recheck.json) used the stock native
test command and Release, CUDA-off GCC configuration. A completed
all 174 cases. Its CTest step took 822.96 s and the local run from
configuration through CTest took 1,002 s, so the GitHub timeout did
not recur on qz.

Three qz failures were reproduced on the unchanged parent
`a0db0526f` with the same errors, including the identical RHF-F12
energy difference. The receipt gives the exact CTest failures and
both head identities. No production or test change was made for
those host differences. The queue retry still uses the approved tree.

## A merged

The unchanged retry's GCC job passed, as did its aggregate CI and
CuMetal checks. [#3580 merged](https://github.com/jinzhezenggroup/generativeqc/pull/3580)
at 09:45:14Z as `3b8432d65537aaefea3e825a826fd68dd48c36d5`.
The fetched merge commit has an empty tree diff against the tested
A head. See [the merge readback](A-merged.json).

C′ was then rebased from `112707e0f` onto merged A. The qualified
and rebased patches have the same paths, modes and added and removed
lines. The full-context diff changes only blob IDs, hunk offsets and
one context line in `src/dft/cuda_ks.cpp` from A's approved
readback change. See [the rebase receipt](C-base.tsv) and
[the increment check](C-increment.json). The CPU validation is
running on `02cb8befd`.
