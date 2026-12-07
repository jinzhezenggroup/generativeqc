# Round 2 addendum 13 review checkpoint

A, B and C retain the accepted scope. The Addendum 12 H100 qualification
checked selection and independent oracle agreement on combined build
`2dd4c24db` after #3579. The timing evidence comes from earlier full
energy-and-force pairs. Addendum 13 used qz CPU and source checks.
[Device qualification](../packed-retained-modes/RESULTS.md) ·
[Reach](../packed-retained-modes/REACH.md) ·
[#3579 overlap](../packed-retained-modes/OVERLAP-3579.md)

## Branches and qz checks

| Change | Pushed head | Repository hooks | Full qz pytest suite |
| --- | --- | --- | --- |
| A, `perf/cuda-compact-range-df-storage-rebased` | `8f743c212` | [Exit 0](A/hooks.txt) | [136 passed, 48 skipped](A/tests.txt) |
| B, `perf/cuda-compact-erf-force-panels-rebased` | `37730db0a` | [Exit 0](B/hooks.txt) | [137 passed, 48 skipped](B/tests.txt) |
| C, `perf/cuda-compact-range-df-xc-rebased` | `ce9552e17` | [Exit 0](C/hooks.txt) | [146 passed, 48 skipped](C/tests.txt) |

The full suites ran on CPU libraries built at the listed heads and all
three exited 0. Each skipped test requires an explicitly allocated or
scheduled CUDA device, as listed by `pytest -rs` in the receipts.
[Remote ref readback](pushed-heads.txt)

The first hook runs requested Ruff and clang-format corrections. The
table records the complete reruns on the formatted branch heads. The
CPU CMake retries recovered from `/bin/sh: 1: CMAKE_AR-NOTFOUND: not found`
by configuring afresh with the installed GNU archiver and ranlib. A's
initial focused test on system Python 3.10 failed at import with
`ImportError: cannot import name 'Self' from 'typing'`. The successful
test runs used a private Python 3.13 venv with pytest and PySCF.
[Validation commands](qz-validate.sh) · [Environment](qz-python.txt) ·
[A build](A/build-receipt.txt) · [B build](B/build-receipt.txt) ·
[C build](C/build-receipt.txt)

The first full sweep found one compile failure in the existing
`test_optional_lr_admission_preserves_errors_caps_and_cleanup` on each
branch. The fixture was missing the singleton-system input for all
three branches and the packed-rank input on A and B. The fix aligns
the C++ fixture with those call sites and keeps the original error,
refusal, budget and provider-lifetime assertions.
[A compiler error](A/admission-compile-initial.txt) ·
[B compiler error](B/admission-compile-initial.txt) ·
[C compiler error](C/admission-compile-initial.txt)

## Drafts and evidence bases

- [A, packed storage](../packed-retained-modes/pr-drafts/storage-nprime.md).
  The earlier draft and Addendum 13 listed 216.886 and 216.091 ms.
  The named pair file gives **215.184764 and 217.087975 ms** at L3 and
  L5, with all eight fitted controls at both grids above repeat spread.
  I used those reproducible figures in the draft. The diagnostic
  revision is `de081a8dd` on `562716ab8`, after #3575 and before #3577
  and #3579. [Pair table](../both-packed-stack/MEASUREMENTS.md)
- [B, erf response panel](../packed-retained-modes/pr-drafts/f4-spectral-tile.md).
  The same diagnostic binary gives 34.147 and 35.030 ms on the packed
  controls, with seven of eight above spread at both levels. #3579
  later changed the fitted erf kernel. The intervening rebased device
  checks verified the executed panel and the oracle.
  [Pair table](../both-packed-stack/MEASUREMENTS.md)
- [C, compact XC](../packed-retained-modes/pr-drafts/compact-fitted-xc.md).
  The D10 attribution compares complete calls with matching 8,192-point
  tiles on `6c00bde76`, based on `12b414de5`. It gives 100.823 and
  270.725 ms. The tile-only increment on `fcf4366d5` is 19.2 and
  19.8 ms. At L5, zero of eight tile-only pairs exceeded repeat spread.
  The tile enables the indexed provider and remains in C.
  [Provider attribution](../resident-four-jet/attribution/analysis.json) ·
  [Tile attribution](../packed-planner-xc/tile-increment/analysis.json)

[Timing readback from the archives](timing-bases-qz.txt)

## Ordinary records

The registered worker is `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`.
The qz AST check confirms the only worker change is two diagnostic
fields in GenerativeQC `describe()`, outside the timed interval. The
archive-derived host fixture reproduces the tune demonstration at both
grids and exercises synthetic exact replay, Direct geometry-only Rys,
tile descent, and missing records. The final-master gate worker will
check native field population on device before the measurement.
[Source audit and field map](UNTRACED-COUNTERS.md) ·
[Worker fixture results](worker-host-fixture.json) ·
[qz verification](pilot-readback.txt)

## Merge order and qualification transfer

1. Land A first after the review go-ahead.
2. Rebase B and C on the master that contains the squashed A change.
   Insert the merged A PR number in B's Refs. If B is parked after the
   paper-session review, proceed with A and C and hold B.
3. After the last merge, compare final master to the Addendum 12 device
   tree over the [A, B and C path union](final-merge-paths.txt). The
   commands below are for that checkpoint. An empty diff transfers the
   existing qualification. Any diff requires the 42-call no-switch
   check on the final build before the entry gate. The Addendum 13 code
   adds touched-path differences against the current qualification tree.
4. The gate and any subsequently authorized paid final measurement pin
   that same final master. The final run yields its own untraced counts
   and visits the measure block once.

```bash
mapfile -t paths < final-merge-paths.txt
git diff --name-status 2dd4c24db origin/master -- "${paths[@]}"
```

The three PRs remain unopened. The H100 notebook was left idle.
