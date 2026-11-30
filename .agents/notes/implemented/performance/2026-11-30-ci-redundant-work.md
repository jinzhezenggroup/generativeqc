# Decision: Remove repeated CI work without reducing scientific coverage

Status: implemented
Date: 2026-11-30

## Problem

On `master` at `98cf1a13e`, the Python shards and CuMetal native build were
both on the required-check critical path. In Linux CI runs `46338261773`,
`46341078813`, and `46342253555`, the 231-case host nuclear-integrals suite
accounted for 634–1685 JUnit worker-seconds. The slow setup charge landed on
different first cases across workers: each process independently generated and
compiled the same module probe. A separate generation test also regenerated the
same source family to compare it with itself. The shard-ownership suite spent
72 worker-seconds in run `46338261773` reconstructing old sharding code for 40
event/module combinations; current-inventory tests already check actual routing.

CuMetal jobs `141584286951` and `141592677376` had no normal native compiler
cache and compiled 696 cacheable invocations with no direct hits. The native
build alone took 28m23s and 27m36s respectively. The nightly lane already built
the same configuration, but its ephemeral cache was absent when these runs
started. A new Apple runner job on every `master` push would duplicate the
build rather than amortize it.

In Linux run `46342253555`, the eight shards spent 206–387 seconds each on
their own build, before a separate 10–15-second editable install. They built
the same CPU configuration and ABI for the same checkout. The sharding tests
also crossed identical event aliases with synthetic Git-index states, repeating
the same selector work for each alias.

## Local evidence

A repeat on the same four Linux CPUs, against the same `98cf1a13e` native
library with an already-used compiler cache, linked four probes before and one
after. Pytest wall time was 87.30 s before and 78.56 s after; process user time
was 317.47 s before and 132.65 s after. Both passed. The JUnit inventories share
229 exact cases; the remaining difference is the two old generation cases
versus one explicit projection rejection and guarded generation in the probe
build. This single local comparison does not establish hosted CI savings.

On the same local four-worker selector command, the event-matrix cleanup
retained 652 existing test IDs and removed exactly 420 alias duplicates. Wall
time fell from 57.47 s to 43.90 s; both runs passed.

At `59f845ab8`, the coupled host-Hessian link probe compiled `grid.cpp` once
instead of three times, while all six standalone executables still linked and
ran without Python on `PATH`. Only their probe entry points need distinct
macros. The paired two-CPU local runs used the same CPU library and ccache:
52 to 50 compiler-cache invocations, and 288.89 s to 280.07 s wall time.
This is a local work-count check, not a hosted timing guarantee.

At `035f59fa6`, `test_factorized_second.py` under four work-stealing workers
built nine probe images before and three after (full, scalar, and matrix).
Generated inputs and all 577 test IDs were identical. On the same four local
CPUs with sccache 0.16.0, user CPU time fell from 623.63 s to 177.93 s and
wall time from 165.32 s to 160.03 s. All 230 host nuclear-integral tests also
passed using the same run-scoped publication helper. A worker still opens
its own library handle; no test data or system configuration is shared.

The R1 retained-force timing audit had seven cohort subprocesses that each
authenticated and decoded the entire exact-FP64 collection. Profiling a CUDA
cohort put 17.49 s of 20.48 s in the common loader. The test now authenticates
the complete collection once and replays all seven cohorts against it, with
the CLI still authenticating its own inputs. On four local CPUs, the paired
retained-evidence and CLI test run went from 36.90 s to 26.53 s. The cohort
receipts retained the same statuses, comparison/work results, and incomplete
row inventories; the pre-existing unordered incomplete rows can vary in order.

The global-hybrid Hessian lifecycle and UKS tests produced 60 native JIT
artifacts with six test-local caches but used only ten distinct generated
source/binary pairs. Sharing a fresh artifact directory among local xdist
workers reduced the published artifacts to ten with identical source and
binary digests. All 12 tests passed in both four-worker runs (246.84 s before,
144.88 s after with sccache 0.16.0). This is a combined local observation;
hosted CI runs the two modules in separate lanes. First cold requests can
still race to compile; readers only see hash-checked, atomically published
products. No molecular, response, integral-buffer, or failure state is shared.

## Decision

- Share the exact probe library within one local pytest-xdist invocation. Use
  guarded build-time generators for the files actually compiled, and load the
  completed library independently in each process. Bound translation-unit
  compilation by the existing worker budget. Keep the rejection for a missing
  projection and all numerical, lifetime, and capacity cases.
- Use a run-local CPU JIT cache for the global-hybrid Hessian tests. Keep the
  independent states, failure injections and numerical comparisons; do not
  serialize the workers or introduce a persistent Hessian test cache.
- Run the Linux diagnostics self-tests in one lane, but keep diagnostic
  instrumentation on all three core lanes. Keep real sccache lifecycle tests
  in their pinned-binary step and the doubles only in their ordinary lanes.
  Keep the compiler-independent CUDA ABI audit on GCC (also for README-only
  changes) and on the standalone wheel workflow.
- Remove one historical selector reconstruction. Retain live inventory
  uniqueness/completeness, admission, and worker-distribution checks.
- Run synthetic Git-index matrices once per real selector policy (routine or
  full qualification). Compare complete selector results for each event alias
  on the real tree, and keep event-specific workflow budget/admission tests.
- Build and transfer one same-run native Python test wheel plus three sets of
  generated probe inputs, instead of rebuilding/installing it in every shard.
  Use the upload ID and require digest verification; never reuse another run's
  binary. The master compiler-cache seed uses the same build entry point, but
  still owns cache publication. Do not conflate that cache with the package.
  Treat a verified producer failure as a required sibling failure for the
  early native CLI guard, retaining its fail-open behavior for partial job lists.
  Keep JUnit timing as a separate artifact; coverage and failure-debug uploads
  need not duplicate it.
- Check wrapper ownership and linked-plan metadata on the same generated
  stationary CUDA output instead of emitting it three times per profile.
- Remove the duplicate dependency-free documentation helper run from the
  Documentation workflow. Keep it in the required Python shards, where it
  already ran. The two tests that actually invoke Sphinx still run with their
  dependencies, along with both contract checkers and the strict site build.
- Publish a short-lived, bounded CuMetal compiler snapshot from the existing
  nightly. On a true normal-cache miss, reuse the checksum/provenance-checked
  snapshot protocol; failed discovery, transfer or verification never admits
  a partial restore or skips the build/test gates.
- Retire the exact-head one-shot diagnostic jobs for PR #1997 (merged October
  6, 2026). The diagnostic scripts and their behavioral tests remain available
  offline; required runtime timeouts still fail and report the timed-out case.

## Shared-package qualification

At `8434705c9`, the local CPython 3.11 CPU wheel build took 337.7 s with
ccache. The payload was a 48 MiB wheel and a 4.5 MiB generated-input archive.
A fresh consumer with the producer's build and environment moved aside passed
28 selected checks: frozen GFN2 oracles, native linkage, DF planning, derivative
source audit, and the molecular Libxc/PySCF SCF qualification. It also generated
coverage with the repository-relative `python/generativeqc` source root. A
separate relocated run passed all 16 installed CLI/Python DFT parity cases.
Missing-wheel and incomplete-generated-source inputs both failed setup rather
than allowing those probes to skip.

The first relocation check exposed a subtle constraint: loading the installed
library via a symlink in the probe build tree can admit the C ABI, yet GFN2 then
fails because the isolated LP64 loader searches for its private shim beside the
pathname it loaded. Give runtime callers the wheel's actual path and keep the
symlink only for probes that expect `build/libgenerativeqc.so`. The unrepaired
CI wheel resolves the pinned SciPy OpenBLAS provider in the consumer; this is
not a substitute for standalone release wheel qualification.

## Invariants and revisit criteria

The probe image is published only after a successful link and is never reused
across runs. Compiler snapshots contain cache data, not toolchain installations,
configuration, linked products, JIT images or numerical receipts. Application
runtime work, independent references, required check names, and CuMetal's
exact-provider QC quarantine are unchanged. Compare compiler calls and hits,
Python worker- and elapsed-time, and end-to-end required-check latency after a
successful nightly has published the first snapshot. Old-run timings are not a
measured improvement for the revised workflow. The wheel removes seven native
builds per full run but adds a serial producer/upload/download boundary; compare
aggregate runner time and time to the last required check separately before
claiming a hosted wall-time improvement.
