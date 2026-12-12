# Decision: Retain in-tree benchmark evidence and Agent Notes under explicit release-authority gates

Status: implemented
Date: 2026-12-12

## Problem
Repository growth auditing on `origin/master` (`5aac23e225` / `b98d5c491d`, #3636) identified two large non-code corpora:
- `benchmarks/results/`: **4,901 files / 108.81 MB** across 412 campaigns (including 1,345 `.xz` files = 75.1 MB and 689 `.gz` files = 9.2 MB; top two campaigns `t1x-wb97x-h100-20261208` at 16.53 MB and `t1x-wb97mv-h100-20261203` at 12.39 MB represent 26.6% of the corpus).
- `.agents/notes/`: **2,642 Markdown files / 13.83 MB** (`2026-09`: 535, `2026-10`: 1,182, `2026-11`: 769, `2026-12`: 155, plus `AGENTS.md`).

We evaluated whether to externalize `benchmarks/results/` (e.g., to GitHub Releases, a separate evidence repository, or Git LFS) and/or bulk-archive `.agents/notes/`.

## Decision
1. **Keep `benchmarks/results/` in-tree and offline-verifiable** under the existing compaction and Git-snapshot recovery contract in `docs/maintainer/evidence_retention.md`. Do **not** externalize raw archives to GitHub Releases, forks, or external hosts without explicit per-operation user authorization (per Release Authority rules).
2. **Keep `.agents/notes/` append-only and unindexed** per `.agents/notes/AGENTS.md` (which explicitly forbids maintaining a central index file that parallel branches would conflict on). Enforce the existing selectivity bar: write notes only for durable architectural, numerical, performance, or compatibility tradeoffs—not routine bug fixes or mechanical refactors.
3. **Require consumer-first retirement** before retiring any individual historical benchmark campaign: verify zero live scientific test or paper-citation consumers, pin the exact commit/path/bytes/SHA-256 in the Git-recovery schema (`tools/evidence.py`), and update consumers in the same change.

## Rejected alternatives
- **Bulk externalization of `benchmarks/results/` to GitHub Releases or a mirror repository**: Violates repository Release Authority policy (cleanup tasks do not authorize creating Releases or external mirrors) and breaks **230 test files** and **58 documentation files** that directly read `benchmarks/results/` offline.
- **Git LFS migration for existing `.xz`/`.gz` archives**: Does not shrink existing `.git` history without a destructive rewrite, adds LFS bandwidth/availability dependencies to offline CI and scientific reproduction, and still requires updating 230 test consumers.
- **Squashing `.agents/notes/` into a single central index or deleting historical notes**: Violates `.agents/notes/AGENTS.md` (explicitly bans central indexes and silent rewriting of historical rationale), while `.agents/notes/` is only 13.83 MB (~6.2% of checkout size) and causes zero build/test latency.

## Invariants
- All routine CI tests remain 100% offline with zero implicit `git fetch` or external network dependencies.
- Release/tag/external-host actions always require explicit user authorization for that specific operation.
- New benchmark publications above 128 KiB continue using the deterministic gzip compaction hook and shared publication reader in `docs/maintainer/evidence_retention.md`.

## Evidence
- Corpus audit on `origin/master` (`b98d5c491d`, recorded in #3636):
  - `benchmarks/results/`: 4,901 files, 108.81 MB, 412 campaigns, referenced by 230 test files and 58 documentation files.
  - `.agents/notes/`: 2,642 files, 13.83 MB, referenced by only 3 test/data files.
- Authoritative retention & compaction policy verified in `docs/maintainer/evidence_retention.md` and `.agents/notes/AGENTS.md`.

## Consequences
- Working-tree checkout remains self-contained and offline-reproducible without breaking any of the 230 evidence-referencing tests.
- Future storage reduction is achieved incrementally through the existing deterministic compaction hook and per-campaign consumer-audited Git-snapshot retirement rather than risky bulk migration.

## Revisit when
- A maintainer explicitly authorizes an external archival host or GitHub Release distribution with pinned checksums, **and** the 230 test consumers referencing `benchmarks/results/` are migrated off raw in-tree archives; or
- `.agents/notes/` grows to materially affect checkout/tooling latency (>100 MB or >10,000 files) and a conflict-free quarterly archival directory layout is approved.

## References
- Issue #3636, umbrella #3637
- `docs/maintainer/evidence_retention.md`
- `.agents/notes/AGENTS.md`
