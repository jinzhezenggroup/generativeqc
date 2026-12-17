# Decision: `benchmarks/` Structural Reform, Fixture Ownership, and Boundary Guards

Status: implemented
Date: 2026-12-14

## Problem

By December 2026, `benchmarks/results/` had grown to 4,908 tracked files
(103.80 MiB — nearly half of the entire working tree) across ~400 historical
campaign directories, alongside 2,653 Agent Notes (13.26 MiB) and numerous
one-off issue scripts. Three structural anti-patterns drove this bloat:

1. **Reverse coupling between tests and historical campaign directories:** 26+
   runtime/CUDA/DF/density tests and benchmark scripts loaded basis JSONs and
   density-workload NPZ fixtures directly from historical `benchmarks/results/`
   directories (`issue206-practical-auxiliary/`, `pbe0-def2-svp-20261003/`,
   `density-candidates/inputs/`, `readme-refresh-20261026/`), blocking cleanup.
2. **Proliferation of one-off scripts and static-report-only tests:** Per-PR
   `benchmarks/issueNNN_*.py` drivers, per-campaign `reproduce.py`/`verify.py`/
   `replay.py` scripts (101 files), and single-campaign static-report tests
   pinned hundreds of superseded September–November 2026 measurement dumps into
   every checkout.
3. **Standalone tombstone directories:** Over 115 retired campaigns remained in
   `benchmarks/results/` solely as single-`README.md` directories, inflating
   directory sprawl and review friction.

## Decision

Execute a multi-PR repository slimming and three-phase `benchmarks/` structural
reform without rewriting Git history or creating external archives/Releases:

1. **Checkout slimming via offline Git snapshots (#3690, Phase 3):** Move
   superseded historical campaign payloads out of the default checkout while
   binding every retired file (exact path, byte count, SHA-256, and published
   `master` source commit) in compressed `generativeqc.git-snapshot.v1`
   manifests (`retention-checkout-20261214/`, `retention-tombstones-20261214/`,
   `retention-checkout-20261214-phase3/`). Retain 100% of current authoritative
   baselines (`paper-hfdft-cold3-*`, `readme-rtx5090-*`, `readme-a100-*`,
   `readme-SM90-*`, `cuda-ownership`, `compiler-closed-loop-20261214`,
   `libxc-*`) and 100% of manifest-referenced or live runtime/physics tests.
2. **Permanent fixture ownership and boundary guards (#3692, Phase 3):**
   Promote all test-consumed basis fixtures (`cc-pvdz.json`,
   `cc-pvdz-jkfit.json`, `def2-svp-ho.json`, `wb97m-v-auxiliary.json.xz`) and
   density workload inputs (`density_candidates/*`) byte-for-byte into
   `tests/reference_data/` and migrate all callers directly without shims.
   Enforce ownership in CI via `tests/python/test_benchmarks_boundary.py`:
   - `src/` never references `benchmarks/results/`;
   - decoupled runtime/CUDA/DF/density tests never reference
     `benchmarks/results/` (catching both slashless and component-joined paths);
   - ratchet-down allowlists forbid adding new `benchmarks/issue*.py` drivers or
     per-campaign `reproduce.py`/`verify.py`/`replay.py` scripts under
     `benchmarks/results/` (tightened from 101 to 15 campaign verifiers).
3. **Tombstone index and companion corpus cleanup (#3691, #3694, #3696, Phase 3):**
   Collapse standalone historical tombstone `README.md` directories into
   `benchmarks/history/INDEX.md`, consolidate 1,752 unreferenced Sep–Nov 2026
   Agent Notes into monthly digests (#3691), and prune 10 unreferenced one-off
   historical qualification scripts under `tools/` (#3694).
4. **Tightened aggregate ceiling:** Lower `benchmark_results_max_bytes` in
   `benchmarks/evidence-policy.json` from 108,840,966 B (103.80 MiB) to
   20,604,647 B (19.65 MiB, 256 KiB headroom above the 19.40 MiB checkout).

## Rejected alternatives

- **Git history rewrite (`git filter-repo`) or Git LFS / GitHub Releases:**
  Violates repository immutability and release-authority policies, breaks
  historical commit SHAs referenced by published manifests, and introduces
  network dependencies for offline recovery.
- **Compatibility symlinks or Python shim loaders in `benchmarks/results/`:**
  Preserves reverse coupling and violates the pre-first-release invariant of
  migrating callers directly to current interfaces.
- **Deleting live runtime or manifest-backed evidence:** Weakens scientific and
  CI coverage; only superseded static-report-only tests and duplicate fixtures
  were retired, while keeping all synthetic/behavioral unit tests (for example,
  `test_runtime_cache_state.py`, `test_exact_fp64_evidence.py`,
  `test_readme_cbs_benchmark.py`, `test_occupied_xc_functionals.py`,
  `test_hybrid_crossover_receipts.py`, and `test_df_hf_preconvergence.py`).

## Invariants

- Permanent test-consumed numerical/basis fixtures belong under
  `tests/reference_data/` or `tests/data/`, never under `benchmarks/results/`.
- Production `src/` code and decoupled runtime tests must never read from
  `benchmarks/results/`.
- New benchmark entry points must extend maintained runners documented in
  `benchmarks/README.md` rather than adding `benchmarks/issue*.py` or
  per-campaign `reproduce.py`/`verify.py`/`replay.py` files.
- Every retired historical payload must remain offline-recoverable via
  `tools/restore_retained_evidence.py` from a published `master` commit with
  verified byte lengths and SHA-256 digests, and `tools/evidence.py check` +
  `tools/evidence.py check-change` must pass cleanly.

## Evidence

- `benchmarks/results/` reduced from 4,908 files / 103.80 MiB to 949 files /
  19.40 MiB (-3,959 files, -84.40 MiB, -81.3%).
- `benchmarks/evidence-reviews/` reduced from 84 shards to 18 shards; policy
  `exceptions` reduced from 186 to 11; `LEGACY_CAMPAIGN_VERIFIERS` reduced from
  101 to 15.
- `.agents/notes/` reduced from 2,653 files / 13.26 MiB to 905 files / 5.61 MiB
  (-1,748 files, -7.64 MiB) in #3691; 10 dead `tools/` scripts removed in #3694.
- Verified with `tools/evidence.py check`, `tools/evidence.py check-change`,
  `tools/compact_evidence_publications.py --check`,
  `tools/check_default_promotion_inventory.py`,
  `tools/check_compiler_optimization_ledger.py`, offline
  `tools/restore_retained_evidence.py --all`, `ruff`, `ty`, and full CI.

## Consequences

- Default checkouts, CI artifact transfers, and code searches are substantially
  smaller and cleaner, with explicit ownership between `tests/reference_data/`,
  `benchmarks/results/`, and `benchmarks/history/INDEX.md`.
- Recovering a retired historical campaign requires a full Git clone (or an
  explicit user-initiated `git fetch` of the pinned `master` commit) plus
  `tools/restore_retained_evidence.py`.

## Revisit when

- Remaining legacy `benchmarks/issue*.py` drivers (15) or per-campaign
  verifiers (15) lose their remaining consumers and can be retired further.
- Authoritative README/paper baselines are superseded by a newer qualification
  cohort, allowing older baselines to move into a new Git snapshot.

## References

- PRs #3690, #3691, #3694, #3692, #3696, and Phase 3 convergence PR.
- `tests/python/test_benchmarks_boundary.py`
- `docs/maintainer/evidence_retention.md`
- `benchmarks/README.md`
- `benchmarks/history/INDEX.md`
