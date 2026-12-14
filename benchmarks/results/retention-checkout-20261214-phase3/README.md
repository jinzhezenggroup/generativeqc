# Phase 3 Checkout Slimming Snapshot (2026-12-14)

Source snapshot: `5f4ff21bb2f6c9749b12b076991cdbd7b5d8cc84` (published `master`).

This snapshot records `454` historical files (`9,328,032` bytes)
retired from the default `benchmarks/results/` checkout during Phase 3 of the
`benchmarks/` structural reform:

- Promoted fixture duplicates now permanently owned by `tests/reference_data/`
  (`density-candidates/inputs/*`, unused duplicates in `pbe0-def2-svp-20261003/`
  and `issue206-practical-auxiliary/`);
- Superseded October–November 2026 historical campaign static payloads and
  per-campaign verifier scripts replaced by current authoritative baselines
  (`paper-hfdft-cold3-*`, `readme-rtx5090-*`, `readme-a100-*`, `readme-h100-*`,
  `cuda-ownership`, `compiler-closed-loop-20261214`, `libxc-*`).

Every retired file remains recoverable offline from Git history without
rewriting history or creating external archives/Releases:

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-checkout-20261214-phase3/snapshot.manifest.json \
  --output .artifacts/retention-checkout-20261214-phase3
```
