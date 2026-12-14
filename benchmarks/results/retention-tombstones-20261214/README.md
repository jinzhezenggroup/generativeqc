# Historical benchmark tombstone collapse (2026-12-14)

Source snapshot: `9219d6d01bb57df9340a5f87ba321fa0468faa62` (published `master`).

Collapses 115 unreferenced historical campaign directories (129 files, 1,089,086 bytes; including `benchmarks/direct_phase_moved.py` and `wb97mv-active-ao-20261003/`) into [`benchmarks/history/INDEX.md`](../../history/INDEX.md) while keeping exact offline recovery via `tools/restore_retained_evidence.py`.

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-tombstones-20261214/snapshot.manifest.json \
  --output .artifacts/retention-tombstones-20261214
```
