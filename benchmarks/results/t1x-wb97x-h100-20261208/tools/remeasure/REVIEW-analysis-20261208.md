# Review of the analysis scripts, 2026-12-08

Codex (gpt-6.2-sol, read-only, local only) reviewed `analyze-remeasure-F.sh` and `reduce-remeasure-F.py` at `bef5978ad` while the four timed runs were in progress. No run output existed yet. It replayed the first measurement's L3 archive and the NB3 rehearsal, and injected faults in memory. All twelve findings were accepted and fixed before any result of the re-measurement was read.

| # | Finding | Fix |
| --- | --- | --- |
| 1 | A nonzero worker exit (e.g. 143) passed `check`. | Nonzero return codes are problems. |
| 2 | A failed check still wrote `estimate.json`. | The driver stops with exit 5 before any estimate. `DESCRIPTIVE=1` continues, writes `CHECK-FAILED` and carries no goal decision. |
| 3 | Missing auxiliary archives or failed step receipts looked successful. | `build-identity.exit` and the block step's `.exit` must be 0 with its archive present, or the driver stops. Each auxiliary step needs exit 0 and an archive for its analyzer; otherwise it is logged and the analysis exit is 1. |
| 4 | An altered manifest with the same IDs changed the estimate. | The manifest SHA-256 must be `de892a63…`. The labels file must match the inputs listing. |
| 5 | Extra or mislabelled directories passed. | Exact directory inventory; each summary's stream, engine and J/K must match its directory. |
| 6 | L5 records with L3 gates passed; functional, threads, cache and GPU4PySCF release were not checked. | Grid level from the summary (GQC `treutler(L)`, GPU4PySCF `grids.level`), method `wb97x` / `wb97x-rks` / `HYB_GGA_XC_WB97X`, four math-thread variables equal to 1, ledger cache mode `empty`, the per-process cache directory under `/tmp/gqc-remeasure-F-NAME/BLOCK/`, GPU4PySCF 1.9.3. ID-list and geometry hashes are checked against the inputs listing. |
| 7 | The warm-up check trusted the summary alone. | Exactly one returned warm-up record, first, with the manifest ID, and a matching summary. |
| 8 | An empty iteration sample crashed; `cycles = -1` counted as an iteration. | Negative sentinels are excluded and counted; empty samples give a null median. |
| 9 | Incomplete native route coverage exited 0. | `routes` writes the report and exits 1, as `final-route-report.py` does. |
| 10 | An empty paired label comparison crashed. | Empty comparisons give null range, RMS and maxima. |
| 11 | Paired label entries had an extra `n`. | Removed; `n` stays at the top level and under `programs`, as in the first measurement's file. |
| 12 | `combine` accepted incomplete or mixed-grid inputs. | Both blocks' inventories and the grid level are checked before the manifest or links are written. |

Codex also confirmed: the baseline analyzers, gates and caps match the first measurement's hashes; both estimate paths call the same `dataset_estimate` and matched exactly in the L3 replay; the label conventions reproduce the archived L3 file to round-off; the combined manifest gives 108 streams in bins `[13, 17, 21, 23, 19, 15]` and `Path.glob` follows the links.

Fault injections run after the fixes, on the NB3 rehearsal records with a one-stream manifest: a 143 return code, an extra directory, a missing warm-up record, a mislabelled engine and a wrong grid level each stop the driver with exit 5 and no estimate; a GQC record without the shared-gate field makes `routes` exit 1; an arm with no QC-passed record gives null paired statistics.
