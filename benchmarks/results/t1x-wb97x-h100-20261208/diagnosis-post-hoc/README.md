# Post-hoc diagnosis of `t1x:C3H3NO3/rxn6966:201` (issue #3606)

**This diagnosis is post hoc.** It ran after the re-measurement's last timed step had ended (14:40:33Z on 2026-12-08), from 15:02Z to 15:24Z, on notebook `gqc-dft-t1x-wb97x-1208e`. It used build F's snapshot unchanged and computed no other measure-block or extension-block configuration. It changes no measured number, and the measure block was not re-measured. The defect and any fix are tracked in issue #3606. No fix is included in the timings of this directory.

`REPORT.md` is the report as committed in pilot commit `8a9f3f62835edc8e4ac2c6002f7b6e47a12d4ec0`. Sections 1–5 cover the reproduction, the converged state, the variant sweep, the relation to #3599 and the frontier-rotation probe. Every file of the diagnosis directory at that commit is published here, at the same relative path:
- `scripts/`: the scripts named in the report;
- `results/reproduce/`: the frozen-worker reproduction (`summary.json`, `records.jsonl` and the `nvidia-smi.csv` samples per arm, `runs.json` per run);
- `results/state3/`: `analysis.json` and the captured GenerativeQC densities with forces (`gqc-{df-l3,df-l5,direct-l5}.npz`, copied byte for byte);
- `results/variants/`: one JSON per variant;
- `results/rotation/`: the frontier-rotation probe;
- `ledger.txt` in each results directory, with the start and end of every step.

The logs the report mentions were never committed and are not published. Absolute paths are replaced by `${R}` or a named root, trailing whitespace is removed from text files, and `../records-manifest.json` lists the original SHA-256 of every file changed that way.

The main README states the exceedance and the measured numbers (S10) and this diagnosis (S11).
