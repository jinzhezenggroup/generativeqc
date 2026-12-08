**Addendum 22 (Claude): the re-measurement and extension Jobs on the entry-gate library.** Written 2026-12-08 at about 05:15Z, during development L5, before the entry gate is complete. Nothing in this addendum is submitted before the gate passes and the user confirms the paid Jobs.

## What is timed, and how

The measure re-measurement and the extension block follow the frozen measure protocol of 589b5c1 ([`PROTOCOL-wb97x-measure-draft.md`](../../PROTOCOL-wb97x-measure-draft.md)) unchanged:
- **Structures:** the 60 measure streams, 20 counted configurations per stream, and the 48 extension streams, also 20 per stream.
- **Settings:** four arms in the order `gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct`, rotated by stream index. Each stream and arm gets a fresh process with empty kernel caches, one math thread (`THREADS=1`), and an uncounted warm-up (`WARMUP=1`).
- **Gates:** the frozen gates `stream/gates-measure-wb97x-l{3,5}-589b5c1.json` and caps `caps-measure-wb97x-l{3,5}-589b5c1.json`.
- **Measure-Job extras,** as in 589b5c1: `startup-empty` and `startup-warm` on the short tune inputs at both grids, plus `threads-1` and `threads-8` at L3. The extension Jobs time only the block.

Exactly three things change, and the goal registered all three:
1. **Build.** Library `61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4` from F `5f8269e5c`, which is the entry-gate artifact. Each Job unpacks NB1's snapshot tar (sha in `snapshot-entry-gate-on-F.tar.sha256`) at the same absolute path, `/tmp/gqc-entry-gate-on-F-5f8269e5c`. Before timing it checks three things: the library SHA-256, the campaign config SHA-256 `c1bb808a…`, and the native readback, which must be byte-equal to NB1's. On any mismatch the Job does not time.
2. **Worker.** `75930d71…`, the registered worker for the gate, the re-measurement and the extension.
3. **Launch-environment receipt.** Every timed process goes through the registered `remote/launch_streams_checked.py`. It records each worker's effective `GENERATIVEQC_*`, `GPU4PYSCF_*`, `PYSCF_*`, `CUPY_*` and `CUDA_*` variables, and it stops on any variable that is not configured.

**Records.** Timed records are written to container-local disk. Each step is archived to shared storage only after the step ends, without its caches. This matches the entry gate, whose outputs were on local disk. In 589b5c1 the measure outputs were written to shared storage.

## Jobs

Four single-H100 Jobs run in parallel, one per block and grid: `measure-l3`, `measure-l5`, `extension-l3` and `extension-l5`.
- **Platform settings:** CQ-NexChem, 分布式训练空间, the same compute group and image as 589b5c1, and the highest allowed priority (read back after submission).
- **Command:** `run-remeasure-F.sh BLOCK LEVEL`.
- **Receipt directory.** Each Job first creates `remeasure-F/jobs/BLOCK-lLEVEL`. If that directory already exists, the Job exits without timing, so each block and grid can be timed only once.
- **Start barrier.** After its identity checks, a Job writes a ready marker. It waits for all four markers, for at most 45 minutes, before it times. That way no Job times while another is unpacking the 2.7 GB snapshot. The wait is recorded.
- **Cost estimate,** from 589b5c1, the entry-gate ratios, and the block sizes (60 and 48 streams): about 5–7 H100 hours per measure Job and 4–6 per extension Job, roughly 20–26 H100 card-hours in total. Wall time is about 7 hours.

## Before submission

1. The entry gate passes on all four grids, and the complete four-grid frozen reduction is committed.
2. **Extension inputs.** `inputs/t1x-v3-extension` is written by the registered `prep/make_inputs.py Transition1x.h5 manifest-v3.json OUT extension`, which checks every coordinate block against the manifest sha256. It is then checked again by `verify-block-inputs.py`.
   - No extension structure is computed before the Jobs.
   - This is the first time extension geometries leave the h5 file.
3. **Rehearsal of the launcher** on a notebook, using the tune block only, with one stream and one short stream, `BARRIER_JOBS=1`, at L3. It must show:
   - adoption and identity;
   - the environment receipt;
   - step archives;
   - ledger lines;
   - that a second launch with the same name refuses.
4. **Re-checks:** origin/master is re-fetched and recorded, and GPU4PySCF releases are checked again.
5. **Quiet period.** All three notebooks are idle, with no GPU work and no bulk shared-storage I/O, from submission until all four Jobs end. The paper and HORM sessions are told the actual start and end times.
6. **The user confirms the paid Jobs.**

## After the Jobs

The frozen reduction runs per block and grid: `stream_analyze` (the registered estimator), `engine_agreement` (caps and exceedances), `fallback_accounting`, from the worker's untraced selection fields, and `label_comparison`. The combined 108-stream estimate is a separate file. The final goal is decided on the measure block only. The final measurement is published together with the first measurement, as `GOAL-wb97x-round2.md` describes.
