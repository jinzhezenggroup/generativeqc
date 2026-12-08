**Addendum 22 (Claude): the re-measurement and extension Jobs on the entry-gate library.** First draft committed 2026-12-08 04:56:47Z (`0a40e007e`). Revised after an independent review of the launcher, in commits `caee8cac6` (05:14:28Z) through `0ae851042` (05:29:53Z); "about 05:40Z", written here first, was later than those commits and has been corrected. Both versions were written before the entry gate ended. Nothing in this addendum is submitted until the gate passes and the user confirms the paid Jobs.

## What is timed, and how

The measure re-measurement and the extension block follow the frozen measure protocol of 589b5c1 ([`PROTOCOL-wb97x-measure-draft.md`](../../PROTOCOL-wb97x-measure-draft.md)):
- **Structures:** the 60 measure streams and the 48 extension streams, 20 counted configurations per stream.
- **Arms:** four arms in the order `gqc:df,gpu4pyscf:df,gqc:direct,gpu4pyscf:direct`, rotated by stream index.
- **Per process:** one fresh process per stream and arm, empty kernel caches, one math thread (`THREADS=1`) and an uncounted warm-up (`WARMUP=1`).
- **Gates and caps:** the frozen gates `gates-measure-wb97x-l{3,5}-589b5c1.json` and caps `caps-measure-wb97x-l{3,5}-589b5c1.json`.
- **Extra steps in the measure Jobs:** `startup-empty` and `startup-warm` on the short tune inputs at both grids, and `threads-1` and `threads-8` at L3. The extension Jobs time only the block.

The goal registered three changes:
1. **Build.** Library `61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4` from F `5f8269e5c`, which is the entry-gate artifact. Each Job unpacks NB1's snapshot tar (`32a58230…`) at the same absolute path, `/tmp/gqc-entry-gate-on-F-5f8269e5c`. Before timing it checks:
   - the library SHA-256;
   - the config SHA-256 (`c1bb808a…`);
   - that the tar holds only `snapshot/`;
   - that the runtime sccache directory is new and empty;
   - that the native readback is byte-equal to NB1's (`d58bb609…`).

   On any mismatch the Job does not time.
2. **Worker:** `75930d71…`.
3. **Launch-environment receipt.** Every timed process goes through the registered `remote/launch_streams_checked.py`.

Further differences from the 589b5c1 Jobs, declared here:
- **Local disk for records, receipts and kernel caches.** While a step runs, its log, environment receipt, worker outputs and the per-process CuPy, runtime and JIT caches are under container-local `/tmp`, as in the entry gate. In 589b5c1 they were on shared storage. Each step is archived to shared storage without its caches when it ends.
  - This can change empty-cache whole-process times, and through them the start-up and one-time-compilation terms used for the dataset GPU-hours projection.
  - Steady per-call timing, which the throughput ratios use, is not expected to change.
  - The start-up terms of the two runs are compared with this difference stated.
- **Build files.** The library, source and stationary manifests are read from `/tmp`, as in the entry gate. In 589b5c1 they were read from shared storage.
- **Four Jobs in parallel instead of two.** The platform decides placement, which is recorded. One Job's end-of-step archive write (tens of MB) can overlap another Job's timing. This is recorded.

## Launcher

`bash run-remeasure-F.sh BLOCK LEVEL BATCH NAMES` (bash 4.4 or later).
- **Frozen inputs.** `remeasure-F/frozen/` is read-only. It holds:
  - the driver, worker and gates used by the gate;
  - `manifest-v3.json`;
  - the input checker;
  - the identity helpers `arm_exec.py` and `verify_build.py`;
  - NB1's readback.

  Its `SHA256SUMS` has sha `6757d351…`, which is hard-coded in the launcher. The launcher sha at the time of writing is `b397b889…`.
- **Input checks.** Block inputs are checked against the manifest: stream order, counted IDs, every coordinate hash, and the warm-up ID and coordinates. The short start-up inputs are checked as the first three protocol IDs of each tune stream.
- **Run-once slot.** Every check before timing writes to `attempts/NAME--BATCH`. Just before the first timed step, the launcher claims the run-once slot `timed/NAME` with `mkdir`, and stops if it already exists.
  - A failure before timing therefore does not use up the slot. It is recorded, and the retry needs a new batch label.
  - Timed steps that fail are not re-run.
- **Start barrier.** It counts only the names in `NAMES` under `barrier/BATCH` and waits up to 90 minutes.
  - If any Job in the batch fails before timing, the others stop waiting and exit without timing.
  - The GPU must be empty after the barrier.
- **Steps run in the background behind a TERM/INT trap.** If the platform kills the Job, the step in flight is archived with exit 143.
- **Rehearsal guard.** `REHEARSAL_*` variables are refused for measure and extension. The tune block is accepted only with a `rehearsal-*` name.

## Jobs

Four single-H100 Jobs share one batch label: `measure-l3`, `measure-l5`, `extension-l3` and `extension-l5`.
- **Platform settings:**
  - CQ-NexChem, 分布式训练空间;
  - the 589b5c1 compute group `开发区-H100-cuda13.2版本-183核` with 1 GPU / 20 CPU / 200 GiB;
  - the same image, `generativeqc-science-py311-cuda129:20261015`;
  - the highest allowed priority. The 589b5c1 Jobs requested 4, and the platform read it back as 20 NORMAL. The value is read back again after submission;
  - `--public-path-mount-mode 0`, `--no-auto-fault-tolerance` and `--no-enable-notification`, as in 589b5c1.

  The command is `bash $K/run-remeasure-F.sh BLOCK LEVEL BATCH measure-l3,measure-l5,extension-l3,extension-l5`. 589b5c1 ran its launcher with `sh`; this launcher needs `bash`. The CLI has no maximum-runtime option.
- **Cost estimate,** based on 589b5c1, the entry-gate ratios and the block sizes: about 5–7 H100 hours per measure Job and 4–6 per extension Job, roughly 20–26 H100 card-hours in total. Wall time is about 7 hours.

### Amendment (committed 2026-12-08 07:06:24Z as `77a0d4466`, after the user's go-ahead at 07:00:47Z; "about 07:10Z", written here first, was later than the commit): run on dedicated notebooks, not Jobs

**Why.** The live `resources policy` of 分布式训练空间 reclaims a Job whose GPU utilization stays below 40% for 3 h. The rule for notebooks is below 15% for 3 h, or a runtime above 18 h. The platform does not document how utilization is averaged.

The pooled nvidia-smi samples (200 ms) show what changed:
- In 589b5c1, the measure steps averaged 47.4% (L3) and 48.4% (L5).
- On F, the entry-gate tune grids averaged 32.5% (L3) and 33.5% (L5) (`remeasure-F/prep/gpu-util-tune-F.json`). Per arm, GenerativeQC Direct runs at about 90%, GenerativeQC DF at 39–51%, and the GPU4PySCF arms at 15–18%.
- Because GenerativeQC got faster, GPU4PySCF now fills about three quarters of the wall time.

A 5–7 h Job is therefore at real risk of reclamation during timing, and the run-once rule would then lose that block and grid. A notebook clears its 15% rule at this load.

**Same platform settings as the Jobs.** The four notebooks run in 分布式训练空间 under CQ-NexChem, with the same settings as the 589b5c1 Jobs:
- compute group `开发区-H100-cuda13.2版本-183核`;
- base image `generativeqc-science-py311-cuda129:20261015`. A notebook that the idle rule has stopped is restarted from a stopsave image of its previous container. Such an image is the base image plus that container's later changes, including `/tmp`. The base image is what `notebook status` prints. The image a run actually used is the last "Successfully pulled image" event of its notebook, which is recorded in the launch receipts. NB4 and NB5 run the base image. NB2 runs `…:stopsave-gqc-dft-t1x-wb97x-1207b-dcede-20261208040026`. The entry gate's NB1 and NB2 runs also used stopsave containers. Each run's `container-baseline.json` records the CUDA and CuPy variables its container carries;
- 1 GPU / 20 CPU / 200 GiB;
- requested priority 4, read back as NORMAL.

Each notebook runs the same launcher, command and batch barrier, started with `nohup … < /dev/null`. Only the way the run is launched changes. The entry gate also ran on these notebooks.

**Placement and runtime windows.** Each notebook's 18 h window counts from its last container start (UTC):

| Run | Notebook | Node | Window ends |
| --- | --- | --- | --- |
| `measure-l5` (longest, about 7 h) | NB4 `gqc-dft-t1x-wb97x-1208d`, new | gpu096 | 12-09 01:05Z |
| `measure-l3` | NB1 | gpu547 | 19:26Z |
| `extension-l3` | NB3 | gpu046 | 19:15Z |
| `extension-l5` | NB2 | gpu139 | 19:13Z |

NB1–NB3 last started at 01:13–01:27Z. NB4 was created at 07:05Z. All runs are expected to end at least 3 h before their window closes.

**Before launch.** On NB1–NB3, the existing `/tmp/gqc-entry-gate-on-F-5f8269e5c` is renamed aside, so that each run extracts the snapshot afresh, as a Job would. During the runs, the notebooks run nothing else. The notebook keeper only queries status every 5 minutes, and restarts a notebook only if it is STOPPED or FAILED.

**Idle clocks at launch** (added after the paper session's check, about 07:20Z). The notebook rule really stops notebooks. NB2, NB3 and NB1 were stopped by it on 12-07 at 20:08Z, 20:51Z and 22:04Z, and the keeper restarted them at 01:13–01:27Z. The record so far argues against a trailing 3 h mean:
- NB3 was idle from 02:37Z to 05:15Z.
- It then ran the 12-minute rehearsal, and has been idle since 05:27Z.
- It was still RUNNING at 07:13Z.

Under a trailing 3 h mean it would have been recycled at about 05:37Z. The rule therefore behaves like a below-15% clock that GPU activity resets. Each notebook's clock runs from its last GPU work or container start:

| Notebook | Clock started | 3 h reached at |
| --- | --- | --- |
| NB1 | 04:47Z | 07:47Z |
| NB3 | 05:27Z | 08:27Z |
| NB4 | 07:05Z | 10:05Z |
| NB2 | end of dev L5 | +3 h |

On each notebook, the GPU work of a run begins within about 10 minutes of launch, after the checks and the barrier. Launch rules:
- No run starts on a notebook with less than 45 minutes left on its clock. A notebook that the rule recycles is restarted by the keeper, as before. The launch then waits until that notebook is RUNNING again.
- No notebook is stopped on purpose. That would need the user's permission.
- Immediately before launch, each notebook's status, node, container start and last stop event are read and recorded with the run receipts. The table above is updated if a node or window changes.

**Placement change for an earlier launch** (about 07:20Z). At about 07:17Z the user asked to start directly.
- NB3's clock reaches 3 h at 08:27Z, so NB3 could not take a launch soon after the gate (about 08:20Z).
- A fifth notebook, NB5 `gqc-dft-t1x-wb97x-1208e`, was therefore created. It reached RUNNING at 07:18:20Z on qb-prod-gpu027, in the same group with the same base image (pulled as `…:20261015`), quota and priority (4, read back as NORMAL). Its 18 h window ends 12-09 01:18Z.
- `extension-l3` moves to NB5. NB3 becomes the spare and runs nothing during the measurement.
- The other placements are unchanged:
  - `measure-l5` on NB4;
  - `measure-l3` on NB1, after the rule has recycled it and the keeper has restarted it, or if it otherwise meets the 45-minute rule;
  - `extension-l5` on NB2, after dev L5.

**Launch (2026-12-08).**
- **Gate:** passed at 08:10:10Z, gate branch `959276ed9`.
- **Batch `20261208a`, first three runs, launched 08:10:41–08:10:46Z:**

  | Run | Notebook | Node | Image |
  | --- | --- | --- | --- |
  | `measure-l5` | NB4 | gpu096 | base |
  | `extension-l3` | NB5 | gpu027 | base |
  | `extension-l5` | NB2 | gpu139 | stopsave `…-1207b-dcede-20261208040026` |

- **`measure-l3` moves to NB6.** The paper session's per-minute metrics put the recycle about 210 minutes after a notebook's last sample at or above 15%. For NB1 that is about 08:17Z, inside the launch window. So `measure-l3` moves to a sixth notebook, NB6 `gqc-dft-t1x-wb97x-1208f` (base image), created at about 07:56Z.
- **NB6 was queued.** It stayed PENDING under the platform's limit of 5 running notebooks per user. NB1 began its stopsave commit at about 08:12Z.
- **Keeper restarts held for the spares.** From 08:12:37Z the keeper restarts only NB2, NB4, NB5 and NB6. NB1 and NB3 are not restarted, so they cannot take NB6's slot. Restarts are allowed, not required.

**Cost.** The notebooks stay open regardless, so the only extra card time is NB4's.

## Before submission

1. The entry gate passes on all four grids, and the complete four-grid frozen reduction is committed.
2. **Extension inputs: done** on 2026-12-08, 05:12:24–05:12:33Z, on NB3.
   - The registered exporter `prep/make_inputs.py` (sha `81deebd3…`) wrote them from the pinned Transition1x.h5 to `inputs/t1x-v3-extension`. It checks every coordinate block against the manifest.
   - The input checker then found 48 streams and 960 counted structures.
   - The file inventory is in `remeasure-F/prep/`.
   - No extension structure has been computed.
3. **Launcher rehearsal on NB3, tune block only: done** 05:15–05:27Z, see `remeasure-F/rehearsal-nb3/NOTE.md`.
   - First, NB3's existing snapshot directory, left from the requalification, is moved aside.
   - The rehearsal runs at L3 with `REHEARSAL_STREAMS` set to one tune stream, `REHEARSAL_SHORT_STREAMS` set to one short stream, and a one-name batch.
   - It must show adoption and identity, the environment receipt, the step archives, the ledger lines and the barrier.
   - It must also show that a second launch with the same name is refused at the run-once slot.
4. **Re-checks:** origin/master is re-fetched and recorded, and GPU4PySCF releases are checked again.
5. **Quiet period.** From submission until all four Jobs end, the three notebooks run no GPU work, and no session of this project does bulk shared-storage I/O. The paper and HORM sessions are told the actual start and end times.
6. **The user confirms the paid Jobs.**

## After the Jobs

The frozen reduction runs separately for each block and grid:
- `stream_analyze`, the registered estimator;
- `engine_agreement`, for caps and exceedances;
- fallback accounting, from the worker's untraced selection fields;
- the label comparison.

The output follows the layout of `t1x-wb97mv-h100-20261203`. At the paper session's request (about 05:20Z), these items are added for each block and grid:
1. **`dataset_hours`**, with the steady, start-up-warm and compilation terms. The local-`/tmp` difference above is stated next to it.
2. **Device memory per arm:** the maximum of the worker's `device_memory_mib_after` and `gpu_memory_used_mib_after`, with GPU4PySCF included. It also states whether any retention, such as the #3575 retained DF erf fallback, shows up.
3. **An activity record for the four Job windows,** in the form of `measure/activity-wb97x-589b5c1.json`. It covers this project's sessions and notebooks and the other platform activity that can be observed. Activity by the user's own Codex sessions and by njzjz-bot is described as unknown.
4. **The full ADDENDUM7a §3 route counters per arm,** from the untraced fields:
   - A per owner;
   - for C, the SCF tile, force tile, Vxc provider and descent;
   - the #3577 Direct geometry-only erf count;
   - the #3575 retained DF erf count;
   - the split between outside-envelope and declined.

   They come with the median SCF iterations and the `occupied_xc_provisional` count per arm.

The paper session is told the actual start and end time of each Job. The combined 108-stream estimate is a separate file. The final goal is decided on the measure block alone. The final measurement is published together with the first measurement, as `GOAL-wb97x-round2.md` describes.
