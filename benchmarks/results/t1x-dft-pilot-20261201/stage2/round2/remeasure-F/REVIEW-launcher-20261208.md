# Independent review of the re-measurement launcher (2026-12-08)

An Opus 5.5 subagent reviewed the first draft of `run-remeasure-F.sh` and `verify-block-inputs.py` at commit `0a40e007e`. It worked from the files alone and compared them with the launcher that ran 589b5c1 and with the protocol.

- **Original launcher.** The local `remote/run_h100_measure_v2.sh` (sha `e845e932…`) is a later edit. The script that ran 589b5c1 is sha `ba75551a…` at `b43d35d06`. That later edit only added the launch receipt and a preflight `check`.
- **Findings and dispositions** (by finding number):

| # | Finding | Disposition |
| --- | --- | --- |
| 1 | The short start-up inputs fail the full-block ID check, so both measure Jobs would stop before timing. | Confirmed on qz: the strict check fails, as predicted. Fixed with `--short-of`, which requires the first three protocol IDs of each stream, together with the hash checks. On qz: tune 275/275 and short 36/36 pass. |
| 2 | Under `pipefail`, the context step fails when no `INSPIRE_JOB_*` or `CUDA_VISIBLE_DEVICES` variable is set. | Fixed with `\|\| true`. |
| 3 | Any failure before timing used up the run-once slot. | Fixed. Checks write to `attempts/NAME--BATCH`. The slot `timed/NAME` is claimed with `mkdir` just before the first timed step. |
| 4 | The tar checksum file might use `sha256sum` format. | Not a defect: the file holds the bare hash. The launcher now hard-codes the hash `32a58230…`. |
| 5 | A killed Job loses the step that is running. | Fixed. Each step runs in the background with `wait`, and a TERM/INT trap archives the running step with exit 143. The CLI has no maximum-runtime option, and auto fault tolerance is set off. |
| 6 | The barrier counted stale or rehearsal markers and continued silently on timeout. | Fixed. Markers live under `barrier/BATCH`, and only the names in `NAMES` count. Timeout (90 min) or a peer's failure before timing stops the Job without timing. |
| 7 | `/tmp` capacity was not checked. | The 589b5c1 measure step totalled 1.9 GB including caches. The launcher now requires at least 20 GB free on `/tmp` and records `df` before and after. |
| 8 | The receipt and the step log were written to shared storage during timing. | Moved under container-local `/tmp` and archived with each step. |
| 9 | The tar could prefill the runtime sccache. | Not the case, since the tar holds only `snapshot/`. The launcher now checks that `$GW` contains exactly `runtime-sccache` (new) and `snapshot`. |
| 10 | Most frozen inputs were not pinned. | Fixed. `frozen/` is read-only, and its `SHA256SUMS` digest (`6757d351…`) is hard-coded in the launcher. The identity helpers were copied into `frozen/build/`. |
| 11 | The warm-up structure was not checked against the manifest. | Fixed. The warm-up ID and its coordinate hash are now checked. |
| 12 | Rehearsal variables were not refused in production. | Fixed. `REHEARSAL_*` is refused for measure and extension. The tune block needs a `rehearsal-*` name. |
| 13 | Invocation hazards. | Fixed. The launcher requires bash 4.4 or later (NB3 has 5.1.16) and uses `${1+"$@"}`. The Job command is `bash …`. The rehearsal runs on NB3 after its existing snapshot directory is moved aside. |

- **Timing differences** that the review found and the first draft did not declare are now declared in addendum 22:
  - caches, records and build files on local disk;
  - four parallel Jobs instead of two.
- **Unchanged from 589b5c1, as the review confirmed:**
  - the per-step environment;
  - the arm order;
  - the extra steps per grid;
  - the inputs, gates and `G4P_CONV`;
  - the argv layout passed to `launch_streams_checked.py run`.
