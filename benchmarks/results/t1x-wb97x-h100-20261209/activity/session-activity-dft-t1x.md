# dft-t1x session activity during batch 20261209a (for the activity record)

Every shared-storage read went through `ssh qz`, the CPU notebook `cpu-notebook` (CQ-NexChem, CPU资源空间). None went through the timed GPU notebooks, and no command was run inside a timed container after launch. Analyses ran locally on the Mac.

| UTC (between tool calls) | Where | What | Size |
| --- | --- | --- | --- |
| 00:46:36–00:46:42 | NB4, NB6, NB5, NB2 via `notebook exec` | `launch-on-notebook-G.sh` (before the timed steps) | - |
| 00:47–00:48 | CPU notebook via ssh | watcher: `ls` of `barrier/` and `timed/`, `steps.log`, every 20 s until all four slots were claimed | bytes |
| 00:48–00:49 | CPU notebook via ssh | read `barrier.txt`, `*.started`, `build-identity.exit`, a `cmp` of the four readbacks, and the tail of the window ledger | bytes |
| 00:4x | CPU notebook → Mac | rsync of NB5 build receipts and pre-launch logs (`remeasure-G/NB5/build`, 84 KB) | 84 KB |
| from 00:4x, every 5 min | CPU notebook via ssh | watcher: read `attempts/*--20261209a/{job.finished,job.exit,*.exit}` | bytes |
| 00:49:59 | platform API | account activity snapshot (notebook, job and HPC lists) | - |
| 02:00:4x | CPU notebook via ssh | `ls` of the four `attempts/*--20261209a` directories (file names only) | - |
| 02:02:43 | CPU notebook via ssh | `cat` of `attempts/measure-l3--20261209a/job-context.txt` (657 B) and `frozen/SHA256SUMS` (1,754 B), for a local tool test | 2.4 KB |
| every 5 min | platform API | keeper: notebook status list; it restarts a run notebook only if it is stopped (no restart in the window; the last was at 00:36:58, before launch) | - |
| 02:0x–02:2x | Mac, GitHub | local edits and one local commit (no push); `gh pr view` of PR #3608 (read) | - |
| 04:00 | Mac | local process check of the watcher and keeper | - |

Timed steps ran from 00:47:03 to 07:08:39. Nothing was pushed to GitHub in the window.

After the window (all four jobs had ended at 07:08:40):

| UTC | Where | What | Size |
| --- | --- | --- | --- |
| 07:10:24 | CPU notebook via ssh | watcher's last poll (ALL_FINISHED) | bytes |
| 07:10:31 | platform API | account activity snapshot at the end | - |
| 07:10:4x | CPU notebook via ssh | barrier, step start/finish/exit receipts and `du` of the four attempt directories | bytes |
| 07:11 | CPU notebook → Mac | rsync of the four `attempts/*--20261209a` directories (19.9 MB, `--bwlimit=2000`) and `frozen/SHA256SUMS` | 19.9 MB |
| 07:12–07:20 | Mac | frozen analysis, combined estimates, comparison with F | - |
| 07:2x | platform API | `notebook metrics/events/lifecycle` for the four run notebooks | - |
| 07:2x | CPU notebook via ssh | dated lines of the three window ledgers since 2026-12-08T14:40:33Z | bytes |
