# dft-t1x session activity during batch 20261208a (for the activity record)

Shared-storage reads all went through `ssh qz` = CPU notebook `cpu-notebook` (CQ-NexChem, CPU资源空间), never through the timed GPU notebooks. Copies used `rsync -a --bwlimit=2000` (KB/s). Analyses ran locally on the Mac (scratchpad estimator venv); nothing ran on qz besides the reads below.

| UTC (bracketed by tool calls) | Where | What | Size |
| --- | --- | --- | --- |
| every 10 min from 08:22:33 | CPU notebook via ssh | watcher: read `attempts/*--20261208a/*.exit` | bytes |
| 08:28:07 | platform API | account activity snapshot (notebook/job/hpc lists) | - |
| 09:07:4x-09:08 | NB6, NB4, NB5, NB2 via `notebook exec` (JupyterTerminal) | in the timed containers: `ls`, `cat */records.jsonl \| wc -l`, `stat`, one `nvidia-smi` query, on local /tmp | local reads ~MB each |
| 11:07:3x | same four notebooks | same counters (no nvidia-smi) | local reads ~MB each |
| 11:42 | same four notebooks; then NB6 and NB5 | same counters; then `stat` of summary.json mtimes | local reads |
| 12:4x | CPU notebook | `du`, `ls` of attempts/extension-l3 | metadata |
| 12:43:40-12:44:14 | CPU notebook -> Mac | rsync attempts/extension-l3--20261208a (3.4 MB) and inputs/t1x-v3-extension/labels.json (1.0 MB), sha256sum of that labels.json on qz | 4.4 MB + 1.0 MB hashed |
| 12:44:16 | Mac | extension-l3 analysis | - |
| 12:46:28 | Mac -> GitHub | push bef5978ad..ef17fe3c0 (scripts) | - |
| 12:53:55-12:54:07 | CPU notebook -> Mac | rsync attempts/extension-l5--20261208a (3.4 MB) | 3.4 MB |
| 12:54:09 | Mac | extension-l5 analysis | - |
| 12:55 | platform API | `notebook metrics/events/lifecycle` for NB5 (collector test) | - |
| 13:07 | NB6, NB4 via `notebook exec` | counters as above | local reads |
| 13:34:2x-13:34:43 | CPU notebook | `ls`/`du` of inputs/t1x-v3; `sha256sum` of geometries.json, labels.json, measure-streams.txt, ids/*.txt (3.1 MB read on qz) | 3.1 MB |
| 13:34:43-13:34:55 | CPU notebook -> Mac | rsync inputs/t1x-v3/labels.json (1.6 MB), attempts/measure-l3--20261208a (4.5 MB) | 6.1 MB |
| 13:35:21 | Mac | measure-l3 block analysis | - |
| 13:54:4x-13:55:00 | CPU notebook -> Mac | `ls` + rsync attempts/measure-l5--20261208a (4.5 MB) | 4.5 MB |
| 13:55:11 | Mac | measure-l5 block analysis | - |

Timed steps running at those times: measure-l3 block until 13:26:59, then startup-empty/startup-warm on NB6; measure-l5 block until 13:51:31, then startup-empty on NB4; extension-l5 block until 12:48:34 on NB2.
| 14:36:03 | CPU notebook -> Mac | rsync attempts/measure-l5--20261208a after its job ended | ~5 MB |
