# Addendum 10 H100 windows

All windows ran on `qb-prod-gpu100`. The itemized ledger includes the
failed attempts. The tool status at 2026-12-06 21:03:59Z was RUNNING,
priority 4 (NORMAL), with reported actual uptime 51,091 seconds
(14 h 11 min 31 s). At that readback, 3 h 48 min 18 s remained to the
scheduled 00:52:17Z platform cap and 3 h 26 min 1 s remained to
the 00:30Z GPU cutoff. Uptime is separate from the charged windows.
[Status](notebook-checkpoint.json) · [Readback time](checkpoint-utc.txt)

| Stage | Start UTC | End UTC | Exit | Seconds | Card-hours |
| --- | --- | --- | ---: | ---: | ---: |
| D9 profile | 19:26:56 | 19:27:35 | 0 | 39 | 0.010833 |
| R1 build | 19:32:24 | 19:33:53 | 0 | 89 | 0.024722 |
| R1 initial engagement | 19:36:25 | 19:37:03 | 1 | 38 | 0.010556 |
| R1 engagement | 19:38:34 | 19:52:44 | 0 | 850 | 0.236111 |
| Compact Vxc initial build | 19:54:28 | 19:56:57 | 1 | 149 | 0.041389 |
| Compact Vxc verified build | 19:59:50 | 20:03:29 | 0 | 219 | 0.060833 |
| Compact Vxc engagement | 20:04:07 | 20:18:15 | 0 | 848 | 0.235556 |
| D10 deciding pairs | 20:21:40 | 20:53:37 | 0 | 1,917 | 0.532500 |
| D9 versus D10 attribution | 20:55:32 | 21:03:38 | 0 | 486 | 0.135000 |
| Addendum 10 | | | | 4,635 | 1.287500 |
| Round 2 through Addendum 9 | | | | 39,526 | 10.979444 |
| Round 2 through this checkpoint | | | | 44,161 | **12.266944** |

[Addendum 10 ledger](round2-windows-add10.tsv) · [Calculation](hours-add10.json) ·
[Earlier Round 2 windows](../packed-planner-xc/CARD-HOURS.md)

The earlier C1 ledger is separate. It includes 0.533611 card-hours
for `df-fitted-combined`, 0.438056 for `df-combined` and 1.380556
for `direct-combined`. [C1 carryover](../both-packed-stack/CARD-HOURS.md)
