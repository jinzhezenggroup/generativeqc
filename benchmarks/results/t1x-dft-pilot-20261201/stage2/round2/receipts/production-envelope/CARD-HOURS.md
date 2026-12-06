# Addendum 11 H100 windows

All six windows ran on `qb-prod-gpu100` and exited 0.
The earlier windows remain in the [Round 2 ledger](../resident-four-jet/CARD-HOURS.md).

| Stage | Start UTC | End UTC | Seconds | Card-hours |
| --- | --- | --- | ---: | ---: |
| Fresh master build | 21:18:38 | 21:22:01 | 203 | 0.056389 |
| Combined build | 21:22:01 | 21:43:22 | 1,281 | 0.355833 |
| Automatic engagement | 21:43:31 | 21:53:43 | 612 | 0.170000 |
| Synthetic negatives | 21:54:08 | 21:54:47 | 39 | 0.010833 |
| Direct controls | 21:55:00 | 21:57:12 | 132 | 0.036667 |
| Registered worker | 21:57:31 | 21:57:51 | 20 | 0.005556 |
| Addendum 11 | | | 2,287 | 0.635278 |
| Round 2 through Addendum 10 | | | 44,161 | 12.266944 |
| Round 2 through this checkpoint | | | 46,448 | **12.902222** |

The notebook was RUNNING at 21:58:03Z. Actual container uptime was 15:05:46. There were 2:31:57 left to the scheduled GPU work cutoff and 2:54:14 left to the platform runtime cap.
[Ledger extract](windows.tsv) · [Calculation](hours-add11.json) · [Status](notebook-checkpoint.txt)

The separate C1 ledger includes 0.533611 card-hours for `df-fitted-combined`,
0.438056 for `df-combined` and 1.380556 for `direct-combined`.
[C1 carryover](../ps-owner-split/CARD-HOURS.md)
