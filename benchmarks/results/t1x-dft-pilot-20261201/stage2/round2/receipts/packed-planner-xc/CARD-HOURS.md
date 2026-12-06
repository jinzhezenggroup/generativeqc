# Addendum 9 H100 windows

All windows ran on qb-prod-gpu100 on a single H100. The start, stop
and exit fields match the shared windows ledger.

| Stage | 2026-12-06 start UTC | Stop UTC | Exit | Card-hours |
| --- | --- | --- | ---: | ---: |
| Direct off-vs-off repeat | 16:12:04 | 16:13:52 | 0 | 0.030000 |
| Stack build | 16:17:25 | 16:34:42 | 0 | 0.288056 |
| Engagement and numerical checks | 16:35:51 | 17:25:51 | 0 | 0.833333 |
| Declared comparison | 17:27:50 | 18:01:28 | 0 | 0.560556 |
| Tile attribution | 18:02:23 | 18:54:26 | 0 | 0.867500 |
| Dense F4 attribution | 18:55:00 | 19:12:03 | 0 | 0.284167 |
| Addendum 9 total | | | | 2.863611 |
| Round 2 total | | | | 10.979444 |

At the 19:12:58Z checkpoint, the platform reported 44,430 seconds of uptime.
The elapsed time from the recorded 06:52:17Z start was 12 h 20 min 41 s.
The work cutoff at 00:30Z had 5 h 17 min 02 s remaining. The runtime
cutoff at 00:52:17Z had 5 h 39 min 19 s remaining.
[Exact arithmetic](hours.json) · [Combined Round 2 ledger](round2-windows-add9.tsv) · [Notebook status](notebook-checkpoint.json)

The separate C1 ledger still totals 14.8661111111 card-hours, including
df-fitted-combined 0.5336111111, df-combined 0.4380555556 and
direct-combined 1.3805555556. [Prior itemization](../both-packed-stack/CARD-HOURS.md)
