# Addendum 12 H100 windows

UTC windows from the notebook ledger. Each row used one H100 on qb-prod-gpu100.
[Ledger extract](windows.tsv) · [Machine-readable totals](hours-add12.json)

| Stage | Start (UTC) | End (UTC) | Exit | H100 card-hours |
| --- | --- | --- | ---: | ---: |
| s2r1-round2-build-add12-master-a0db052 | 2026-12-06T22:10:48Z | 2026-12-06T22:31:08Z | 0 | 0.338889 |
| s2r1-round2-build-add12-combined-2dd4c24 | 2026-12-06T22:31:08Z | 2026-12-06T22:51:18Z | 0 | 0.336111 |
| s2r1-round2-add12-engagement | 2026-12-06T22:51:35Z | 2026-12-06T23:05:36Z | 0 | 0.233611 |
| s2r1-round2-add12-dense | 2026-12-06T23:05:56Z | 2026-12-06T23:06:21Z | 0 | 0.006944 |
| s2r1-round2-add12-worker | 2026-12-06T23:07:03Z | 2026-12-06T23:07:23Z | 0 | 0.005556 |
| s2r1-round2-add12-negatives | 2026-12-06T23:07:42Z | 2026-12-06T23:08:19Z | 0 | 0.010278 |
| s2r1-round2-add12-direct | 2026-12-06T23:08:36Z | 2026-12-06T23:10:49Z | 0 | 0.036944 |

Addendum 12 used 0.968333 H100 card-hours. The Round 2
total is 13.870556 H100 card-hours through this checkpoint.
[Prior Round 2 subtotal](../production-envelope/hours-add11.json)

The notebook was RUNNING at 2026-12-06T23:11:32+00:00, with 16 h 19 min 15 s
of container uptime. The remaining time to the GPU work cutoff was
1 h 18 min 28 s. The remaining platform runtime was
1 h 40 min 45 s. The final device check found an idle compute queue.
[Notebook status](notebook-checkpoint.txt) · [No active CUDA process](clean-boundary.txt)

The separate C1 totals include 0.533611 card-hours for df-fitted-combined,
0.438056 for df-combined and 1.380556 for direct-combined.
[C1 carry-forward](../production-envelope/CARD-HOURS.md)
