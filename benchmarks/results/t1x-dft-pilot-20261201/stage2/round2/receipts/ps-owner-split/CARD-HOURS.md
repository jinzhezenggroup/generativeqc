# Round 2 H100 windows

Source `wb97x-20261203/windows.txt`. One card per window. Elapsed notebook uptime is separate.

| Stage | Start UTC | End UTC | Node | Exit | Seconds | Card-hours |
| --- | --- | --- | --- | ---: | ---: | ---: |
| build-base-12b414d | 2026-12-06T06:53:21Z | 2026-12-06T07:38:18Z | qb-prod-gpu100 | 0 | 2697 | 0.7491666667 |
| d0 | 2026-12-06T07:38:27Z | 2026-12-06T07:40:04Z | qb-prod-gpu100 | 0 | 97 | 0.0269444444 |
| f-probe | 2026-12-06T07:40:04Z | 2026-12-06T07:40:23Z | qb-prod-gpu100 | 0 | 19 | 0.0052777778 |
| f5a | 2026-12-06T07:40:23Z | 2026-12-06T07:42:00Z | qb-prod-gpu100 | 0 | 97 | 0.0269444444 |
| f6 | 2026-12-06T07:42:00Z | 2026-12-06T07:44:31Z | qb-prod-gpu100 | 0 | 151 | 0.0419444444 |
| r5 | 2026-12-06T07:44:31Z | 2026-12-06T07:45:19Z | qb-prod-gpu100 | 0 | 48 | 0.0133333333 |
| packed-single | 2026-12-06T07:45:19Z | 2026-12-06T07:46:05Z | qb-prod-gpu100 | 0 | 46 | 0.0127777778 |
| build-direct-xc-e076074 | 2026-12-06T07:46:29Z | 2026-12-06T07:47:10Z | qb-prod-gpu100 | 0 | 41 | 0.0113888889 |
| build-df-exact-lr-0d1f7ea | 2026-12-06T07:47:10Z | 2026-12-06T08:05:05Z | qb-prod-gpu100 | 0 | 1075 | 0.2986111111 |
| qualification-direct-xc | 2026-12-06T08:05:19Z | 2026-12-06T08:05:21Z | qb-prod-gpu100 | 1 | 2 | 0.0005555556 |
| qualification-df-exact-lr | 2026-12-06T08:05:22Z | 2026-12-06T08:05:27Z | qb-prod-gpu100 | 1 | 5 | 0.0013888889 |
| qualification-direct-xc | 2026-12-06T08:06:09Z | 2026-12-06T08:14:40Z | qb-prod-gpu100 | 0 | 511 | 0.1419444444 |
| qualification-df-exact-lr | 2026-12-06T08:14:41Z | 2026-12-06T08:20:10Z | qb-prod-gpu100 | 0 | 329 | 0.0913888889 |
| ps1-packed-single | 2026-12-06T08:24:59Z | 2026-12-06T08:58:51Z | qb-prod-gpu100 | 0 | 2032 | 0.5644444444 |
| build-f1-1be7199 | 2026-12-06T09:00:32Z | 2026-12-06T09:18:22Z | qb-prod-gpu100 | 0 | 1070 | 0.2972222222 |
| f1 | 2026-12-06T09:19:52Z | 2026-12-06T09:37:40Z | qb-prod-gpu100 | 0 | 1068 | 0.2966666667 |
| build-d1-alpha-93c4fa3 | 2026-12-06T09:38:55Z | 2026-12-06T09:42:00Z | qb-prod-gpu100 | 0 | 185 | 0.0513888889 |
| d1-alpha | 2026-12-06T09:43:57Z | 2026-12-06T09:45:04Z | qb-prod-gpu100 | 0 | 67 | 0.0186111111 |
| build-d1-beta-2f8c4b2 | 2026-12-06T09:50:52Z | 2026-12-06T09:52:11Z | qb-prod-gpu100 | 0 | 79 | 0.0219444444 |
| d1-beta | 2026-12-06T09:55:32Z | 2026-12-06T10:39:05Z | qb-prod-gpu100 | 0 | 2613 | 0.7258333333 |
| build-ps-owner-split-3d570e0 | 2026-12-06T10:47:56Z | 2026-12-06T10:49:33Z | qb-prod-gpu100 | 0 | 97 | 0.0269444444 |
| ps-owner-split | 2026-12-06T10:50:21Z | 2026-12-06T12:35:24Z | qb-prod-gpu100 | 0 | 6303 | 1.7508333333 |
| **Total** | | | | | **18632** | **5.1755555556** |

The platform reported 5h 43m of notebook uptime at 12:36:06Z.
[Notebook receipt](notebook-checkpoint.txt)

The C1 timing total was 14.8661111111 card-hours. Its combined stages are
shown here for the carried round-1 record.
[Prior totals](../../notebook-prep/pre-round2-hours.json)

| C1 stage | Seconds | Card-hours |
| --- | ---: | ---: |
| [df-fitted-combined](../../../phase-b/resume/receipts/c1-df-fitted-combined/df-fitted-combined.window) | 1921 | 0.5336111111 |
| [df-combined](../../../phase-b/resume/receipts/c1-df-combined/df-combined.window) | 1577 | 0.4380555556 |
| [direct-combined](../../../phase-b/resume/receipts/c1-direct-combined/direct-combined.window) | 4970 | 1.3805555556 |
