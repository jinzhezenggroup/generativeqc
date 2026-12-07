# Compact fitted XC on the post-#3581 master

All 42 control-levels passed the frozen oracle, route and physical work checks
on both production builds. [Per-control qualification](qualification-analysis/QUALIFICATION.tsv)
and [Nsight launch census](trace-3581/LAUNCHES.tsv) are separate from the
untraced timing run.

| Arm | Source | Library SHA-256 | Native identity |
| --- | --- | --- | --- |
| M2 | `2d8e0b59608dc0cb9ea16e19874a2e7cf3af4d7e` | `51555ba1dd58f58d9ab82c7cf31432a61254a956e23d031f5934adcfaa010b3f` | `2c56756f5a70cb2dc9a673b65459f815a736867c7a613573d2cc6945b856c9ea` |
| C2 | `69798d3c041204aa57e4b3a1b9b49a287320cf2c` | `9e82ca9146df66679d3beed2b681e7cefb2e01156de08e6b851dee8e8ed5ce2c` | `9aa664a273363a915f5a68eed0ad1f1b79f6789df4bb6dfe012d3156b1ff8635` |

[Timing declaration](declared-timing.json) `7250e1c13b5261585ca9a7d8a2cca68048db8ad9` was verified on
origin at 2026-12-07T14:19:06Z with SHA-256 `742935a8488d84093156be795e272ab4fe6bd5d63e607dad84c38ad4e632863a`. The timing window
began at 2026-12-07T14:19:34Z. The adaptive repeat range was three to seven per case,
with the arm order rotated. The [pair table](analysis/PAIRS.tsv) preserves
the per-case median, spread and numerical deviations. Full energy and
force records are in [the paired archive](timing/paired-records.jsonl.gz).

| Role | Grid | Mean saving (ms) | Mean repeat spread (ms) | Cases above spread | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| fitted | L3 | 26.072248 | 20.049100 | 6/8 | PASS |
| fitted | L5 | 67.568739 | 15.983683 | 8/8 | PASS |
| exact | L3 | 3.380958 | 67.262060 | 0/13 | PASS |
| exact | L5 | 1.333527 | 56.804569 | 1/13 | PASS |

C′ PASS. Fitted requires a positive mean saving and at least five of
eight cases above their own repeat spread at each grid. Exact controls
require a mean no worse than minus their mean repeat spread.

| Role | Grid | Largest plain paired ∣ΔE∣ (Eh) | Largest plain paired ∣ΔF∣ (Eh/Bohr) | Largest oracle ∣ΔE∣ (Eh) | Largest oracle ∣ΔF∣ (Eh/Bohr) |
| --- | --- | ---: | ---: | ---: | ---: |
| fitted | L3 | 3.4106051e-13 | 9.1376129e-11 | 6.2402137e-09 | 4.6607311e-06 |
| fitted | L5 | 3.4106051e-13 | 5.9424465e-11 | 6.2398442e-09 | 4.796937e-06 |
| exact | L3 | 3.9790393e-13 | 3.5441372e-12 | 1.6228796e-10 | 5.1024745e-06 |
| exact | L5 | 3.9790393e-13 | 4.5951021e-12 | 1.6092372e-10 | 5.0651844e-06 |

B′ is subsumed by #3583. The [comparison](analysis/B-panel-comparison.tsv)
covers 42 control-levels. Both widths match at all
16 reachable fitted rows. There is no B′ PR.

C2's indexed provider ran on all 198 fitted builds in the
untimed qualification. Both arms used resident AO and staged DIIS. The
[CPU workflow receipt](C2-qz-final-core.json.gz) contains the pre-commit
and three shard passes. The [qz file-metadata note](qz-stat/RESULTS.md)
covers the one reproduced CI-harness failure and its same-head replay.

The [NB3 ledger](WINDOWS.tsv) accounts for
2.0342 card-hours on qb-prod-gpu404
from the first addendum-18 build through the comparison, including the
early reader exit. Notebook uptime through
2026-12-07T14:54:22Z was
8378 seconds
from 2026-12-07T12:34:44Z.
