# Declared comparison

**L5 misses the deciding relative margin by 0.32606161 percentage points.**
The declared arm cleared the three projected criteria at both levels.
The two calibrations agreed on all three criteria, so the conditional
tune-stream A/B did not trigger. The absolute L5 margin is a sensitivity
result. [Full model output](projection.json)

| Level | Calibration | Projected tune point | Projected tune lower | Projected development point | Development 95% interval | Fitted x | Required x |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| L3 | Relative | 1.4012346768 | 1.3374936630 | 1.3533540835 | [1.3341823409, 1.3723330299] | 17.51337684% | 14.15639297% |
| L3 | Absolute | 1.5977971504 | 1.5251146712 | 1.5335848768 | [1.5055504845, 1.5616264466] | 27.74440532% | 14.15639297% |
| L5 | Relative | 1.3209141432 | 1.2854558175 | 1.2922977289 | [1.2817015714, 1.3029551628] | 14.30388117% | 14.62994278% |
| L5 | Absolute | 1.4000955457 | 1.3625116919 | 1.3670963726 | [1.3536890332, 1.3805602681] | 19.08929740% | 14.62994278% |

The model gives zero uncovered stream-cost weight at both levels for
275 tune and 3,600 counted development configurations. The cold paired
effect supplies the fitted bin credit. The measured cold exact endpoints
supply the exact cost. The x comparison holds the C1 exact inputs fixed.

| Level | Route | N | Automatic mean s | Declared mean s | Mean paired saving ms | Mean paired spread ms | Resolved | Pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | Fitted | 8 | 1.207007244 | 0.964763095 | 245.917263 | 36.998149 | 8 | 24 |
| L3 | Exact | 13 | 2.458179756 | 2.359765826 | 100.019683 | 78.185407 | 9 | 55 |
| L5 | Fitted | 8 | 1.682784347 | 1.400859602 | 276.808156 | 43.438501 | 8 | 25 |
| L5 | Exact | 13 | 2.960697953 | 2.863598938 | 94.881981 | 99.884322 | 9 | 59 |

The endpoint columns are means of per-case medians. The saving is the
mean of the paired medians. The readback verified all 163 cold pairs and
368 commands against the raw archive, including launch alternation, flags,
the frozen caps and gates, route, convergence, iterations and physical
Fock counts. [Per-control medians](PAIRS.tsv) · [Archive readback](paired-readback.json)

The pushed declaration is `64e251ae02301ac427f1e6168b8bb5754af84537`,
committed at 17:27:21Z. Timing started at 17:27:50Z and ended at
18:01:28Z. Its arm uses N′ + F4 with 8,192-point SCF XC followed
by a matched force tile. The fallback remained at 4,096 / 1,024.
[Declaration](../declared-arm.json) · [Recorded commit time](declared-git.txt) · [Window](window)
