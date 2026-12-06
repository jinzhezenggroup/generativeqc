# D9 L5 sensitivity

The registered relative reducer reproduces D9's equivalent fitted fraction
with zero added saving. The design calculation on qz then adds the same
paired-median saving to every fitted control. It keeps the Automatic samples
and the measured exact endpoints fixed. The equivalent uniform fraction
`x` uses the same fixed C1 exact inputs as the registered margin definition.
[D9 decision](../packed-planner-xc/decision/projection.json) · [Sizing data](sizing.json)

| Additional fitted paired saving per control (ms) | Relative x (%) |
| ---: | ---: |
| 0 | 14.3039 |
| 5 | 14.6191 |
| 10 | 14.9337 |
| 20 | 15.5625 |
| 30 | 16.1917 |
| 40 | 16.8203 |

The model crosses the 14.62994% threshold between 5.1660 and 5.1758 ms
of uniform hypothetical saving. This is a sensitivity check. The request for an
additional 30 ms of resolved mean L5 saving still applies. [Sizing data](sizing.json)

| Atom-count bin | Tune stream weight (%) | Development stream weight (%) | Model development fitted-work share (%) | D9 paired fraction (%) | Change in x (percentage points) per +1 ms in this bin |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.198 | 3.956 | 3.043 | 10.421 | 0.00302 |
| 1 | 14.616 | 14.593 | 12.433 | 14.810 | 0.00933 |
| 2 | 24.647 | 24.811 | 23.691 | 14.820 | 0.01635 |
| 3 | 29.249 | 29.491 | 28.507 | 16.631 | 0.01578 |
| 4 | 19.040 | 19.115 | 22.318 | 12.946 | 0.01333 |
| 5 | 8.251 | 8.035 | 10.008 | 18.896 | 0.00488 |

Bins 2 and 3 carry the most fitted work and the largest local sensitivity.
Bin 0 has the lowest fitted fraction and small weight. Bin 4 has the
second-lowest fraction, with about 22% of the model's fitted work.
[Sizing data](sizing.json)
