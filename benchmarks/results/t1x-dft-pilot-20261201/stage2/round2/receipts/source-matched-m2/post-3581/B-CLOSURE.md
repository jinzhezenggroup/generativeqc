# B′ is subsumed by #3583

The compared production tree is `69798d3c0` on `2d8e0b596`. The
[42-control table](qualification-analysis/B/B-panel-comparison.tsv)
contains the observed and predicted widths for both consumers.
All 16 reachable control-levels match. The other
26 use the exact erf correction after a fit
refusal, so neither fitted panel exists.

| Grid | 376-column spectral and force panel | 512-column spectral and force panel |
| --- | ---: | ---: |
| L3 | 1 | 7 |
| L5 | 1 | 7 |

On the admitted occupied spectral path, #3583 takes
`min(512, panel_capacity)` and clips it to the auxiliary extent in
`src/scf/cuda/df_gradient_bridge.cu:1734–1742`. It passes that same
tile to the rank-deficient derivative consumer at lines 1846–1851.
B′ selected the same cap in its A-admitted packed-erf branch. The
conservative workspace quote from the live headroom leaves at least
1,277 columns on every reached control before clipping to the
auxiliary extent. No shell, ledger or allocation retreat was recorded.

The existing #3583 path remains the implementation. B′ stays unopened.
