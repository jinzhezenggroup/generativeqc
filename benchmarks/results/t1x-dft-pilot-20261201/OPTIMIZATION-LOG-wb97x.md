# Transition1x ωB97X optimization log

Throughput is GenerativeQC over GPU4PySCF 1.9.3 for QC-passed labels per
steady H100 hour. Brackets are paired 95% bootstrap intervals. Chains
are sampled → returned → converged → QC-passed, in order GQC DF,
GPU4PySCF DF, GQC Direct, GPU4PySCF Direct.

| Round | Build and library SHA-256 | PRs included in round | Kind | L3 DF | L3 Direct | L5 DF | L5 Direct | Chains at L3 and L5 | H100 card-hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | `7f27810`, `02fd5e4b73eefa0cb0a12e94a837984bf415c7fbdd1c4ca6d0ae6fc030ade45e` | None | Goal round (four arms) | 0.9866 [0.9506, 1.026] | 1.214 [1.121, 1.325] | 0.919 [0.9024, 0.9357] | 1.25 [1.141, 1.379] | 275→274→274→274 / 275→275→275→275 / 275→275→275→275 / 275→275→275→275 (each level) | 5.7739 |
| Round 1 diagnostics | Base `587886656`, `9afa9424eae53f6668d4248130cc1a5785ecdfb079e2d5e209f015495dc61e66` · A `9ffbd0862`, `8b39f7652e2146a4d537423ed93736ba5c639c71f685a954c83b0f0dc21f22e4` · B `d2f3825b6`, `f1bf17674ec95faf66c02933bf3fbf12634089a22cd7f1f79b4d16d4d7a92097` | None | Tune diagnostics | — | — | — | — | Repaired-frame checks and paired GQC endpoints | 5.3242 |
| Goal round 1 | `589b5c1`, `b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0` | #3509, #3520, #3522 | Goal round (four arms) | 1.12201 [1.07097, 1.17889] | 1.2675 [1.17761, 1.37391] | 1.11104 [1.08121, 1.1426] | 1.20155 [1.11291, 1.30584] | 275→275→275→275 / 275→275→275→275 / 275→275→275→275 / 275→275→275→275 (each level) | 6.1483 |

The card-hours are the 20,786 recorded one-card seconds through the L5
baseline window in `R/wb97x-20261203/windows.txt`, including build,
acceptance, smoke and stack diagnostics. The goal was unmet at L3 DF.
The strict freeze produced no gate or cap files.
[Baseline results](RESULTS-wb97x-7f27810.md)

## Round 1 diagnostics

PR-A was checked against default and mixed-route GPU4PySCF. PR-B speedups below are source-matched GenerativeQC base/candidate endpoint ratios on tune streams.

| PR-A grid | E+F seconds | Iterations / Focks | abs ΔE mixed (Eh) | max abs ΔF mixed (Eh/Bohr) |
| --- | ---: | ---: | ---: | ---: |
| L3 | 7.623 | 12 / 12 | 1.234e-11 | 3.566e-07 |
| L5 | 8.402 | 12 / 12 | 1.313e-11 | 3.564e-07 |

| PR-B tune comparison | Streams | Speedup from summed median endpoints |
| --- | ---: | ---: |
| b3lyp-df-l3 | 2 | 1.0997× |
| b3lyp-direct-l3 | 2 | 0.9979× |
| pbe-df-l3 | 2 | 1.1528× |
| r2scan-df-l3 | 2 | 0.9960× |
| wb97mv-df-l3 | 1 | 0.9992× |
| wb97x-df-l3 | 6 | 1.1085× |
| wb97x-df-l5 | 6 | 1.1969× |
| wb97x-direct-l3 | 1 | 0.9994× |

The retained diagnostics and per-frame work counts are in `R/wb97x-20261203/opt-round-1b-stage/results.tar.gz`. The window log is `R/wb97x-20261203/windows.txt`, with the `opt-round-1b` prefix. Overlapping untimed checks and build windows share the single recorded H100 allocation.

## Goal round 1

[Build, tune and freeze results](RESULTS-wb97x-589b5c1.md)
