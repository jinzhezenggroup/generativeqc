# Transition1x ωB97X optimization log

Throughput is GenerativeQC over GPU4PySCF 1.9.3 for QC-passed labels per
steady H100 hour. Brackets are paired 95% bootstrap intervals. Chains
are sampled → returned → converged → QC-passed, in order GQC DF,
GPU4PySCF DF, GQC Direct, GPU4PySCF Direct.

| Round | Build and library SHA-256 | PRs included in round | Kind | L3 DF | L3 Direct | L5 DF | L5 Direct | Chains at L3 and L5 | H100 card-hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | `7f27810`, `02fd5e4b73eefa0cb0a12e94a837984bf415c7fbdd1c4ca6d0ae6fc030ade45e` | None | Goal round (four arms) | 0.9866 [0.9506, 1.026] | 1.214 [1.121, 1.325] | 0.919 [0.9024, 0.9357] | 1.25 [1.141, 1.379] | 275→274→274→274 / 275→275→275→275 / 275→275→275→275 / 275→275→275→275 (each level) | 5.7739 |

The card-hours are the 20,786 recorded one-card seconds through the L5
baseline window in `R/wb97x-20261203/windows.txt`, including build,
acceptance, smoke and stack diagnostics. The goal was unmet at L3 DF.
The strict freeze produced no gate or cap files.
[Baseline results](RESULTS-wb97x-7f27810.md)
