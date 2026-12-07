# Cold SCF spot checks for the rehearsal on pre-merge tree R; non-deciding

NB1 (`qb-prod-gpu146`, `GPU-b1218279-58e0-0c5c-04a3-94aa5e1b9f40`) used R `0e2395fcc0a7dc6568fb234cf1530a972fa4c101` with frozen worker `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`. Each cold L3 energy-and-force call ran in its own process with empty caches, one math thread, the development L3 gates, and the default GenerativeQC convergence settings. The structures were the third and seventh counted configurations of their original development streams. [Build readback](nb1-scf-spot-check-rehearsal-on-pre-merge-tree-R-non-deciding/build-identity-rehearsal-on-pre-merge-tree-R-non-deciding.json), [original DF pairs](scf-spot-check-reference-rehearsal-on-pre-merge-tree-R-non-deciding.json)

| Structure | GQC treatment | Cold attempt | Energy (Eh) | Target iterations | Final energy change (Eh) | QC |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `t1x:C6H8O/rxn6795:56` | df | 1 | -308.232274192162 | 25 | 3.64312e-11 | PASS |
| `t1x:C6H8O/rxn6795:56` | df | 2 | -308.232274192162 | 25 | 3.64312e-11 | PASS |
| `t1x:C6H8O/rxn6795:56` | direct | 1 | -308.232162943270 | 25 | 3.704358e-11 | PASS |
| `t1x:C7H12/rxn9584:663` | df | 1 | -273.437961117477 | 63 | 3.57295e-11 | PASS |
| `t1x:C7H12/rxn9584:663` | df | 2 | -273.437961117477 | 63 | 3.57295e-11 | PASS |
| `t1x:C7H12/rxn9584:663` | direct | 1 | -273.437820951848 | 55 | 3.623796e-10 | PASS |

The frozen worker publishes the final energy change. Per-iteration energy trajectories are unavailable in these worker records.

| Structure | Original GPU4PySCF DF energy (Eh) | Reference cycles | Direct − reference (Eh) | DF repeat max Δforce (Eh/Bohr) |
| --- | ---: | ---: | ---: | ---: |
| `t1x:C6H8O/rxn6795:56` | -308.392687650193 | 13 | +0.160524706923 | 4.618528e-14 |
| `t1x:C7H12/rxn9584:663` | -273.681346376290 | 12 | +0.243525424442 | 5.861978e-14 |

The DF repeats reproduced the original DF energies and iteration counts exactly. The force differences between repeats were at the floating-point scale shown above. Both cold Direct results converged near the GenerativeQC DF energies and differed from their archived GPU4PySCF DF reference by the amounts shown. The energy discrepancy therefore also occurs on the Direct route, outside the compact fitted DF rules. The cause remains open.

[Exact endpoints and repeat comparison](scf-spot-check-summary-rehearsal-on-pre-merge-tree-R-non-deciding.json), [H100 diagnostic window](nb1-scf-spot-check-rehearsal-on-pre-merge-tree-R-non-deciding/window-rehearsal-on-pre-merge-tree-R-non-deciding.tsv)
