# SCF-state screen for the rehearsal on pre-merge tree R; non-deciding

The screen pairs production records by structure and J/K treatment. It flags |ΔE| > 1e-6 Eh or GenerativeQC iterations > 1.5 × GPU4PySCF cycles + 5. ΔE is GenerativeQC minus GPU4PySCF. The screen uses each engine’s original worker records and iteration counters.

| Window | J/K | Pairs | Energy flag | Iteration flag | Both | Missing energy | Missing count |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tune-l3 | df | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l3 | direct | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l5 | df | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l5 | direct | 275 | 0 | 0 | 0 | 0 | 0 |
| dev-l3 | df | 3600 | 2 | 2 | 2 | 0 | 0 |
| dev-l5 | df | 3600 | 2 | 2 | 2 | 0 | 0 |

## tune-l3 df

Zero configurations flagged.

## tune-l3 direct

Zero configurations flagged.

## tune-l5 df

Zero configurations flagged.

## tune-l5 direct

Zero configurations flagged.

## dev-l3 df

| Structure | ΔE (Eh) | GenerativeQC iterations | GPU4PySCF cycles | Limit | Flag |
| --- | ---: | ---: | ---: | ---: | --- |
| `t1x:C6H8O/rxn6795:56` | +0.160413458 | 25 | 13 | 24.5 | Energy, Iterations |
| `t1x:C7H12/rxn9584:663` | +0.243385259 | 63 | 12 | 23.0 | Energy, Iterations |

## dev-l5 df

| Structure | ΔE (Eh) | GenerativeQC iterations | GPU4PySCF cycles | Limit | Flag |
| --- | ---: | ---: | ---: | ---: | --- |
| `t1x:C6H8O/rxn6795:56` | +0.160424897 | 25 | 13 | 24.5 | Energy, Iterations |
| `t1x:C7H12/rxn9584:663` | +0.24339416 | 74 | 12 | 23.0 | Energy, Iterations |

[Exact screen records and archive provenance](scf-screen-rehearsal-on-pre-merge-tree-R-non-deciding.json)
