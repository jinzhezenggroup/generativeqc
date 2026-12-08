# SCF-state screen for the entry gate on F

The screen pairs production records by structure and J/K treatment. It flags |ΔE| > 1e-6 Eh or GenerativeQC iterations > 1.5 × GPU4PySCF cycles + 5. ΔE is GenerativeQC minus GPU4PySCF. The screen uses each engine’s original worker records and iteration counters.

| Window | J/K | Pairs | Energy flag | Iteration flag | Both | Missing energy | Missing count |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tune-l3 | df | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l3 | direct | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l5 | df | 275 | 0 | 0 | 0 | 0 | 0 |
| tune-l5 | direct | 275 | 0 | 0 | 0 | 0 | 0 |
| dev-l3 | df | 3600 | 0 | 0 | 0 | 0 | 0 |
| dev-l5 | df | 3600 | 0 | 0 | 0 | 0 | 0 |

## tune-l3 df

Zero configurations flagged.

## tune-l3 direct

Zero configurations flagged.

## tune-l5 df

Zero configurations flagged.

## tune-l5 direct

Zero configurations flagged.

## dev-l3 df

Zero configurations flagged.

## dev-l5 df

Zero configurations flagged.

[Exact screen records and archive provenance](scf-screen-entry-gate-on-F.json)
