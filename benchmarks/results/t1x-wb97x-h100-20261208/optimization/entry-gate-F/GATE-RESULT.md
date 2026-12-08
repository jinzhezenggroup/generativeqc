# Entry gate on F: result (2026-12-08)

**PASS on all four grids.** Build: F `5f8269e5c`, library `61fdb2c2…`, worker `75930d71…`. Every throughput lower bound (95%) exceeds 1.2. Caps are DF 4e-8 Eh and Direct 5e-9 Eh for energy, and 5e-5 Eh/Bohr for force.

| Grid | Treatment | Ratio | 95% interval | Lower bound | Max \|ΔE\| (Eh) | Max \|ΔF\| (Eh/Bohr) | Pairs | Cap exceedances |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| tune L3 | DF | 2.868 | [2.785, 2.957] | 2.785 | 1.68e-8 | 1.46e-5 | 275 | 0 |
| tune L3 | Direct | 2.774 | [2.597, 2.977] | 2.597 | 1.90e-9 | 1.46e-5 | 275 | 0 |
| tune L5 | DF | 2.758 | [2.693, 2.827] | 2.693 | 1.68e-8 | 1.45e-5 | 275 | 0 |
| tune L5 | Direct | 2.701 | [2.549, 2.871] | 2.549 | 1.88e-9 | 1.44e-5 | 275 | 0 |
| dev L3 | DF | 2.782 | [2.730, 2.832] | 2.730 | 2.41e-8 | 1.73e-5 | 3,600 | 0 |
| dev L5 | DF | 2.725 | [2.689, 2.760] | 2.689 | 2.41e-8 | 1.42e-5 | 3,600 | 0 |

- **Diagnostics:** missing execution-selection IDs are 0 on every grid. The SCF screen flags zero configurations in all six windows.
- **Frozen analysis:** the per-grid summaries are `*-summary-entry-gate-on-F.json`. The complete four-grid analysis is `all-summary-entry-gate-on-F.json` and `all/`.
- **Windows:**

  | Grid | Window (UTC) | Notebook | H100 card-hours |
  | --- | --- | --- | ---: |
  | tune L3 | 02:17:44–03:28:43 | NB1 | 1.183 |
  | tune L5 | 03:28:45–04:47:25 | NB1 | 1.311 |
  | dev L3 | 02:17:40–04:50:47 | NB2 | 2.552 |
  | dev L5 | 04:50:49–08:07:24 | NB2 | 3.276 |

- **Other project activity during the gate.** The entry gate has no quiet-period rule; this is recorded for completeness:
  - NB3 requalification, 02:33:17–02:37:01Z;
  - a read of the 2.7 GB snapshot tar at about 02:32Z;
  - the extension input export on NB3, 05:12:24–05:12:33Z;
  - the launcher rehearsal on NB3 (GPU 05:15:32–05:27:04Z, two 2.7 GB tar reads);
  - small rsyncs and status reads;
  - a CPU-only GPU-utilization readout of the tune records on NB1 at about 06:55Z.
- **Analysis wrapper fix.** `analyze-entry-gate-on-F.sh` was fixed for the empty-array expansion that bash 3.2 rejects under `set -u` (step `all`). This changes no computation.
