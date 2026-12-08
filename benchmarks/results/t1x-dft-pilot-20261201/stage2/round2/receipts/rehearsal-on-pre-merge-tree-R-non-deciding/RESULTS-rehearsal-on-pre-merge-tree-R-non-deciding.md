# Entry gate rehearsal on pre-merge tree R; non-deciding

**FAIL.** The deciding entry gate runs on final master F.

R is `0e2395fcc0a7dc6568fb234cf1530a972fa4c101`, tree `7992d53ffb6d07754fdbcbd2b53496251ca96a07`. The effective NB1 and NB2 libraries both read back SHA-256 `e5e31614f3704db2eb97dcae78b58e2d973bd8c9ec30e763973715a4c9d9fc4d` and native source identity `68257412d00e371f388c7c0c60880d4cb3a8730399d388c9a91a6bc405ca7339`. NB2 reached the common hash by relinking with the three verified NB1 CUDA host archives and the original link command. [Tree and exact increment checks](tree-readback-rehearsal-on-pre-merge-tree-R-non-deciding.json), [Independent builds and matching relink](BUILD-rehearsal-on-pre-merge-tree-R-non-deciding.md)

NB1 passed all 42 no-switch controls against ACB. The maximum differences against the operator-matched oracles were 6.23967e-09 Eh and 5.10247e-06 Eh/Bohr. [Qualification result](nb1-qualification-rehearsal-on-pre-merge-tree-R-non-deciding/qualification-result-rehearsal-on-pre-merge-tree-R-non-deciding.json), [Per-control evidence](nb1-qualification-rehearsal-on-pre-merge-tree-R-non-deciding/qualification-controls-rehearsal-on-pre-merge-tree-R-non-deciding.jsonl)

## Throughput and accuracy

Each throughput ratio is GenerativeQC over GPU4PySCF. The frozen configuration-weighted estimator uses a paired stream bootstrap within bins. The registered threshold is a 95% lower bound strictly above 1.2. The force-component cap is 5e-5 Eh/Bohr in every arm. The energy caps are 4e-8 Eh for DF and 5e-9 Eh for Direct.

| Block | Grid | J/K | Ratio | 95% interval | Throughput | Accuracy | Max ΔE (Eh) | Max ΔF (Eh/Bohr) |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| Tune | L3 | DF | 2.143228× | 2.060542–2.232174× | PASS | PASS | 1.68706e-08 | 2.08381e-05 |
| Tune | L3 | Direct | 2.557749× | 2.352256–2.795798× | PASS | PASS | 2.24463e-09 | 2.08271e-05 |
| Tune | L5 | DF | 2.071489× | 2.012856–2.133477× | PASS | PASS | 1.68715e-08 | 2.08125e-05 |
| Tune | L5 | Direct | 2.478897× | 2.344987–2.633383× | PASS | PASS | 2.22042e-09 | 2.08017e-05 |
| Development | L3 | DF | 1.961981× | 1.927259–1.996273× | PASS | FAIL | 0.243385 | 0.391194 |
| Development | L5 | DF | 1.903476× | 1.877259–1.929690× | PASS | FAIL | 0.243394 | 0.391138 |

The tune grids each contained 12 streams per arm and 275 counted configurations per arm. The development grids each contained 180 streams per arm and 3,600 counted configurations per arm. Each paired comparison was run on one H100. The two grid placements in each block shared the same GPU UUID.

### Cap exceedances and unavailable pairs

| Grid window | Arm | Structure | ΔE (Eh) | ΔF (Eh/Bohr) | Both workers passed QC |
| --- | --- | --- | ---: | ---: | --- |
| dev-l3 | df | `t1x:C6H8O/rxn6795:56` | 0.160413 | 0.0956243 | Yes |
| dev-l3 | df | `t1x:C7H12/rxn9584:663` | 0.243385 | 0.391194 | Yes |
| dev-l5 | df | `t1x:C6H8O/rxn6795:56` | 0.160425 | 0.095609 | Yes |
| dev-l5 | df | `t1x:C7H12/rxn9584:663` | 0.243394 | 0.391138 | Yes |

Unavailable paired energy or force records under the frozen accuracy check were 0. [Full ratios, exact comparisons and counts](gate-summary-rehearsal-on-pre-merge-tree-R-non-deciding.json)

## Execution diagnostics

The diagnostic check includes every GenerativeQC worker record, including the repeat-first records. Engagement counts below use the counted production records.

| Window | GenerativeQC arm | Records | Missing any stage Fock counter | Missing physical Fock count | Diagnostic errors | Missing execution selection |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tune-l3 | df | 287 | 0 | 0 | 0 | 0 |
| tune-l3 | direct | 287 | 0 | 0 | 0 | 0 |
| tune-l5 | df | 287 | 0 | 0 | 0 | 0 |
| tune-l5 | direct | 287 | 0 | 0 | 0 | 0 |
| dev-l3 | df | 3780 | 0 | 0 | 0 | 0 |
| dev-l5 | df | 3780 | 0 | 0 | 0 | 0 |
| **Total** | | 8708 | 0 | 0 | 0 | 0 |

The registered diagnostic criterion **PASS**. [Execution readback and any missing IDs](gate-summary-rehearsal-on-pre-merge-tree-R-non-deciding.json)

### A, B and C engagement

Each cell gives **engaged / not engaged** for a native rule among observed, counted GenerativeQC records. The envelope comes from the original untraced native selection. The GPU4PySCF reference arms have no applicable native GenerativeQC rules.

| Window | GenerativeQC arm | Envelope | Observed | A full-range | A erf | B panel | C SCF 8192 | C force 8192 | C indexed Vxc | C descent |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tune-l3 | gqc-df | inside | 275 | 275 / 0 | 274 / 1 | 270 / 5 | 274 / 1 | 274 / 1 | 274 / 1 | 0 / 275 |
| tune-l3 | gqc-df | outside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tune-l3 | gqc-direct | inside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tune-l3 | gqc-direct | outside | 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 |
| tune-l5 | gqc-df | inside | 275 | 275 / 0 | 274 / 1 | 270 / 5 | 274 / 1 | 274 / 1 | 274 / 1 | 0 / 275 |
| tune-l5 | gqc-df | outside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tune-l5 | gqc-direct | inside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tune-l5 | gqc-direct | outside | 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 | 0 / 275 |
| dev-l3 | gqc-df | inside | 3600 | 3600 / 0 | 3545 / 55 | 3513 / 87 | 3545 / 55 | 3545 / 55 | 3545 / 55 | 0 / 3600 |
| dev-l3 | gqc-df | outside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| dev-l5 | gqc-df | inside | 3600 | 3600 / 0 | 3545 / 55 | 3512 / 88 | 3545 / 55 | 3545 / 55 | 3545 / 55 | 0 / 3600 |
| dev-l5 | gqc-df | outside | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## SCF-state follow-up

Two independent cold GenerativeQC DF calls reproduced each development L3 discrepancy. Cold Direct also reached energies near the GenerativeQC DF values. [Cold E+F results and archived reference energies](SCF-SPOT-CHECK-rehearsal-on-pre-merge-tree-R-non-deciding.md)

The paired production screen gives every configuration above 1e-6 Eh or above 1.5 × reference cycles + 5 in GenerativeQC iterations. [SCF-state screen](SCF-SCREEN-rehearsal-on-pre-merge-tree-R-non-deciding.md)

## H100 windows and placement

| Window | Notebook | Node | Start UTC | End UTC | Exit | Card-hours |
| --- | --- | --- | --- | --- | ---: | ---: |
| Staging attempt 1 | NB2 | qb-prod-gpu409 | 2026-12-07T09:25:59Z | 2026-12-07T09:25:59Z | 1 | 0.0000 |
| Staging attempt 2 | NB2 | qb-prod-gpu409 | 2026-12-07T09:27:14Z | 2026-12-07T09:27:15Z | 1 | 0.0003 |
| Staging attempt 3 | NB2 | qb-prod-gpu409 | 2026-12-07T09:29:08Z | 2026-12-07T09:29:09Z | 1 | 0.0003 |
| build | NB2 | qb-prod-gpu409 | 2026-12-07T09:30:23Z | 2026-12-07T10:14:13Z | 0 | 0.7306 |
| build | NB1 | qb-prod-gpu146 | 2026-12-07T09:34:44Z | 2026-12-07T10:17:33Z | 0 | 0.7136 |
| qualification | NB1 | qb-prod-gpu146 | 2026-12-07T10:19:40Z | 2026-12-07T10:29:37Z | 0 | 0.1658 |
| relink | NB2 | qb-prod-gpu409 | 2026-12-07T10:23:07Z | 2026-12-07T10:23:27Z | 0 | 0.0056 |
| tune-l3 | NB1 | qb-prod-gpu146 | 2026-12-07T10:30:37Z | 2026-12-07T11:39:56Z | 0 | 1.1553 |
| dev-l3 | NB2 | qb-prod-gpu409 | 2026-12-07T10:30:37Z | 2026-12-07T13:07:03Z | 0 | 2.6072 |
| tune-l5 | NB1 | qb-prod-gpu146 | 2026-12-07T11:39:56Z | 2026-12-07T13:00:02Z | 0 | 1.3350 |
| dev-l5 | NB2 | qb-prod-gpu409 | 2026-12-07T13:07:03Z | 2026-12-07T16:35:58Z | 0 | 3.4819 |
| scf-spot-check | NB1 | qb-prod-gpu146 | 2026-12-07T15:13:27Z | 2026-12-07T15:14:16Z | 0 | 0.0136 |

Total work windows were 10.2092 H100 card-hours, 3.3833 on NB1 and 6.8258 on NB2.

| Notebook | GPU UUID | Live state | Time remaining under the 18 h window |
| --- | --- | --- | --- |
| gqc-dft-t1x-wb97x-1203 | `GPU-b1218279-58e0-0c5c-04a3-94aa5e1b9f40` | Original R window closed | 0 (window closed) |
| gqc-dft-t1x-wb97x-1207b | `GPU-132fd495-9e7d-ef53-78e8-5144fa659e4b` | Original R window closed | 0 (window closed) |

The closure of the R windows was recorded at 2026-12-08T01:15:22.601892+00:00 (NB1) and 2026-12-08T01:15:22.601892+00:00 (NB2). The remaining time is the operating-window ceiling from the live uptime. [Status readback](notebook-window-rehearsal-on-pre-merge-tree-R-non-deciding.json)

## Raw records

The raw archives contain the original per-stream production and repeat-first worker records, launch environment entries, process and window ledgers, and placement. They are kept in the workspace and shared notebook staging area. Each frozen worker uses SHA-256 `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`. Reduction used Python 3.13.15 and NumPy 2.4.6 with the registered estimator.

| Window | Archive SHA-256 | Launch environment SHA-256 | Processes |
| --- | --- | --- | ---: |
| tune-l3 | `e70f1781a34ee3de1c71cbd0e4042eb29a9f121a473981f166b89bce3ae24f08` | `21d0ff682932460db71b99a9cdec15a465da2a57b665c73d5a5cdad0fdde6900` | 48 |
| tune-l5 | `0ecd3b24c2bd6e5b56d26a390a48ea8b085da2ce1be7f4c9e6b3c2c74d9579ad` | `532ec31ed8bd1b4a890f0a96b82affa9bf3b6253718e117e5aa5e0e999dfa96e` | 48 |
| dev-l3 | `8107a6e1793f6a901aa57882fb9f40210bdab6a6986f457acc5c898d43c56c32` | `b14122bfc9cba0279a52f667570dde75b146e74342cd05aec3f4b7ccb8ac8376` | 360 |
| dev-l5 | `de3479b946cb41bb7329872d352f3cca97076d066ef6d46831107d5af3fc3600` | `25a8c32a10508526934d45777e92d9463a9dcaac25cb062d48010b4bcc54b82b` | 360 |

[Combined frozen reduction](gate-summary-rehearsal-on-pre-merge-tree-R-non-deciding.json), [Attempt log](ATTEMPTS-rehearsal-on-pre-merge-tree-R-non-deciding.md)
