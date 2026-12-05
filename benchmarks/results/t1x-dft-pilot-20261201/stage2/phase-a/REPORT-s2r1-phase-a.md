# ωB97X stage 2, round 1, phase A

## Findings

The CPU metric scan classified 54 of 3,600 off-block production configurations for exact long-range exchange. The GPU confirmed all 54 positives and 78 sampled negatives. At L3 the fallback endpoints averaged 5.847 s in GenerativeQC and 0.862 s in GPU4PySCF. The exact LR value and force work accounts for most of that gap. The historical counterfactual with parity on the fallback still gives an L3 DF lower bound of 1.073857882620881. Both ordinary fitted DF and exact long-range work need improvement for the current target.

The whole-endpoint diagnostics show why the printed iteration gap overstates the amount of work available to a guess change. GPU4PySCF builds one initial Fock outside its reported cycle count. On the eight matched geometries GenerativeQC builds 0.875 more physical Focks on average, and the MINAO-like trial saves 0.5. The candidate sequence prioritizes fitted XC, analytic LR force and fit setup, plus a workload-qualified exact LR implementation for fallback and Direct. The proposed changes and performance scenarios are in the phase B section.

## Progress

- Step 1 complete on qz CPU. The internal cost bound is **R\* = 3.72** at cent resolution. The first failing cent is 3.73. The script and receipt were committed in `9dd66f600b0593b84d88137ca19b6ddb24065ba0` before any new timing.

## Internal stage-2 forecast

| Time substitution | R | L3 DF throughput lower 95% bound |
| --- | ---: | ---: |
| Bound | 3.72 | 1.0301709089330322 |
| First failing cent | 3.73 | 1.0299880224009477 |
| Paired GPU4PySCF cost | 1 | 1.073857882620881 |
| Current ratio of means | 6.830355214973384 | 0.977793413710175 |
| Original recorded per-ID times | 6.830355214973384 | 0.9771059028224561 |

The synthetic current-ratio row puts the same multiplier on each paired GPU4PySCF time. The original row retains the observed per-ID variation. Both use the registered estimator and seed. Sources `benchmarks/results/t1x-dft-pilot-20261201/stage2/rstar.json` and `/tmp/gqc-s2r1a/rstar.out`.

## Development set and metric-only classification

Step 2 complete on qz CPU. The off-block list was committed in `86aa62382e56c251f1a17cbb64034a9a88ec77bc` before the first route scan. The six-bin, 180-stream pool contains 3,600 production configurations and separate reactant warm-ups. The original 16/1,200 rate implied 48 expected exact-LR configurations, leaving margin above the requested 40. The list records seed 2026120501, the source HDF5 SHA-256, and per-configuration coordinate checksums. The staged inputs are under `stage2/devset-v1` on qz. The metadata audit found zero measure or extension reactions in either the development list or the 62 diagnostic streams. Among the selected streams' reactants, two share a coordinate hash with a measure warm-up and one with an extension warm-up, consistent with the shared reactants recorded in the goal. No selected warm-up shares any reserved production coordinate. Warm-ups are excluded from all reported profiles and counts. Source `isolation-audit.json`.

The amendment in `8f4cb65a0` makes the earlier 1.03 cost bound an internal historical record. The current gate on one build requires all four tune lower bounds and both development-set DF lower bounds strictly above 1.2, with the frozen caps. The development set is an entry check. Optimization rounds continue until the gate passes. This phase uses only diagnostic endpoints. The estimator, preparation, guard and thresholds remain fixed. The development stream list is disjoint from all three manifest blocks.

`df_plan_setup.cpp:875–907` tests the eigenvalues of the spherical def2-universal-JKFIT two-center erf Coulomb metric (ω = 0.3 bohr⁻¹). The fit retains λ > 10⁻¹⁰ λmax. The response is refused whenever |λ − 10⁻¹⁰ λmax| ≤ 128 ε64 λmax for any finite eigenvalue. This precedes SCF and is independent of the grid, density and SCF history. The predictor evaluates the metric with CPU PySCF/libcint and diagonalizes it in FP64. A predicted fallback also requires an admitted full-range response.

| Atom bin | Streams | Production | Predicted exact LR | Rate | Stream-bootstrap 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4–9 | 10 | 200 | 2 | 1.0000% | [0.0000%, 2.5000%] |
| 10–11 | 27 | 540 | 9 | 1.6667% | [0.5556%, 2.9630%] |
| 12–13 | 43 | 860 | 8 | 0.9302% | [0.3488%, 1.5116%] |
| 14–15 | 50 | 1000 | 14 | 1.4000% | [0.8000%, 2.1000%] |
| 16–17 | 34 | 680 | 11 | 1.6176% | [0.7353%, 2.6471%] |
| 18–23 | 16 | 320 | 10 | 3.1250% | [1.5625%, 5.0000%] |
| Total | 180 | 3600 | 54 | 1.5000% | [1.1389%, 1.8889%] |

The estimate with off-block configuration weights is 1.4867% [1.1151%, 1.8768%]. The intervals use 10,000 stratified stream resamples with seed 2026120502. Sources are `stage2/phase-a/predictor-summary.json` and `predictor.jsonl` on qz.

## Amended tune time budget

The following budgets use the original tune estimator's weighted seconds per attempted label and hold the GPU4PySCF times and pass fractions fixed. The point target of 1.30 is a design margin. The 1.2 lower-bound column assumes the same fractional reduction in every GenerativeQC stream and is useful only for scale. The entry gate still needs paired, four-arm, real-device timings.

| Tune condition | GQC s | G4P s | Current ratio [95% CI] | GQC s at 1.30 | Reduction at 1.30 | Uniform reduction at lower bound 1.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 DF | 0.792477 | 0.889168 | 1.122012 [1.070972, 1.178892] | 0.683975 | 13.69% | 10.75% |
| L3 DIRECT | 6.294374 | 7.978113 | 1.267499 [1.177609, 1.373914] | 6.137010 | 2.50% | 1.87% |
| L5 DF | 1.260108 | 1.400026 | 1.111036 [1.081212, 1.142600] | 1.076943 | 14.54% | 9.90% |
| L5 DIRECT | 6.950422 | 8.351247 | 1.201545 [1.112907, 1.305839] | 6.424036 | 7.57% | 7.26% |

Sources are `analysis/retune-wb97x-589b5c1/tune-l{3,5}-estimate.json` and `/tmp/gqc-s2r1a/tune-targets.json`. The original internal substitution gives an L3 DF lower bound of 1.073857882620881 when the rare exact route costs the paired reference time. The fitted path also needs work.

## H100 diagnostic progress

- Step 3 route confirmation complete at 2026-12-05T03:49:04Z. The notebook start was requested at 2026-12-05T03:35:21Z after a STOPPED status. The placement was qb-prod-gpu409. The scan was 2026-12-05T03:38:24Z to 2026-12-05T03:49:04Z, exit 0, 0.177778 H100 card-hours. The shared 589b5c1 library, native identity, campaign config and frozen gates/caps matched their hashes before the scan. Files `stage2/phase-a/scan.window`, `scan.jsonl.gz` and `/tmp/gqc-s2r1a/scan-placement.txt`.
- The off-block confirmation yielded 54 true positives, 78 true negatives, 0 false positives and 0 false negatives. It checked every predicted positive, a distinct nearby fitted geometry in each positive's reaction, and additional edge and endpoint controls per bin. The separate three-frame tune check observed the exact route on frame 1941 and the fitted route on 0 and 9. Source `/tmp/gqc-s2r1a/route-confirm.json`.

## GPU4PySCF radial work and iteration accounting

The installed GPU4PySCF 1.9.3 DF implementation uses outside-kernel range mixing. It builds independent full-range and erf-metric factors and uses a weighted sum of their K matrices. In `gpu4pyscf/df/df_jk.py:120–147`, the positive-ω K action goes through `DF.range_coulomb`; `gpu4pyscf/df/df.py:604–643,737–762` uses the correspondingly attenuated two- and three-center integrals. The SCF builder first tries Cholesky. On its failure it diagonalizes the metric and retains eigenvalues strictly above the absolute PySCF DF cutoff, `1e-7` by default (`pyscf/df/incore.py:31–33`). Thus a small positive mode may survive Cholesky, while an eigenvalue at or below the cutoff is excluded in the spectral path. It does not use the GQC threshold-adjacency admission for analytic response. The positive-ω gradient path explicitly selects spectral ED in `gpu4pyscf/df/grad/rhf.py:135–139`, with the same absolute cutoff, and includes the three-center and metric response with moving auxiliary centers. This retains an inexpensive three-center representation instead of going through an exact four-center LR build.

`gpu4pyscf/scf/hf.py:235–244,278–355` builds the initial potential before the iteration loop, then calls `get_veff` once per loop iteration. `mf.cycles = cycle + 1` counts loop iterations. A non-None `level_shift` can add one terminal potential build outside `mf.cycles`. The diagnostic counts the actual `get_veff` calls and any additional calls during the force calculation. In the pinned GQC source `src/dft/cuda_ks.cpp:4545–4551,5013–5024`, the ordinary strict physical iteration increments both counters, and the final-state audit of the same density is distinct from a new Fock submission. The force call showed no extra physical Fock build in any of the eight measured controls at either level.

The prior eight-frame tune convergence table found the same default energy and spin-restricted orbital-gradient thresholds at the iteration level, with an extra canonical-state publication proof in GQC. The achieved gradient there was only bounded on the GQC side, so those endpoints did not establish equality of achieved residuals. This phase checks count definitions and guess effects separately from any proposal to change default stopping.

The public constructor admitted explicit MINAO for Direct. The two first DF MINAO commands instead failed at construction with `NotImplementedError: MINAO requires FP64 all-electron restricted exact CPU HF/KS or CUDA KS; Huckel also supports CUDA RHF and restricted DF HF/KS`. Subsequent checks record this as an unsupported capability, without substituting a converged result. A separate diagnostic uses a MINAO-derived trial density in the existing native KS seed interface and compares it with the same prepared endpoint starting cold.

## Profiling method

The whole-endpoint controls are one off-block fitted geometry in each of the six atom-count bins, plus tune frames 0 and 9 of `C6H12O/rxn5941`. The fallback comparison uses all 54 confirmed off-block exact-LR geometries, one distinct fitted control from the same reaction per exact geometry, and the authorized tune frame 1941. Each endpoint requests L3 or L5 ωB97X E+F as specified, uses the unchanged basis snapshots and no VV10, and uses one software thread. Frozen warm-up geometry is separate from the measured diagnostic call. The path under `stage2/phase-a` contains the off-block selection and native-route sidecar. Component timing is collected in a second, instrumented diagnostic call.

GQC uses native completion, CUDA-event regions, progress scopes and host scopes. GPU4PySCF uses synchronized Python phase wrappers, including the two passes through AO blocks, and actual `get_veff` counts. The pinned GQC trace has distinct J, full-K and LR-K actions on the Direct baseline, and separate fitted J and K actions in DF. Its XC subregions mark AO evaluation, density projection/features, generated point evaluation and potential assembly. GPU4PySCF's Direct K call can fuse the full and long-range terms. Its force routine also combines the full-range J and K action. Those joint amounts remain joint. In the exact LR kernels, the per-quartet screening, integral recurrence and density contraction inside one kernel launch have no independent wall-time boundaries. CUDA regions identify their joint costs, cache replay and any separately submitted stages.

The GQC trace's iteration remainder includes eigensolve, DIIS, Fock assembly and physical residual work. Its DIIS Gram region is separately visible. The reporting tables retain the remaining completion and convergence work separately from the counted J/K and XC stages. GPU4PySCF uses wall time and synchronization around individual calls, including the fused Direct K path. XC potential time derived by subtracting measured AO, density and point calls includes the untimed remainder, such as sparse scatter and integration bookkeeping. Native event, nested work and synchronized wrapper times can overlap or carry timing overhead. The per-iteration breakdown excludes the first build or loop and shows inclusive setup separately.

The first GPU4PySCF L3 commands for `C2H4O2/rxn1312` reached a Python diagnostic-wrapper error before SCF, `UnboundLocalError: cannot access local variable 'jk' where it is not associated with a value`. The wrapper's optional mixed-route function name shadowed the selected arm. The corrected wrapper keeps the same engine, geometries and scientific settings. The failed commands remain in the endpoint receipt. There were also two early CPU setup errors before any affected inputs or GPU data were generated. The first input-export wrapper used the wrong argument slot and raised `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x89 in position 0: invalid start byte`. The case-assembly wrapper initially treated manifest row dictionaries as stream names and raised `TypeError: unhashable type: 'dict'`. Both were corrected in the diagnostic wrappers.

## Source mechanisms for the cost comparison

- Both grid specifications use Treutler–Ahlrichs radial quadrature, NWChem angular pruning and the Becke–Treutler partition. The installed GPU4PySCF `dft/rks.py:29–58,260` defaults `small_rho_cutoff` to zero. Its AO masking is a separate block-level evaluation policy in `dft/numint.py:2008–2085`. Preserve the quadrature points, weights and analytic partition response in any proposal. Evaluate cost from actual AO visits and launch schedules rather than increasing a pruning cutoff.
- GQC's `src/dft/cuda_ks.cpp:2224–2257` selects a checked local AO map, with an incumbent dense arrangement when optional capacity is unavailable. `cuda_xc_kernels.cuh:253–372` evaluates AO, density features, the device point functional and the potential. Its generated CUDA point binding differs from GPU4PySCF's GPU libxc call and two masked integration passes. The point-function cost can be compared separately. A slow XC call need not imply slow point-functional arithmetic.
- GQC already has a bounded resident FP64 AO publisher at `cuda_xc.cpp:569–622`. The caller at `cuda_ks.cpp:2633–2639` limits it to a pure fitted GGA domain. The retained jets depend on the geometry, AO map, grid and representation. They are reusable within a geometry across density iterations if admission protects the later force owner.
- The existing resident exact-ERI policy in `src/dft/cuda_ks.cpp:583–834` has a nonlocal prerequisite and a resource-ledger restriction for the ranged source. A smaller strict local-RSH trial would need a separately quoted bounded lease and native no-cache fallback. The stream trace distinguishes recompute and exact replay buckets so a proposal can quantify the amortization threshold.
- The full-range DF stationary source can already consume a combined J+K derivative for a global hybrid. A range-separated profile requires separately identified short/full and range force quantities, and the current adapter rejects the combined scalar slot for RSH. A shared derivative traversal would have to retain independent J and K channels. See `fock_prepared.cpp:984–1052`, `cuda_stationary_controller.cpp:588–632` and `native_stationary_runtime.cuh:216–277`.
- `cuda_ks.cpp:4497–4531` downloads and synchronizes the scalar convergence record. It is directly measurable in the completion trace. Every check must retain the current physical density, precision, residual and final-state proof; changing the number of host observations is a lower-priority launch/scheduling proposal until its cost is established.

- The whole-endpoint H100 window completed all 112 planned worker invocations. The outer `bash gpu-next.sh qb-prod-gpu409 endpoint` then exited 2 before packing with `` gpu-next.sh: line 212: unexpected EOF while looking for matching `"' ``. Updating the staged orchestration file had collided with Bash's live read. A CPU-only notebook packet step recovered the records and traces. Later launches copy the driver to a phase-specific container-local pathname before starting it. The first missing-row selector then failed before any GPU call with `KeyError: 'stream'` on warm-up records. The corrected selector reads the stream from the existing ID and limits recovery to the known wrapper failures and missing diagnostic counters. The original window and errors are preserved. A qz status probe during the master comparison returned `Connection timed out during banner exchange` and `Connection to UNKNOWN port 65535 timed out`. A later read-only poll recovered the complete receipts. The status error is in `/tmp/gqc-s2r1a/after-master.out`.

- The eight-geometry, four-arm, two-level base comparison and native Direct guess ablations completed. The missing GPU4PySCF L3 rows were recovered with the same scientific settings.

| Whole-endpoint diagnostic | Pairs | Mean GQC iterations / physical builds | Mean G4P cycles / physical builds | Max engine abs ΔE, Eh | Max engine abs ΔF, Eh/Bohr |
| --- | ---: | ---: | ---: | ---: | ---: |
| L3 gqc-endpoint | 8 | 12.375 / 12.375 | 10.500 / 11.500 | 6.24507e-09 | 4.66079e-06 |
| L3 gqc-direct-endpoint | 8 | 12.375 / 12.375 | 10.500 / 11.500 | 1.45747e-10 | 4.59253e-06 |
| L5 gqc-endpoint | 8 | 12.375 / 12.375 | 10.500 / 11.500 | 6.24476e-09 | 4.79694e-06 |
| L5 gqc-direct-endpoint | 8 | 12.375 / 12.375 | 10.500 / 11.500 | 1.52738e-10 | 4.72834e-06 |

The observed target-build gap in these controls is 0.875, compared with a 1.875 gap between printed iteration counts. Neither engine built another physical Fock for forces on these controls. Switching GPU4PySCF from MINAO to Hückel raises its means from 10.5 to 12 main cycles and from 11.5 to 13 physical Focks at both levels on both paths. The distinct native GQC Hückel preparation can build small atomic Fock matrices; these are recorded in `initial_guess.preliminary_fock_builds` and are excluded from the target counts. Sources are `endpoint.jsonl.gz`, `endpoint-native.jsonl.gz`, and the recovery ledgers.

## Whole-endpoint component profiles on 589b5c1

The following tables use the eight paired diagnostic cases. The engine E+F seconds come from untraced calls. Each component table uses the subsequent traced calls. All setup, component and per-frame cells come from `stage2/phase-a/endpoint{,-native}.jsonl.gz` and `endpoint-recover2{,-native}.jsonl.gz` on qz, reduced by `/tmp/gqc-s2r1a/summarize.py` and `report_tables.py`. The preparation spans have different boundaries. They identify their measured scopes and support within-engine attribution. The GPU4PySCF grid row counts include its alignment padding.

### L3 Fitted DF diagnostics

| Component per build / loop (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| J | 0.226 | 0.453 | 0.499 |
| K full | 0.946 | 1.505 | 0.629 |
| K LR | 0.928 | 0.889 | 1.044 |
| K both, fused | 0.000 | 0.000 | — |
| XC inclusive | 26.420 | 23.874 | 1.107 |
| XC AO evaluation | 2.247 | 5.368 | 0.419 |
| XC density | 3.351 | 8.183 | 0.410 |
| XC point functional | 1.594 | 0.488 | 3.265 |
| XC potential / untimed remainder (G4P) | 10.041 | 9.834 | 1.021 |
| GQC DIIS Gram device only | 0.019 | — | — |
| DIIS / eigensolve / residual (GQC) | 4.535 | 2.402 | 1.888 |
| Completion / convergence and remaining overhead | 0.377 | 2.150 | 0.175 |
| Full iteration | 33.626 | 31.273 | 1.075 |

| Frame | Atoms | GQC/G4P grid | GQC iter/build | G4P cycles/build | GQC E+F s | G4P E+F s |
| --- | --- | --- | --- | --- | --- | --- |
| t1x:C2H4O2/rxn1312:1065 | 8 | 95632/95744 | 11/11 | 10/11 | 0.329 | 0.647 |
| t1x:C2H4N2O2/rxn0874:1015 | 10 | 123436/123648 | 13/13 | 12/13 | 0.579 | 0.776 |
| t1x:C3H6N2O/rxn2011:1051 | 12 | 143088/143104 | 13/13 | 11/12 | 0.642 | 0.810 |
| t1x:C3H7N3O/rxn6577:110 | 14 | 166798/166912 | 14/14 | 12/13 | 0.865 | 0.870 |
| t1x:C4H10O2/rxn1024:1019 | 16 | 182716/182784 | 12/12 | 10/11 | 0.754 | 0.851 |
| t1x:C5H12O2/rxn6065:103 | 19 | 216450/216576 | 11/11 | 10/11 | 0.988 | 0.921 |
| t1x:C6H12O/rxn5941:0 | 19 | 216486/216576 | 11/11 | 9/10 | 0.970 | 0.868 |
| t1x:C6H12O/rxn5941:9 | 19 | 216486/216576 | 14/14 | 10/11 | 1.050 | 0.914 |

| Setup or force (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| Preparation before execute / first-callback setup span | 270.399 | 167.179 | 1.617 |
| Stationary forces, inclusive | 271.588 | 298.650 | 0.909 |
| Force J+K full contribution | 51.531 | 74.984 | 0.687 |
| Force K LR contribution | 173.602 | 80.249 | 2.163 |
| Force grid XC / remainder | 42.750 | 95.977 | 0.445 |

### L3 Direct diagnostics

| Component per build / loop (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| J | 83.834 | 30.444 | 2.754 |
| K full | 57.108 | 0.000 | — |
| K LR | 293.062 | 0.000 | — |
| K both, fused | 0.000 | 468.114 | 0.000 |
| XC inclusive | 60.053 | 28.085 | 2.138 |
| XC AO evaluation | 3.419 | 5.387 | 0.635 |
| XC density | 8.964 | 8.561 | 1.047 |
| XC point functional | 5.498 | 0.591 | 9.300 |
| XC potential / untimed remainder (G4P) | 11.147 | 13.546 | 0.823 |
| GQC DIIS Gram device only | 0.022 | — | — |
| DIIS / eigensolve / residual (GQC) | 4.645 | 2.591 | 1.792 |
| Completion / convergence and remaining overhead | 0.369 | 2.970 | 0.124 |
| Full iteration | 499.619 | 532.203 | 0.939 |

| Frame | Atoms | GQC/G4P grid | GQC iter/build | G4P cycles/build | GQC E+F s | G4P E+F s |
| --- | --- | --- | --- | --- | --- | --- |
| t1x:C2H4O2/rxn1312:1065 | 8 | 95632/95744 | 11/11 | 10/11 | 1.529 | 6.688 |
| t1x:C2H4N2O2/rxn0874:1015 | 10 | 123436/123648 | 13/13 | 12/13 | 4.323 | 7.691 |
| t1x:C3H6N2O/rxn2011:1051 | 12 | 143088/143104 | 13/13 | 11/12 | 4.554 | 7.452 |
| t1x:C3H7N3O/rxn6577:110 | 14 | 166798/166912 | 14/14 | 12/13 | 7.336 | 8.160 |
| t1x:C4H10O2/rxn1024:1019 | 16 | 182716/182784 | 12/12 | 10/11 | 5.104 | 6.947 |
| t1x:C5H12O2/rxn6065:103 | 19 | 216450/216576 | 11/11 | 10/11 | 8.016 | 7.022 |
| t1x:C6H12O/rxn5941:0 | 19 | 216486/216576 | 11/11 | 9/10 | 7.592 | 6.959 |
| t1x:C6H12O/rxn5941:9 | 19 | 216486/216576 | 14/14 | 10/11 | 8.294 | 7.530 |

| Setup or force (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| Preparation before execute / first-callback setup span | 109.564 | 50.042 | 2.189 |
| Stationary forces, inclusive | 1021.128 | 1126.298 | 0.907 |
| Force J+K full contribution | 505.154 | 498.970 | 1.012 |
| Force K LR contribution | 491.566 | 490.104 | 1.003 |
| Force grid XC / remainder | 21.152 | 90.552 | 0.234 |

### L5 Fitted DF diagnostics

| Component per build / loop (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| J | 0.236 | 0.490 | 0.480 |
| K full | 0.936 | 1.635 | 0.572 |
| K LR | 0.916 | 1.015 | 0.903 |
| K both, fused | 0.000 | 0.000 | — |
| XC inclusive | 70.943 | 60.549 | 1.172 |
| XC AO evaluation | 6.044 | 14.905 | 0.406 |
| XC density | 9.022 | 21.820 | 0.413 |
| XC point functional | 4.380 | 0.601 | 7.285 |
| XC potential / untimed remainder (G4P) | 27.461 | 23.223 | 1.183 |
| GQC DIIS Gram device only | 0.018 | — | — |
| DIIS / eigensolve / residual (GQC) | 4.543 | 2.499 | 1.818 |
| Completion / convergence and remaining overhead | 0.367 | 2.270 | 0.161 |
| Full iteration | 78.142 | 68.458 | 1.141 |

| Frame | Atoms | GQC/G4P grid | GQC iter/build | G4P cycles/build | GQC E+F s | G4P E+F s |
| --- | --- | --- | --- | --- | --- | --- |
| t1x:C2H4O2/rxn1312:1065 | 8 | 266072/266240 | 11/11 | 10/11 | 0.528 | 0.918 |
| t1x:C2H4N2O2/rxn0874:1015 | 10 | 350300/350464 | 13/13 | 12/13 | 0.915 | 1.163 |
| t1x:C3H6N2O/rxn2011:1051 | 12 | 397380/397568 | 13/13 | 11/12 | 1.033 | 1.220 |
| t1x:C3H7N3O/rxn6577:110 | 14 | 463034/463104 | 14/14 | 12/13 | 1.372 | 1.376 |
| t1x:C4H10O2/rxn1024:1019 | 16 | 493268/493312 | 12/12 | 10/11 | 1.224 | 1.283 |
| t1x:C5H12O2/rxn6065:103 | 19 | 583326/583424 | 11/11 | 10/11 | 1.554 | 1.464 |
| t1x:C6H12O/rxn5941:0 | 19 | 583326/583424 | 11/11 | 9/10 | 1.522 | 1.355 |
| t1x:C6H12O/rxn5941:9 | 19 | 583326/583424 | 14/14 | 10/11 | 1.718 | 1.476 |

| Setup or force (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| Preparation before execute / first-callback setup span | 311.915 | 169.987 | 1.835 |
| Stationary forces, inclusive | 341.482 | 393.336 | 0.868 |
| Force J+K full contribution | 53.094 | 75.987 | 0.699 |
| Force K LR contribution | 173.844 | 80.688 | 2.155 |
| Force grid XC / remainder | 110.744 | 189.948 | 0.583 |

### L5 Direct diagnostics

| Component per build / loop (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| J | 84.397 | 30.483 | 2.769 |
| K full | 57.167 | 0.000 | — |
| K LR | 293.980 | 0.000 | — |
| K both, fused | 0.000 | 463.980 | 0.000 |
| XC inclusive | 166.525 | 64.212 | 2.593 |
| XC AO evaluation | 9.272 | 14.439 | 0.642 |
| XC density | 24.985 | 22.278 | 1.122 |
| XC point functional | 15.158 | 0.670 | 22.634 |
| XC potential / untimed remainder (G4P) | 30.572 | 26.825 | 1.140 |
| GQC DIIS Gram device only | 0.031 | — | — |
| DIIS / eigensolve / residual (GQC) | 4.627 | 2.611 | 1.772 |
| Completion / convergence and remaining overhead | 0.368 | 3.037 | 0.121 |
| Full iteration | 607.625 | 564.323 | 1.077 |

| Frame | Atoms | GQC/G4P grid | GQC iter/build | G4P cycles/build | GQC E+F s | G4P E+F s |
| --- | --- | --- | --- | --- | --- | --- |
| t1x:C2H4O2/rxn1312:1065 | 8 | 266072/266240 | 11/11 | 10/11 | 1.860 | 6.801 |
| t1x:C2H4N2O2/rxn0874:1015 | 10 | 350300/350464 | 13/13 | 12/13 | 4.785 | 8.502 |
| t1x:C3H6N2O/rxn2011:1051 | 12 | 397380/397568 | 13/13 | 11/12 | 5.111 | 7.841 |
| t1x:C3H7N3O/rxn6577:110 | 14 | 463034/463104 | 14/14 | 12/13 | 8.014 | 8.714 |
| t1x:C4H10O2/rxn1024:1019 | 16 | 493268/493312 | 12/12 | 10/11 | 5.780 | 7.658 |
| t1x:C5H12O2/rxn6065:103 | 19 | 583326/583424 | 11/11 | 10/11 | 8.732 | 7.898 |
| t1x:C6H12O/rxn5941:0 | 19 | 583326/583424 | 11/11 | 9/10 | 8.392 | 7.214 |
| t1x:C6H12O/rxn5941:9 | 19 | 583326/583424 | 14/14 | 10/11 | 9.217 | 7.521 |

| Setup or force (ms) | GQC | G4P | GQC/G4P |
| --- | --- | --- | --- |
| Preparation before execute / first-callback setup span | 169.749 | 51.539 | 3.294 |
| Stationary forces, inclusive | 1094.537 | 1220.256 | 0.897 |
| Force J+K full contribution | 506.107 | 487.548 | 1.038 |
| Force K LR contribution | 496.060 | 494.080 | 1.004 |
| Force grid XC / remainder | 88.989 | 191.258 | 0.465 |

The baseline GQC trace adds measurable overhead, especially to Direct XC. The separate light pass is intended to distinguish per-region progress logging from execution work. The large gap inside the generated point and unassigned XC portions should be treated as a profiling lead until that comparison. GPU4PySCF's fitted SCF metric trace recorded Cholesky for all eight full-range factors and spectral ED for all eight positive-ω factors at each level.

## Lower-overhead XC cross-check

| Condition | Controls | Light GQC / G4P XC ms/build | Light GQC/G4P | Detailed GQC/G4P on same controls | Light trace / plain E+F, GQC / G4P | Detailed trace / plain E+F, GQC / G4P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 df | 3 | 17.846 / 23.066 | 0.774 | 1.076 | 1.045 / 1.001 | 1.280 / 1.049 |
| L3 direct | 3 | 30.487 / 26.529 | 1.149 | 2.099 | 1.209 / 0.992 | 1.250 / 1.006 |
| L5 df | 3 | 48.066 / 52.815 | 0.910 | 1.167 | 1.096 / 1.006 | 1.359 / 1.079 |
| L5 direct | 3 | 81.815 / 56.876 | 1.438 | 2.591 | 1.178 / 0.998 | 1.345 / 1.008 |

| GQC XC work | Mean grid points GQC / G4P | Mean projection tiles | Mean active point–AO visits (millions) | Max resident AO bytes |
| --- | ---: | ---: | ---: | ---: |
| L3 df | 170136.5 / 170240.0 | 41.875 | 17.619 | 0 |
| L3 direct | 170136.5 / 170240.0 | 166.625 | 17.143 | 0 |
| L5 df | 465004.0 / 465120.0 | 114.125 | 47.373 | 0 |
| L5 direct | 465004.0 / 465120.0 | 454.625 | 46.126 | 0 |

The light pass used native CUDA events without the progress and host journals. GPU4PySCF retained synchronized outer phase timers and removed inner AO, density, point and scatter wrappers. The light XC ratios are 0.77× and 0.91× for DF and 1.15× and 1.44× for Direct. For the same Direct controls the detailed ratios were 2.10× and 2.59×. Fitted DF XC is already faster per build on these three controls. The Direct XC overhead remains visible after reducing instrumentation. The fitted optimization is about reducing its own share of the endpoint budget. Use light inclusive timings to judge the cross-engine difference and detailed traces to locate GQC work. The latter do not isolate intrinsic libxc throughput or the cost of one host synchronization.

The zero-weight alignment points in GPU4PySCF's `dft/gen_grid.py:53,557–565,637–645` explain why the reported grid sizes can differ slightly. The GQC Direct path visits slightly fewer active point–AO pairs than fitted DF on these controls but executes about four times as many projection tiles. It uses the smaller tiled schedule and never published resident AO panels here. That makes launch granularity, materialization, and FP64 density/potential scheduling better first targets than a new grid pruning or basis-screening cutoff. The detailed timing places more of fitted XC in potential assembly than in AO evaluation or the point functional. Preserve the quadrature and its force response. Sources `stage2/phase-a/coarse{,-native}.jsonl.gz`, `coarse-comparison.json` and `xc-work.json`.

## Exact LR fallback profile and oracle

- The L3 fallback and matched fitted comparison completed. All 166 worker invocations exited 0, including the Direct and mixed-route oracles. The pinned master build started on `qb-prod-gpu409` at 2026-12-05T05:20:47Z.

### L3 fallback work and time

| Cohort / engine | n | Mean iter/build | Untraced E+F s | J ms/build | K full ms/build | K LR ms/build | XC ms/build | DIIS / eig / residual ms/build | Force ms | LR force ms | Metric solve scope ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-exact / gqc-trace | 54 | 13.278/13.278 | 5.847 | 0.240 | 0.983 | 310.103 | 25.954 | 4.790 | 646.406 | 551.062 | 20.496 |
| dev-exact / g4p-trace | 54 | 11.426/12.426 | 0.862 | 0.480 | 1.596 | 0.926 | 24.459 | 2.533 | 294.329 | 78.991 | 35.869 |
| dev-matched / gqc-trace | 54 | 13.500/13.500 | 0.825 | 0.227 | 0.962 | 0.939 | 26.143 | 4.716 | 276.016 | 178.056 | 13.519 |
| dev-matched / g4p-trace | 54 | 11.481/12.481 | 0.862 | 0.477 | 1.604 | 0.921 | 25.708 | 2.521 | 293.201 | 79.476 | 35.885 |
| tune-exact / gqc-trace | 1 | 12.000/12.000 | 7.409 | 0.257 | 1.132 | 442.386 | 33.485 | 5.785 | 812.388 | 693.469 | 23.855 |
| tune-exact / g4p-trace | 1 | 10.000/11.000 | 0.923 | 0.510 | 1.560 | 0.951 | 29.816 | 2.622 | 326.893 | 86.508 | 37.665 |

| Comparison group | Pairs | First / second E+F s, means | Ratio | Max abs ΔE Eh | Max abs ΔF Eh/Bohr | Over DF E cap / force cap |
| --- | --- | --- | --- | --- | --- | --- |
| dev-exact gqc-trace g4p-trace | 54 | 5.847 / 0.862 | 6.782 | 2.4255e-08 | 7.6802e-06 | 0/0 |
| dev-exact g4p-trace direct | 54 | 0.862 / 6.532 | 0.132 | 0.00013805 | 5.7409e-05 | cross-arm comparison |
| dev-exact g4p-trace mixed | 3 | 0.797 / 7.936 | 0.100 | 2.3423e-08 | 8.5499e-09 | 0/0 |
| dev-exact gqc-trace mixed | 3 | 3.964 / 7.936 | 0.499 | 1.5967e-10 | 4.799e-06 | 0/0 |
| dev-matched gqc-trace g4p-trace | 54 | 0.825 / 0.862 | 0.957 | 4.8946e-09 | 6.4975e-06 | 0/0 |
| tune-exact gqc-trace g4p-trace | 1 | 7.409 / 0.923 | 8.031 | 1.6872e-08 | 5.6542e-07 | 0/0 |
| tune-exact g4p-trace direct | 1 | 0.923 / 8.194 | 0.113 | 0.000137 | 3.4343e-05 | cross-arm comparison |
| tune-exact g4p-trace mixed | 1 | 0.923 / 6.585 | 0.140 | 1.6862e-08 | 4.8198e-09 | 0/0 |
| tune-exact gqc-trace mixed | 1 | 7.409 / 6.585 | 1.125 | 1.0175e-11 | 5.6679e-07 | 0/0 |
| tune-fitted gqc-trace g4p-trace | 2 | 1.010 / 0.884 | 1.142 | 2.0157e-10 | 4.6607e-06 | 0/0 |
| tune-fitted g4p-trace direct | 2 | 0.884 / 7.951 | 0.111 | 0.00013487 | 4.3952e-05 | cross-arm comparison |


Sources are `stage2/phase-a/fallback.jsonl.gz`, `fallback-native.jsonl.gz`, `fallback-commands.tsv`, and the detached `/tmp/gqc-s2r1a/fallback-phases.json`. E+F time is the untraced call time. Native progress scopes can include setup and observer overhead.

| L3 setup and force attribution, mean ms | Exact LR development | Matched fitted development | Tune 1941 |
| --- | ---: | ---: | ---: |
| GQC preparation, inclusive | 494.151 | 282.091 | 619.647 |
| GQC fitted-provider setup, inclusive | 362.688 | 235.836 | 474.567 |
| GQC metric solver, response guard and completion scope | 20.496 | 13.519 | 23.855 |
| GQC resident three-center materialization | 327.386 | 215.711 | 438.698 |
| GQC exact-LR recompute buckets, device ms/build | 312.840 | 0.000 | 440.879 |
| GQC force J | 13.121 | 13.439 | 14.049 |
| GQC force full K | 37.977 | 38.261 | 42.771 |
| GQC force LR K | 551.062 | 178.056 | 693.469 |
| GQC one-electron force | 3.892 | 3.843 | 4.494 |
| GQC XC force and remaining force work | 40.353 | 42.415 | 57.606 |
| GPU4PySCF force J+K full | 75.734 | 75.273 | 79.364 |
| GPU4PySCF force LR K | 78.991 | 79.476 | 86.508 |
| GPU4PySCF XC force | 92.370 | 91.928 | 113.951 |

The exact-LR cohort has three GQC fitted setup scopes per geometry, compared with two for the fitted controls. `src/methods/dft_method.cpp:3480–3548` prepares the fitted range correction before checking `density_fitting_response_valid()`. On response refusal, the outer preparation rebuilds the exact route. `src/scf/cuda/df_plan_setup.cpp:875–907,1001–1014` completes the spectral guard before materialization, which provides a place to avoid work on the refused candidate while preserving the computed guard. The metric-factorization scope includes the eigensolver, host response check, and completion. Separate wall times for the guard and eigensolver are outside these trace boundaries.

All exact-LR value buckets were recompute. The recompute region contains fused screening, integral recurrence and contraction. The reference uses resident three-center factors and its LR K takes about 0.93 ms per loop compared with about 310 ms for GQC. The GQC exact LR derivative averaged about 551 ms versus 79 ms for the G4P fitted LR response. Together with the reconstructed setup, this explains the 6.782× endpoint cost ratio without attributing it to the roughly one-target-Fock count gap. The small variation between bucket and inclusive value timings reflects different clocks and nesting.

The exact mixed G4P oracle keeps fitted full-range J/K and replaces the positive-ω K value and analytic derivative. Its difference from GQC mixed on the three smallest off-block exact-LR cases was at most 1.5967e-10 Eh and 4.799e-6 Eh/Bohr. G4P's default fitted result versus its own independent mixed result differed by at most 2.3423e-8 Eh and 8.5499e-9 Eh/Bohr in those three. The GQC Direct comparison is available on all 54 exact-LR cases and includes the full-range fitting difference. The matched DF-to-DF comparison satisfies the frozen caps on all 54 exact and all 54 matched fitted cases.

## Cost sensitivity before the master comparison

The L3 diagnostic mixture uses an off-block configuration-weighted exact-route rate of 1.486748%. The matched controls average 0.824959 s GQC and 0.861875 s G4P. The exact-route means are 5.846770 s and 0.862059 s. At a projected point ratio of 1.30, the mixture budget is 0.662983 s per attempted label. Even if the fallback reaches G4P parity, the normal fitted budget is 0.659978 s, which requires a fitted saving of 0.164980 s in these controls.

The diagnostic ratio for the exact cases is R = 6.782. This is separate from the aggregate DF throughput gate. The model weights the two observed route cohort means and uses the endpoint ratio algebra. It does not produce a measured development result or a confidence interval. Source `/tmp/gqc-s2r1a/candidate-budget.json`.

The native census recorded 717 LR value actions across the 54 exact-route development geometries. Each action averaged 22,567,020 candidate values and 20,668,139 evaluated recurrences. The evaluated share of the candidate upper bound was 91.59%. An FP64 cache holding every value in the largest observed candidate inventory would need 285.2 MiB for values alone. This excludes indexing, metadata, device scratch and the live force owner. Source `/tmp/gqc-s2r1a/fallback-exact-work.json` from the per-action native counters.

A geometry-resident exact value plan would have to amortize one population pass of about 0.310 s across 13.278 mean value actions. Keeping the measured LR force cost of 0.551 s, a 75% reduction in the isolated LR trace work would require replay below about 25.0 ms each after the first build. This is a crossover target, derived from the observed recurrence and derivative costs. It needs a measured replay path with allocation, contraction and owner teardown included. Source `/tmp/gqc-s2r1a/exact-replay-budget.json`.

The combined Direct K comparison sums GQC's full and LR actions and uses GPU4PySCF's fused K. The baseline traced comparison is 350.170 ms against 468.114 ms at L3 (0.748×), and 351.147 ms against 463.980 ms at L5 (0.757×). This excludes J. Source `/tmp/gqc-s2r1a/direct-comparable-k.json`.

## Master diagnostic build

- Kernel build complete on `qb-prod-gpu409`. The fetched head was `b76b717f6c8a1f59763543a8ad7dc62cc3605dcc` at 2026-12-05T04:31:02Z. It includes #3523. The change since the earlier fetch is #3563 documentation. Both snapshots have the same expected native source identity. The build recipe is byte-identical to 589b5c1, with `b3lyp_rks;wb97mv_rks;libxc_262154_rks` stationary profiles and automatic CUDA catalog `WB97X`. The source, compilation directory, and sccache 0.16.0 cache were all under `/tmp/wb97x-s2r1a`.
- Library SHA-256 `7a23121c17d5e6a6e0cf85cb992f0da830927e99704a1c4a4936819040e4bf58`. Native source identity `13e9384e613d233e7c1637d39d6df7b704d1048df6f5d777716a137cac3b63a2`. Source and stage receipts are in `stage2/phase-a/master-build-receipts`; the build window was 05:20:47–06:05:48Z and exited 0.
- The recipe's separate legacy AOT audit exited 1 with `ValueError: generated automatic XC CUDA shards do not register functional 0x4000a`. The exact argv and traceback are in `master-build-receipts/build.json` and `aot-audit.log`. The recipe continued to the successful build receipt and compiler-cache checks. This master comparison is diagnostic. The audit error remains recorded, consistent with the existing packaging-audit disagreement tracked in #3512.

## Master versus 589b5c1 and the #3523 isolation check


| Cohort and builds/route settings | Pairs | Left s | Right s | Left / right | Max abs ΔE Eh | Max abs ΔF Eh/Bohr | Count >1e-10 Eh | Radial route changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev-exact df df-latest | 54 | 5.847 | 5.825 | 1.004 | 3.4106e-13 | 4.3042e-12 | 0 | 0 |
| dev-exact df-latest df-latest-legacy | 4 | 3.829 | 3.835 | 0.998 | 1.1369e-13 | 1.3713e-12 | 0 | 0 |
| dev-exact direct direct-latest | 54 | 6.532 | 6.542 | 0.998 | 2.8422e-13 | 6.831e-12 | 0 | 0 |
| dev-exact direct-latest direct-latest-legacy | 4 | 4.531 | 4.359 | 1.040 | 8.5265e-14 | 7.3452e-13 | 0 | 0 |
| build-control df df-latest | 6 | 0.908 | 0.769 | 1.182 | 0 | 1.4211e-13 | 0 | 0 |
| build-control df-latest df-latest-legacy | 6 | 0.769 | 0.706 | 1.089 | 0 | 1.2434e-13 | 0 | 0 |
| build-control direct direct-latest | 6 | 5.149 | 5.145 | 1.001 | 3.979e-13 | 6.4682e-13 | 0 | 0 |
| build-control direct-latest direct-latest-legacy | 6 | 5.145 | 5.150 | 0.999 | 3.4106e-13 | 4.7654e-13 | 0 | 0 |
| tune-exact df df-latest | 1 | 7.419 | 7.385 | 1.005 | 0 | 5.3468e-13 | 0 | 0 |
| tune-exact df-latest df-latest-legacy | 1 | 7.385 | 7.425 | 0.995 | 1.1369e-13 | 1.2543e-12 | 0 | 0 |
| tune-exact direct direct-latest | 1 | 8.195 | 8.188 | 1.001 | 0 | 4.4587e-13 | 0 | 0 |
| tune-exact direct-latest direct-latest-legacy | 1 | 8.188 | 8.206 | 0.998 | 5.6843e-14 | 5.7554e-13 | 0 | 0 |
| tune-fitted df df-latest | 2 | 1.003 | 1.009 | 0.994 | 0 | 6.3061e-14 | 0 | 0 |
| tune-fitted df-latest df-latest-legacy | 2 | 1.009 | 1.027 | 0.983 | 0 | 7.816e-14 | 0 | 0 |
| tune-fitted direct direct-latest | 2 | 7.944 | 7.933 | 1.001 | 1.1369e-13 | 3.0731e-13 | 0 | 0 |
| tune-fitted direct-latest direct-latest-legacy | 2 | 7.933 | 7.954 | 0.997 | 1.1369e-13 | 3.6771e-13 | 0 | 0 |
| L5 build-control df df-latest | 6 | 1.101 | 1.100 | 1.001 | 0 | 3.0553e-13 | 0 | 0 |
| L5 tune-fitted df df-latest | 2 | 1.620 | 1.620 | 1.000 | 0 | 1.8829e-13 | 0 | 0 |
| L5 tune-exact df df-latest | 1 | 8.065 | 8.043 | 1.003 | 5.6843e-14 | 1.4913e-12 | 0 | 0 |
| L5 build-control direct direct-latest | 6 | 5.713 | 5.719 | 0.999 | 1.7053e-13 | 1.122e-12 | 0 | 0 |
| L5 tune-fitted direct direct-latest | 2 | 8.801 | 8.805 | 1.000 | 1.7053e-13 | 3.8902e-13 | 0 | 0 |
| L5 tune-exact direct direct-latest | 1 | 9.028 | 9.038 | 0.999 | 0 | 2.0439e-13 | 0 | 0 |

The left build is 589b5c1 and the right is master unless the row names two master routes. Master legacy disables Direct Rys values and derivatives by setting `GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1` and `GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES=1`. The 54 exact pairs use same-placement base work from the fallback profile and repeat the base in the alternating control subset. Source `stage2/phase-a/master-pair{,-native}.jsonl.gz` and `master-pair-commands.tsv`, with per-pair details in `profiles-summary.json.gz` and timing quantiles in `master-timing-sensitivity.json` in the local evidence directory. Each master experiment is diagnostic.

The legacy and default timings vary somewhat in single endpoint runs. The large L3 fitted-control mean difference contains two slow observations in the base recheck, and the corresponding L5 means are close. Those two streams have a separate alternating repeat. No paired master comparison exceeded 1e-10 Eh, and the radial identity stayed fixed. The master result gives no evidence that #3523 remedies the throughput gap on this spherical through-d workload.

`b76b717f:src/scf/cuda_fock_execution.cpp:543–577` admits the joint Direct RSH value call only with an exact full-range primary. A DF fallback has a fitted primary, so its exact LR correction remains standalone. The latest Direct traces on the sampled through-d controls show separate `direct_j`, `direct_k` and `cuda_lr_eri_action` operations. The fused Rys path in `direct_jk.cpp:2336–2356` also excludes the incumbent shared canonical dispatch. The derivative selection in `direct_coulomb.cpp:1182–1207,1253–1284` requires maximum shell angular momentum three for its Rys path. The 6-31G* orbital basis in these profiles uses at most d shells. These source conditions and the same-master opt-outs distinguish the observed route from the revision's wider Direct changes.

### Alternating L3 DF timing rechecks

| Frame | 589b5c1 times (s) | Master times (s) | Median paired base minus master (ms) | Max abs ΔE (Eh) | Max abs ΔF (Eh/Bohr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| t1x:C3H6N2O/rxn2011:1051 | 0.651726, 0.655844, 0.657182 | 0.661044, 0.649947, 0.651611 | +5.570 | 0 | 9.77e-14 |
| t1x:C4H10O2/rxn1024:1019 | 0.773960, 0.761848, 0.773543 | 0.760783, 0.761875, 0.779649 | -0.027 | 0 | 6.217e-14 |

The additional paired medians (base minus master) were +5.6 ms, -0.0 ms. The exact-cohort same-master opt-out medians were −0.14 ms for DF and +8.34 ms for Direct, with one 693 ms Direct difference inflating the arithmetic mean. The control repeats and same-master selection checks give no reproducible acceleration on this through-d workload from #3523. No energy difference in these rechecks or the wider master comparison was above 1e-10 Eh. Sources `stage2/phase-a/coarse-commands.tsv`, `coarse{,-native}.jsonl.gz`, `master-repeat-controls.json` and `master-timing-sensitivity.json`.

Step 3 complete at 2026-12-05T06:59:56Z. The final light-trace and alternating diagnostic invocations all exited 0. Their data are separate from the frozen timings.

## Guess ablations with both work counters


| Condition | n | Mean default → alternative iterations | Mean default → alternative Fock builds | Max abs ΔE Eh | Max abs ΔF Eh/Bohr |
| --- | --- | --- | --- | --- | --- |
| L3 gqc-direct-endpoint | 8 | 12.375 → 11.875 | 12.375 → 11.875 | 1.9486e-10 | 4.3648e-06 |
| L3 g4p-endpoint | 8 | 10.500 → 12.000 | 11.500 → 13.000 | 1.603e-10 | 5.4979e-06 |
| L3 g4p-direct-endpoint | 8 | 10.500 → 12.000 | 11.500 → 13.000 | 1.6155e-10 | 5.4289e-06 |
| L5 gqc-direct-endpoint | 8 | 12.375 → 11.875 | 12.375 → 11.875 | 1.9622e-10 | 4.3771e-06 |
| L5 g4p-endpoint | 8 | 10.500 → 12.000 | 11.500 → 13.000 | 1.5984e-10 | 5.637e-06 |
| L5 g4p-direct-endpoint | 8 | 10.500 → 12.000 | 11.500 → 13.000 | 1.6325e-10 | 5.5677e-06 |
| L3 GQC DF prepared cold → prepared with MINAO-derived seed | 8 | 12.375 → 11.875 | 12.375 → 11.875 | 1.9452e-10 | 4.3651e-06 |
| L5 GQC DF prepared cold → prepared with MINAO-derived seed | 8 | 12.375 → 11.875 | 12.375 → 11.875 | 1.9469e-10 | 4.3773e-06 |


The DF ablation constructs a trial density with PySCF MINAO. It fits the native-to-PySCF AO transform on Gaussian points around every atom, enforces finite metric occupations and the electron count, and passes the trial to the existing native prepared-state seed verifier. The native output records `outcome=existing_density` while the configured fallback guess remains Hückel. Every seeded run uses the same DF operator, native E+F worker ownership and stopping controls as its paired prepared cold solve. This result tests the guess mechanism without changing the native MINAO admission.

L3 GQC DF saved one build on 4 of 8 frames. The mean external seed-construction and native admission times were 164.1 and 26.9 ms. These include the diagnostic AO fit and validation. The reported physical residual RMS was larger in 3 seeded endpoints. A change to the native default still needs direct achieved-gradient and final-proof checks.

L5 GQC DF saved one build on 4 of 8 frames. The mean external seed-construction and native admission times were 152.3 and 27.6 ms. These include the diagnostic AO fit and validation. The reported physical residual RMS was larger in 3 seeded endpoints. A change to the native default still needs direct achieved-gradient and final-proof checks.

Sources are `stage2/phase-a/sad.jsonl.gz`, `endpoint{,-native}.jsonl.gz`, and `endpoint-recover2{,-native}.jsonl.gz`, with pairwise energies, forces, and residuals in `/tmp/gqc-s2r1a/sad-deltas.json`.

The diagnostic campaign config SHA-256 was `d8551bc641d9b4af4133b588d2ab6deb2f574d18c1673442a3fd6aea1cc94829`. It used the same GPU4PySCF 1.9.3 site as 589b5c1. The compiler cache began with zero requests. The after-build snapshot records 577 compile requests, 41 CUBIN hits and a local cache under `/tmp/wb97x-s2r1a/build-b76b717/sccache`. Full before/after scoped statistics are preserved in `stage2/phase-a/master-build-receipts/cache-{before,after}.log`.

## Phase B proposal

Step 4 complete. The strongest candidates address ordinary fitted DF and exact exchange in parallel. Fitted DF needs a lower cost at the natural fallback rate, especially at L5. Direct needs a workload-qualified speedup with more margin than the observed master comparison. Keep the current radial-response guard and the FP64 method. The following are independent review and implementation units.

1. **Schedule the shared FP64 XC work by tile workload.** Start by checking whether the compact DF-RKS schedule can be admitted on Direct with the same active-AO predicate and explicit resource checks. For DF, measure a bounded resident AO panel or scheduled reuse of the existing AO derivatives, and batch the potential accumulation. This targets both levels and both integral modes. A fractional saving model credits 75% of AO evaluation after the first build and 25% of the measured potential component, normalized by the traced-to-plain endpoint factor. It gives the largest modeled ordinary DF gain at L5. Retain the grid, weights, partition response, precision, and the explicit-plan and low-budget routes. Use phase-level baselines, active-point and tile counters, and the unchanged force path.
2. **Build a faster standalone exact LR action, then admit it for eligible Direct workloads.** First benchmark an exact recurrence/contraction or existing Rys owner with a through-d shell and pair-work selector. Compare it to a budgeted, within-geometry L3/L5 exact ERI cache. Accept one cost strategy per workload. Reuse within the same geometry, kernel operator and basis identity. The 54 fallback profiles put roughly 4.67 s in isolated LR across a full L3 endpoint. The 25%, 50% and 75% sensitivities below retain the observed surrounding work. Direct has a similarly large LR component at every geometry. Its 25% LR scenario includes value and LR gradient savings. A value-only variant must recompute the estimate from only the value work. If a separate fused Direct J/K launch wins, record its effect with the shared update disabled before combining any credits.
3. **Reduce fitted analytic LR derivative cost.** The ordinary fitted LR force slot is already the largest force term, about 174 ms per geometry in both eight-frame profiles, versus about 80 ms in GPU4PySCF. The model credits 33% of the native slot. Start with the packed coefficient and derivative-panel path in `src/scf/cuda/df_gradient_bridge.cu` around the three-center and metric contraction dispatch. Profile those separately, then test reusing layout and coefficient staging and batching same-class output tiles. Retain the fitted metric response, auxiliary-center forces, range signs, and FP64 accumulation. Qualify analytic force components and centered displacements with the incumbent operator. This is separate from a value-plan PR and from potential full-range J/K traversal sharing.
4. **Reduce ordinary fitted three-center setup.** Measure the materialization and whitening split before selecting a batch strategy. Budget 25% of measured resident three-center materialization, with the same cutoffs, fitted rank, tensor ordering and leases. Reuse topology-only descriptors across the two radial sources and repeated topology. Geometry-dependent metric factors and 3c values still need the correct geometry and range key. The profiled fitted controls already execute SCF J and K at low cost. They gain more from setup and LR force work than from targeting the fitted SCF contractions first.
5. **Move the refusal decision ahead of discardable fitted materialization.** Keep the already admitted full-range J/K owner, and branch to the extant exact value and derivative owners when the same computed guard refuses the erf response. The exact cohort has an additional preparation scope and roughly 112 ms more resident three-center materialization. Credit 100 ms per refusal in the model. This has a small weighted effect on tune and development ratios and can land as a small ownership PR ahead of the exact kernel work. Test admission, routing, prepared-state identity, threshold adjacency, geometry moves, memory quotes and the one-byte-under case.
6. **Defer default guess and convergence scheduling.** The measured MINAO-like trial saves half a physical target Fock on average, and some seeded endpoints finish at a larger residual. The table shows the conditional build-work benefit. A native production implementation must still pay admission and construction costs. Run final physical gradient, density change and canonical-proof comparisons on the same density and reject an optimization that makes achieved convergence looser. The one convergence scalar download is currently well below the main XC and exact-LR costs. Keep current defaults while qualifying the other changes. A precision, quadrature, fit cutoff or stopping-criterion change is outside this design.

The direct fallback optimization can be scoped initially to the observed basis shell class and workload, with native behavior for other shell classes. A 285.2 MiB largest sampled value inventory establishes only a lower bound on the full storage requirement. Any cache issue should include index and scratch accounting, stationary-gradient live memory, intact route ownership, and an explicit no-cache fallback. Exact value or derivative kernel substitutions require independent integral/force and full endpoint parity. A new fitted response algorithm would need a separately reviewed mathematical argument and an independent exact mixed-route E+F oracle on **every development configuration** under the frozen caps. The three-case fitted-reference result cannot qualify this alternative. The proposed work prioritizes the faster exact operator.

The projection applies savings per profiled bin to the six frozen tune weights. It holds the reference time, pass rates and operator fixed. Positive milliseconds are removed from the original weighted GQC time. Candidate rows show the independent point ratio; the combined row adds the three ordinary fitted effects, the exact-LR and refusal effects for the observed tune route share, and the ordinary Direct LR effect. The Direct J and guess alternatives are excluded from the combined row. Shared setup traversals and scheduling savings must be deduplicated in real builds. The forecast grants zero performance credit to master recency. The point-model rows are sensitivities and do not provide a 95% bound.

| Change | L3 DF | L3 Direct | L5 DF | L5 Direct |
| --- | ---: | ---: | ---: | ---: |
| Master recency, zero forecast credit | +0.0 ms, 1.1220× | +0.0 ms, 1.2675× | +0.0 ms, 1.1110× | +0.0 ms, 1.2015× |
| Compact FP64 XC scheduling | +40.7 ms, 1.1828× | +48.7 ms, 1.2774× | +107.5 ms, 1.2147× | +131.4 ms, 1.2247× |
| Fitted three-center setup | +39.8 ms, 1.1814× | +0.0 ms, 1.2675× | +38.3 ms, 1.1459× | +0.0 ms, 1.2015× |
| Avoid duplicate setup on erf refusal | +0.2 ms, 1.1223× | +0.0 ms, 1.2675× | +0.2 ms, 1.1112× | +0.0 ms, 1.2015× |
| Standalone exact LR | +5.6 ms, 1.1300× | +0.0 ms, 1.2675× | +5.6 ms, 1.1160× | +0.0 ms, 1.2015× |
| Exact LR on ordinary Direct | +0.0 ms, 1.1220× | +787.2 ms, 1.4487× | +0.0 ms, 1.1110× | +786.6 ms, 1.3549× |
| Fitted LR analytic force scheduling | +55.8 ms, 1.2069× | +0.0 ms, 1.2675× | +55.9 ms, 1.1626× | +0.0 ms, 1.2015× |
| Direct J alternative | +0.0 ms, 1.1220× | +203.9 ms, 1.3099× | +0.0 ms, 1.1110× | +203.2 ms, 1.2377× |
| Cold guess work bound | +17.0 ms, 1.1465× | +258.1 ms, 1.3217× | +38.3 ms, 1.1459× | +303.2 ms, 1.2564× |
| Combined scenario, excluding Direct J and guess alternatives | 1.3672× | 1.4616× | 1.3302× | 1.3844× |
| Additional saving needed for point 1.30 in sequential scenario | 0.0 ms | 0.0 ms | 0.0 ms | 0.0 ms |

| Development sensitivity | Exact LR work saved | Exact endpoint s | Exact endpoint R | Fitted endpoint s | Aggregate ratio before / with fitted LR force | Further fitted saving after fitted LR force to point 1.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | 25% | 4.585 | 5.318 | 0.744 | 1.0753 / 1.1545 | 84.8 ms |
| L3 | 50% | 3.422 | 3.970 | 0.744 | 1.0990 / 1.1818 | 67.3 ms |
| L3 | 75% | 2.260 | 2.622 | 0.744 | 1.1238 / 1.2105 | 49.8 ms |
| L5 | 25% | 5.119 | 3.729 | 1.147 | 1.1384 / 1.1929 | 96.2 ms |
| L5 | 50% | 3.957 | 2.882 | 1.147 | 1.1550 / 1.2111 | 78.7 ms |
| L5 | 75% | 2.795 | 2.036 | 1.147 | 1.1720 / 1.2299 | 61.1 ms |


The fitted endpoint column is before the proposed fitted-LR force work. The second ratio includes that work. At 50% isolated exact LR savings, the model gives R = 3.970 (L3) and 2.882 (L5), and aggregate development point ratios of 1.1818 and 1.2111 after all modeled fitted savings. L5 development exposure is a sensitivity using the measured L3 route cohort and tune level deltas. Every exact-route development profile used in this model is L3. The full development test will supply independent L5 data. The model and its measured denominators are in `phase-b-projection.json`, built by `phase_b_projection.py` from the recorded traces, predictor, and original tune estimators. Values in the table are scenarios for design, with no inferred confidence limits.


The scenario leaves the development mixture short of the 1.30 design margin at both levels. Even with half of isolated exact LR work removed and the ordinary fitted proposals credited, the fitted path needs more time removed. Qualify projected savings separately on low- and high-workload streams, with complete E+F and peak live memory. If they hold, use the updated profile to choose the next ordinary DF work. The candidates are deeper FP64 density/potential fusion, further whitening/materialization work, and analytic force traversal with independent J and K outputs. The matrix density component averages 3.351 ms per steady fitted build at L3 and 9.022 ms at L5. Using the measured mean build count, a 25% reduction in that component corresponds to about 10 ms and 28 ms per endpoint before accounting for first-build setup. `cuda_ks.cpp:3764–3808` already checks a generation-bound occupied representation for provisional work. The traces showed zero occupied-use generations in these controls. Any follow-up must establish that each proposed projection represents the submitted physical density, account for any extra strict refinement, and keep strict matrix publication. The generated point-functional time is a separate possible fusion target, with smaller fitted scope than total XC. Host-only convergence changes have much less measured headroom. Exact LR and fitted work must both advance before the full development gate.

### Review and acceptance

Start with an XC issue or continuation of #3521, an exact-LR kernel and gradient issue, and a fitted-derivative scheduling issue. Keep the refusal-order and three-center preparation patches separate so each route, work count and budget effect can be reviewed. Write each PR's affected functional class, shell and matrix size, integral mode, memory crossover, and behavior outside that workload. These are proposals for Claude's review.

For each candidate, measure plain E+F separately from traced work on the same geometries. Alternate incumbent and candidate runs, report the complete endpoint, physical Fock counts, phase counts and budgets, and use independent exact or fitted-reference calculations appropriate to the operator. Require the existing frozen caps and scientific stopping criteria. Include calm and threshold-adjacent metric cases, negative tests for overstated memory capabilities, and repeated same-topology geometry moves. Before any entry attempt, confirm the replacement AOT acceptance associated with #3512, along with exact planned operator identity and the original frozen gate and cap files.
### Independent phase-B designs for review

| Candidate | Proposed scope and files | Qualification and numerical risk | Existing work |
| --- | --- | --- | --- |
| Fitted SCF XC scheduling | `src/dft/cuda_ks.cpp`, `cuda_xc.cpp`, `cuda_xc_kernels.cuh`, `ks_tile_policy.hpp`. Admit immutable FP64 geometry panels and reduce launch overhead by active-AO work, reuse count and live capacity. Keep the selected quadrature and AO predicate, preserve the force tile and explicit plans, and keep the streamed path under memory pressure. | Test the AO work census, layout/profile coverage, headroom and one-byte-under cases, geometry rebind, memory release, and numerical agreement in E+F. Qualify DF and Direct independently on compact and large panels. Reordered reductions can change the last few SCF cycles or final reduction. Verify all frozen caps and equal physical stopping controls. | #3521, the workload-based tile extension; follow #3522. |
| Reused DF setup and packed whitening | `src/scf/cuda/df_plan_setup.cpp`, `df_plan_setup.hpp` and `df_plan_internal.hpp`, packed materialization and whitening launchers. Reuse topology-only descriptors across the two radial builds and across geometries with unchanged Ao/aux ordering. Keep two separately evaluated metrics, ranks, and geometry-dependent raw sources. Benchmark batching the retained projection or triangular panels with identical FP64 arithmetic. | Test both auxiliary metrics, the threshold adjacency cases, packed/streamed parity, same-topology geometry moves, budget/capacity refusal and destruction. Check oracle E+F and resolved route for every development item. Reusing a geometry-dependent value would change the Hamiltonian. | #3550 changed DF eigensolve symmetry. #246 concerns a different approximate exchange operator. |
| Exact long range | `src/scf/cuda/direct_jk.cpp`, `direct_coulomb.cpp`, `direct_rys_values.*` and `direct_rys_derivatives.*`. Qualify the standalone strict exact LR path for the measured through-d workload and pair census, preserving the fitted full-range owners. An alternative is a geometry-keyed, budgeted cache of exact ERI blocks reused during SCF. Benchmark only the winner on complete E+F endpoints. | Match exact mixed-route E+F on all off-block development and tune items, and exact-value and derivative micro-oracles for each class. Test screening work semantics, resource refusal, route identity, rebinding, and lifetime. Do not substitute a new rank cutoff or broaden the metric-response gate. | #3520 defines route ownership. #3523 and the later Direct TU changes already implement part of the needed machinery. #3177 overlaps only on moved-geometry resource ownership. |
| Fitted LR force panels | `src/scf/cuda/df_gradient_bridge.cu`, `df_metric_kernels.hpp`, and `df_packed_values.hpp` if coefficient staging moves. Batch retained fitted coefficients and identical shell classes; preserve their range identity. | Compare metric and three-center terms separately, then full analytic E+F and centered displacement on threshold-adjacent fitted cases, independent DF reference, and gates. Exercise resource refusal, moved auxiliary centers and streamed fallback. | No open PR with this exact scope found. #3177 shares lifetime concerns for moves. |
| Refusal ordering | `src/methods/dft_method.cpp`, `src/scf/cuda/df_plan_setup.cpp`, and its setup-result interface. Publish the computed refusal before avoidable work and keep the already validated full-range owner. | Assert identical radial routes, fit ranks, dropped and retained modes, E+F and identity across both levels. Test initial refusal, pinned replay versus fresh preparation, low budget and one-byte-under. | #3520 owns the incumbent decision; #3550 touches the DF eigensolve, but this change consumes its existing result. |
| Cold guess | `python/generativeqc/initial_guess.py`, `calculator.py`, `src/scf/preliminary_guess.cpp`, `src/scf/initial_guess/automatic_policy.hpp` and native resource planners. Consider workload- and capability-based selection only where an admitted guess saves complete work. Keep the same default stopping, proofs and failure behavior, and preserve explicit guess requests. | Compare cold-start E+F and final physical gradient and canonical proof against the incumbent. Test root changes, additional builds, low-gap and hard geometries, charge/spin cases, resource budgets, and a conservative rollback. The external trial density is a diagnostic. A production PR would use the native provider and owner. | No open exact MINAO/Hückel scope found. #3534 extends SCF seeding in a separate workflow. |
| Fitted force traversal | `src/dft/cuda_stationary_controller.cpp`, `src/scf/fock_prepared.cpp`, `src/scf/cuda/df_gradient_bridge.cu`, and the AOT consumer adapter. Batch full-range J and K derivative work while retaining the two scientific outputs required by the mixed RSH correction. | Test individual contribution and total-force parity for fitted and exact LR routes, signed coefficient/radial route conventions, last minus-first order, budget and lifecycle. No fused final sum shortcut across the range-correction slots. | Reuse the existing global-hybrid force-sharing work where the adapter permits it. |

The read-only `gh issue list` and `gh pr list --search` results are in `/tmp/gqc-s2r1a/open-overlap.txt`. Candidate validation follows workload, shell tile shape, inspected coverage, and device headroom. Any stable metric solve remains behind the existing guard unless the coordinator approves a separately specified analytic response with oracle coverage across the entire development set. The incumbent retained subspace changes at a hard cutoff. Choosing a different threshold or a pivot order that merely moves the crossing cannot establish differentiation of the same operator.

Existing test entry points for the independent branches are `tests/python/test_wb97x_lr_response_fallback.py`, `test_df_long_range_policy.py`, `test_wb97x_df_cuda_forces.py`, `test_direct_rys_selection.py`, `test_direct_rys_values_cuda.py`, `test_ks_tile_policy.py`, `test_prepared_residency_contract.py`, `test_native_initial_guess_policy.py`, and `tests/native/test_preliminary_initial_guess.cpp`. Keep the existing opt-in force tests and run the H100 build acceptance from the pinned recipe before gate timing. Add targeted cases only where a candidate introduces an uncovered route, memory lease, or numerical condition.

The full entry sequence uses one candidate build with all four frozen tune arms at L3 and L5 and both frozen DF arms on all 180 dev streams at both levels. Retain the dev set's off-block configuration and reaction weights and reuse the unchanged paired within-bin bootstrap. The required lower bound is strictly above 1.2 in all six gate comparisons. Hold the frozen energy and force caps on tune and development. Phase A estimates from traced endpoints are for design review.

## H100 windows

| Ledger label | Start UTC | End UTC | Node | Exit | Card-hours |
| --- | --- | --- | --- | ---: | ---: |
| `s2r1-scan` | 2026-12-05T03:38:24Z | 2026-12-05T03:49:04Z | qb-prod-gpu409 | 0 | 0.177778 |
| `s2r1-endpoint` | 2026-12-05T03:49:24Z | 2026-12-05T04:25:18Z | qb-prod-gpu409 | 2 | 0.598333 |
| `s2r1-endpoint-recover` | 2026-12-05T04:26:25Z | 2026-12-05T04:26:28Z | qb-prod-gpu409 | 1 | 0.000833 |
| `s2r1-endpoint-recover2` | 2026-12-05T04:27:02Z | 2026-12-05T04:29:46Z | qb-prod-gpu409 | 0 | 0.045556 |
| `s2r1-fallback` | 2026-12-05T04:30:26Z | 2026-12-05T05:20:11Z | qb-prod-gpu409 | 0 | 0.829167 |
| `s2r1-build` | 2026-12-05T05:20:47Z | 2026-12-05T06:05:48Z | qb-prod-gpu409 | 0 | 0.750278 |
| `s2r1-master-pair` | 2026-12-05T06:05:58Z | 2026-12-05T06:47:09Z | qb-prod-gpu409 | 0 | 0.686389 |
| `s2r1-sad` | 2026-12-05T06:47:41Z | 2026-12-05T06:49:33Z | qb-prod-gpu409 | 0 | 0.031111 |
| `s2r1-coarse` | 2026-12-05T06:49:51Z | 2026-12-05T06:59:56Z | qb-prod-gpu409 | 0 | 0.168056 |

Total logged H100 allocation during the windows was **3.287500 card-hours**, including 0.750278 for the container-local build. The sum includes recorded failed orchestration windows and excludes idle notebook time.


The ledger is `wb97x-20261203/windows.txt` on qz. The `s2r1-` windows, per-phase exits and raw command ledgers are under `stage2/phase-a`. The derived JSON files named in this report are also available under `stage2/phase-a/derived/` on qz. The reduction and projection scripts are in `/tmp/gqc-s2r1a` locally. The R* analysis and the development list are preserved in their original pilot worktree commits. No measure or extension reaction was run, profiled or diagnosed, and no production source patch or external submission was made. Phase A ends with this report for Claude's review.


## Correction · 2026-12-05

The master diagnostic audit error above is a regression in the check added by
[#3544](https://github.com/jinzhezenggroup/generativeqc/pull/3544)
(`28f5680e9`), which closed [#3512](https://github.com/jinzhezenggroup/generativeqc/issues/3512).
The earlier #3512 reference does not track this later error. The audit searches
`shard_*.cu`, while the generator emits
`generated_libxc_semilocal_cuda_<index>.cu`. The follow-up is
[#3565](https://github.com/jinzhezenggroup/generativeqc/issues/3565).
The real-build acceptance still needs validation.
