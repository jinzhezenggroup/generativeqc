# Historical Benchmark Campaign Index

Source snapshot: `9219d6d01bb57df9340a5f87ba321fa0468faa62` (published `master`).

This index consolidates 115 unreferenced historical campaign
directories that previously remained in `benchmarks/results/` solely as
standalone `README.md` tombstones (plus `wb97mv-active-ao-20261003`, whose
last script consumer was retired in #3694). Every original file remains
recoverable offline from Git history without rewriting history or
creating any external archive or Release.

## Offline recovery

Restore any original `README.md` or retired driver from this snapshot:

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-tombstones-20261214/snapshot.manifest.json \
  --output .artifacts/retention-tombstones-20261214

git show 9219d6d01bb57df9340a5f87ba321fa0468faa62:benchmarks/results/<campaign>/README.md
```

For full retired historical measurement payloads, see
[`benchmarks/results/retention-checkout-20261214/README.md`](../results/retention-checkout-20261214/README.md).

## Retired campaign summaries

| Campaign | Title & summary |
| --- | --- |
| `array-api-rhf-slurm-20261011` | **Array API RHF: real-device Slurm qualification, 2026-10-11** — Measurement source: `aecab1e3ad9f5ce6bc12de884b87eed35b1628d7` (tree |
| `becke-binary-scaled-20261012` | **Bounded binary-scaled Becke products — October 12, 2026** — This is source-matched complete E/F evidence on master `6f3840ad7`, CUDA 12.9.1, |
| `becke-native-phases-20261006` | **becke-native-phases-20261006** — The original source patches are retained as XZ files. Before applying a patch, |
| `becke-paired-warm-20261006` | **becke-paired-warm-20261006** — The original source patches are retained as XZ files. Before applying a patch, |
| `becke-physical-endpoints-20261006` | **becke-physical-endpoints-20261006** — The original source patches are retained as XZ files. Before applying a patch, |
| `becke-physical-forces-20261006` | **becke-physical-forces-20261006** — The original source patches are retained as XZ files. Before applying a patch, |
| `cbs-h100-5090-7109b3d2-20261106` | **Same-source H100 and RTX 5090 CCSD(T)/CBS cohorts** — Both GPUs pass the original 13-population and QM7 C1–C7 gates on unmodified source `7109b3d208d23352f266e2bf7440fdfcc71df974`, tree `33dff27 |
| `cbs-independent-energy-20261023` | **Independent full-DF CBS energy qualification** — Refs #2679. **PASS: all six independent energy references pass the unchanged |
| `cbs-independent-forces-20261024` | **C4/C7 independent directional-force qualification** — Status: **PASS**, scoped to the frozen native C4/C7 two-step directional-force |
| `cc-curvature-eigensolver-20261003` | **cc-curvature-eigensolver-20261003** — The original source patches are retained as XZ files. Before applying a patch, |
| `cc-packed-diis-1902` | **Restricted DIIS history packing qualification** — These frozen observations use production source `3c28ca85c` and one binary, |
| `ccsdt-external-forces-20261125` | **Independent RHF-CCSD(T) Cartesian forces** — This campaign addresses [#3167](https://github.com/jinzhezenggroup/generativeqc/issues/3167). |
| `ccsdt-external-forces-conv-20261126` | **Conventional CCSD(T) C5–C7 forces** — Follow-up to [the full-DF and first conventional results in #3174](https://github.com/jinzhezenggroup/generativeqc/tree/86016450ecc5af32f8e4 |
| `ccsdt-rese-20261125` | **CCSD(T) equilibrium geometries against semi-experimental structures** — This campaign supports [#3166](https://github.com/jinzhezenggroup/generativeqc/issues/3166) |
| `ccsdt-rese-addendum-20261126` | **CCSD(T) equilibrium-geometry addendum** — This addendum completes the equilibrium-geometry cohort from #3166 and #3178. Its |
| `cg01` | **CG01 protocol evidence** — These records exercise the shared protocol at implementation revision |
| `codegen-census-20261125` | **Generated source census at `22f72d069`** — This source-only audit for [#3171](https://github.com/jinzhezenggroup/generativeqc/issues/3171) |
| `cold-xc-ao-cache-20261107` | **Rejected cold XC AO-geometry cache** — This experiment does **not** change production defaults. It tests the complete |
| `cosx-rik-crossover-20261213` | **Issue #246: GPU COSX-v1 vs RI-K Complete-Endpoint Crossover on RTX 5090** — **Negative (`rejected` for `AUTO` promotion; explicit `cosx_v1` retained unchanged).** |
| `cosx-weighted-esp-1884` | **Weighted COSX ESP endpoint crossover** — This receipt compares the complete weighted ESP region at 384/768 AOs, including |
| `cpu-eri-20261001` | **Compiler-owned CPU value ERIs: matched RHF endpoints** — Date: 2026-10-01. Single-threaded FP64 CPU, exact four-center in-core RHF, |
| `cpu-eri-coulomb-20261001` | **CPU ERI Coulomb-root reuse: focused incremental qualification** — Date: 2026-10-01. The primary result is the **bytecode-normalized 960-endpoint |
| `cpu-larger-systems-20261003` | **Larger-system CPU qualification** — This six-file capsule retains selected scalar evidence and the exact protocol |
| `cpu-shell-projection-20261003` | **CPU shell projection and AO metadata evidence, publication package** — Compact, non-lossless scalar summary and portable future benchmark replay. The three compressed historical payloads are byte-identical to v2 |
| `crbh20-cbs-20261125` | **CRBH20 barrier heights with MP2-assisted CCSD(T)/CBS** — This benchmark covers 20 cycloreversion barriers built from 40 fixed, |
| `cuda-basis-capacity-20261029` | **Native CUDA basis-capacity consumer qualification** — The candidate is `9b29bd65dc7a6515b1e17d9d872ab08c60883095`; the baseline is |
| `cuda-hf-huckel-20261012` | **Native Modified Hückel on exact CUDA RHF** — This reviewed copy retains compact scalar gates, exact samples, scientific work |
| `d4-capacity-20261029` | **D4 native capacity qualification — budget performance blocked** — Native production source: `16a1c897f49962f100aa7e61b71ad462421a9afb`. |
| `default-huckel-df-20261012` | **Guarded default and CUDA DF RHF qualification** — This source-bound campaign qualifies restricted CPU/CUDA DF correctness and |
| `deferred-range-anchor-20261101` | **Deferred range warm-energy anchor** — This experiment defers an otherwise unused incumbent-provider warm-energy |
| `df-cc-blas-workspace-20261010` | **Bounded DF-CC BLAS workspace** — Shared reader: validation.json.gz embeds retained_samples (4 ABBA, 2 pilots, |
| `df-cc-energy-q32-default-20261010` | **Automatic energy-only Q32 cap: lossless Git recovery** — All six original files (19,127 bytes, including every accepted ABBA/pilot sample) |
| `df-cc-force-q32-default-20261012` | **CUDA DF complete-force automatic primal Q32 cap** — Force extension of #2197, isolated from #2298/#2299. Frozen measured parent: |
| `df-cc-ladder-dressing-factorization-20261010` | **Recover #2191 evidence** — All eight original files remain in existing merged commit |
| `df-dft48-work-20261025` | **DF force admission and refreshed HF/DFT endpoints (2026-10-25)** — [Direct figure](../../../assets/readme-direct-defaults.svg) · [DF figure](../../../assets/readme-df-defaults.svg) · [All timings](timings.md |
| `df-final-occupied-endpoint-20260926` | **Final occupied K and retained metric-root qualification** — The explicitly selected packed-single/fitted occupied RHF endpoint improves on the same-binary dense-final/spectral control. The 768-AO froz |
| `df-md-charge-splits-20261023` | **Bounded DF Hermite charge partitions** — Measured source: `4f6558075d6484ac65b6b6852f3f71765757f84a`. |
| `df-raw-coulomb-20261023` | **Bounded raw Coulomb endpoint qualification** — Restricted pure-J resident single-packed owners can contract raw three-center |
| `direct-cooperative-md-20261105` | **Compact cooperative MD radial: A100 and 5090 qualification** — Issue: #2976. Date: 2026-11-05. Scope: one static 96-atom water geometry, |
| `direct-range-warm-anchor-20261105` | **Full-Direct dense warm-anchor trial** — Historical opt-in qualification. The later |
| `ecp-grid-171` | **ECP compiler-owned host grid qualification** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `ecp-halogen-171` | **Real Br/I scalar-ECP qualification** — This slice extends the existing real LANL2DZ fixture suite to Br and I, using |
| `ecp-heavy-171` | **LANL2DZ Rb/Cs scalar ECP qualification** — This slice qualifies two real heavy-element parameter records on the existing |
| `ecp-policy-171` | **ECP generated admission policy qualification** — This change moves the fixed integration-grid dimensions and finite absolute-error |
| `ecp-real-f-171` | **Real LANL2DZ Au f-projector qualification** — This bundle qualifies the unmodified PySCF 2.14.0 LANL2DZ Au orbital/ECP |
| `fast-source-screening-20261023` | **Fast hybrid proposal-source qualification** — This compares the new source-screening default with its explicit opt-out on |
| `fitted-range-cold-20261024` | **Bounded fitted-primary range cold endpoints** — The qualified water96 WB97M-V DF candidate is source |
| `full-df-aug-qz-3055-20261109` | **Full-DF augmented-QZ CUDA qualification for #3055** — This is source-matched correctness evidence, not a release-performance or |
| `gfn2-sharp-cutoff-20261113` | **GFN2 sharp-cutoff oracle reconciliation** — This bundle explains and reproduces the historical #560 768-AO discrepancy. |
| `gga-indexed-gemm-20261108` | **Large restricted GGA indexed matrix qualification** — Measured2026-11-08, Asia/Shanghai. This is complete **cold** endpoint work, |
| `h100-shared-rys-xy-phase-a-20261106` | **Shared Rys x/y phase A: fixture capability and H100 correctness** — This stage admits a default-false **compiler fixture capability**, not production |
| `h100-sm90-cd2b-20261102` | **H100 SM90 current-source stage** — Measured native source: `cd2b4514be0a38c4920934481b1f02d157a694b4`, tree |
| `h100-sm90-cd2b-final-20261103` | **H100 fixed30 three-pair acceptance, frozen CD2B** — The original product target is met on source |
| `h100-sm90-cd2b-guards-20261102` | **H100 SM90 supporting qualification, frozen cd2b** — Native source `cd2b4514be0a38c4920934481b1f02d157a694b4`, production core SHA256 |
| `h100-sm90-cd2b-public-guards-20261103` | **Frozen H100 public API guards and explicit fallbacks** — These are actual measurements of native source |
| `h100-sm90-db36-final-20261103` | **Frozen DB36 H100 fixed30 final result** — The original fixed30 contract passes: **30/30 scientific inputs, 180/180 qualified fresh processes, 720 complete energy/force endpoints, 21/ |
| `h100-sm90-db36-profile-baseline-20261103` | **DB36 profile and retained 7013 baseline observations** — This second delivery stage extends the DB36 safety reader with the actual PBE0 Direct96 intrusive capture and source-labelled7013 baseline. |
| `h100-sm90-db36-safety-20261103` | **Frozen DB36 H100 safety observations** — Measured source `db3657f08d983791c45b7d949cb9028fe0055e3f`, tree `681cefe8bd066a3fb973ab38e0ef856280625ed1`, production core `472bd0f9bceaa7 |
| `h100-wb-lr-values-phase-a-20261106` | **Bounded LR value-source fixture on H100** — The standalone fixture passes strict FP64 numerical, coverage, work, resource and |
| `hf-force-stationarity-20261109` | **Default-control HF48 force stationarity** — This is a source-bound RTX5090 numerical repair, not a speedup, A100 result, |
| `hf-screened-handoff-rejections-20261108` | **Lossless evidence: rejected screened-HF handoff strategies** — Three related experiments retain their own identities, controls, cohorts, |
| `horm-hessian-formal-20261202` | **HORM Hessian formal rerun on one H100 (2026-12-02)** — GenerativeQC CUDA analytic Hessians (SCF + full analytic Hessian) against GPU4PySCF on 16 HORM reaction-path |
| `host-native-ecp-2846-20261120` | **CPU def2-ECP forces on a 25-atom Ni/I fixture** — The isolated candidate wheel recorded in [force.json](force.json) ran the |
| `incremental-low-rank` | **Incremental Coulomb factors and exact-target RHF cleanup** — Both bundles measure clean source `dfc9e55f13bc55b4961d7ab5255064a66e38df7b`. |
| `independent-force-tiles-20261031` | **Independent CUDA stationary-force tiles and fitted AO maps** — The receipt container uses the shared exact-FP64 storage reader. `sha256.txt` |
| `issue206-force-ledger` | **Issue 206 DF force-response ledger** — This diagnostic complements the matched DF matrix in |
| `issue283-component-baseline` | **DF force component baseline** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue308-device-diis` | **Cold CUDA DF DIIS and complete 768-AO forces (#308)** — Device DIIS removes the cold solve's exhausted compact fixed-point loop and |
| `issue308-large-diagnostics` | **96-atom preparation diagnostics and independent references** — > **Checkout retention (2026-09-21):** `qualification.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a9 |
| `issue309-lazy-core` | **#309 lazy-core ablation, first #308 optimization increment** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue309-overlap-cache` | **#309 prepared overlap cache and separate preparation ablations** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue310-final-eigen` | **#310 ordinary-device final eigensolve qualification** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue310-setup-eigen` | **#310 cold setup provider qualification** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue311-rhf-energy` | **Verified RHF energy-state qualification** — > **Checkout retention (2026-09-21):** `qualification.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a9 |
| `issue394-batch-rys` | **Complete low-angular Rys derivative candidates (#394)** — > **Checkout retention (2026-09-21):** `raw-evidence.zip` was moved out of the normal checkout. Exact bytes remain in Git revision `d8f64a93 |
| `issue596-production-grid` | **Issue #596 production-grid qualification** — This archive retains the independent accuracy/cost and native CPU qualification |
| `issue597-direct-jk-policy-20261114` | **Direct J/K runtime-policy qualification** — Baseline: master `5e34e2769915ead77ffd1a93f9b9bf82c1c7aba8`. |
| `mp2-factorized-first-20261011` | **Compact factorized MP2 first-stage evidence** — Bounded CPU qualification for one #1626 slice. `cpu-summary.json.gz` lists the |
| `named-correction-capacity-20261029` | **Named correction capacity-promise guard** — Qualified production source: `9ce18971351c2bda69e4e5732c67097e11969d04`. |
| `native-grid-binding-20261024` | **Native grid identity at consumer admission** — Measured source `bdd14167ec9edd4c8813029fabfda3e03fbe0aaa` binds the current native |
| `native-huckel-20261012` | **Native Modified Hückel complete-endpoint qualification** — This reviewed copy retains compact scalar gates, exact timing samples, scientific |
| `occupied-xc-cold-20261023` | **Current-source occupied-XC cold endpoint qualification** — Historical full receipts are now recovered from the already-published |
| `ordered-diis-cold-20261023` | **Direct DFT cold: ordered DIIS transport** — Measured on 2026-10-23, RTX 5090 on n1/node1. Both arms include master |
| `pbe0-derivative-work-20261005` | **PBE0 derivative work observations** — These intrusive diagnostics identify work in the exact-direct J/K derivative |
| `pbe0-order5-pair-logs-20261005` | **Parallel Becke logs on the composed order-five baseline** — Complete exact-direct PBE0/def2-SVP E+F qualification of PR #1950, on the measured master + #1830/#1833/#1847/indexed-policy + order-four/fi |
| `pbe0-screened-pages-20261003` | **Experimental PBE0 Schwarz-indexed force pages** — This directory now contains **synchronization-corrected** acceptance evidence. |
| `pbe0-weighted-order4-20261005` | **Order-four weighted Direct force sources** — Complete exact-direct PBE0/def2-SVP energy plus analytic-force qualification on one RTX 5090 per finite Slurm job. The frozen composed basel |
| `pbe0-weighted-order5-20261005` | **Order-five weighted Direct force sources** — Incremental complete exact-direct PBE0/def2-SVP E+F qualification of dppp, dpds and ddps precontracted derivative roots. Control already inc |
| `portable-integration-20261101` | **Portable integration: three-device endpoint evidence** — This is a **default-grid DF96 snapshot**, not a universal GPU speed guarantee. |
| `preao-force-integration-20261006` | **Repaired-source pre-AO force integration** — This is an additional, source-scoped integration campaign, not a replacement for |
| `preliminary-scf-api` | **Preliminary SCF: actual Python API evidence** — This publication records `Calculator(initial_guess=...)` measurements at the |
| `public-schwarz-cold-20261023` | **Direct DFT cold: public-AO Schwarz specialization** — Measured on 2026-10-23 against master |
| `r2scan-endpoints-20261025` | **Large pure-Coulomb endpoints and refreshed HF/DFT figures (2026-10-25)** — [Direct figure](../../../assets/readme-direct-defaults.svg) · [DF figure](../../../assets/readme-df-defaults.svg) · [All timings](timings.md |
| `r2scan3c-degree7-20261015` | **Rejected degree-seven order-six experiment, 2026-10-15** — The isolated cooperative six-only consumer is **removed**, not promoted. |
| `ragged-xc-default-20261012` | **Bounded Ragged XC default: current-master complete PBE0 E+F** — Measured source `ce01eaf5a` is based on master |
| `range-anchor-default-20261101` | **Guarded default range warm anchor** — An unset `GENERATIVEQC_KS_RANGE_LAZY_WARM_ENERGY` now selects the existing |
| `range-eri` | **Experimental range ERI raw and weighted shell endpoints** — These bundles accept numerical correctness of the explicit CPU/CUDA range |
| `range-separated-df-stable-20261015` | **Complete range-separated DF after stable force response — 2026-10-15** — This evidence supersedes the practical-auxiliary **numerical limitation** in |
| `readme-cbs-20261013` | **GPU DF-CCSD(T)/CBS: QM7 C1–C7 complete energy and analytic forces** — This campaign measures the production implementation at master |
| `readme-refresh-20261025` | **Final HF/DFT README refresh (2026-10-25)** — [Direct figure](../../../assets/readme-direct-defaults.svg) · [DF figure](../../../assets/readme-df-defaults.svg) · [All timings](timings.md |
| `scf-validation-gemm-20261024` | **Optional BLAS products in physical SCF validation** — Frozen source: `f088d3fcd30435c125a5b92422e4d91088884977`, based on master |
| `sgdml-ccsdt-pilot-20261128` | **sGDML CCSD(T) label-production pilot** — Can GenerativeQC DF-CCSD(T) analytic forces produce high-accuracy labels at |
| `shared-fp64-anchor-trial-20261105` | **Shared strict-FP64 anchor trial, 2026-11-05** — **Decision: inconclusive complete trial; strict default unchanged.** The shared |
| `t1x-wb97mv-h100-20261203` | **Transition1x ωB97M-V label production on one H100: GenerativeQC and GPU4PySCF** — This directory holds the timing and agreement measurement for ωB97M-V/6-31G(d) energies and analytic forces on a fixed sample of Transition1 |
| `t1x-wb97x-h100-20261208` | **Transition1x ωB97X label production on one H100: GenerativeQC and GPU4PySCF** — This directory holds the timing and agreement measurements for ωB97X/6-31G(d) energies and analytic forces on a fixed sample of Transition1x |
| `t1x-wb97x-h100-20261209` | **Transition1x ωB97X label production on one H100: GenerativeQC build G and GPU4PySCF** — This directory repeats the build-F measurement of `../t1x-wb97x-h100-20261208/` on GenerativeQC build G. That measurement times ωB97X/6-31G( |
| `t1x-wb97x-rtx5090-20261208` | **Transition1x ωB97X/6-31G(d) label production on RTX 5090: GenerativeQC and GPU4PySCF** — This directory records the independent NVIDIA GeForce RTX 5090 (`sm_120`) optimization, entry-gate, and formal measurement campaign comparin |
| `vv10-history-cold-20261107` | **Rejected frozen-VV10 history pilot** — This #2976 follow-up qualifies the existing #3037 implementation, not a new |
| `wb-range-reuse-20261023` | **WB bounded reuse: complete cold endpoints** — Measured source: `c7eec7ed780e2a72b449edf995c8041ec30806f7`. |
| `wb97mv-active-ao-20261003` | **Matched ωB97M-V energy and analytic-force endpoints** — The explicitly enabled joint SCF/force active-AO integration has lower complete |
| `wb97mv-cold-admission-20261004` | **WB97M-V preliminary-density lifecycle control** — This frozen RTX 5090 experiment composes resident AO/indexed forces with #1807's |
| `wb97mv-tzvpd-cold-20261004` | **Full def2-TZVPD WB97M-V: validated through 12 atoms** — The complete spherical def2-TZVPD candidate is faster than paired GPU4PySCF |
| `xc-bounded-cross-20261024` | **Bounded FP64 XC cross-product proof** — Measured baseline: `f088d3fcd30435c125a5b92422e4d91088884977`. |
| `xc-potential-unroll4-20261101` | **Portable CUDA XC potential loop unrolling** — This campaign measures bounded unrolling of the generated CUDA XC potential |
| `xc-spatial-bisection-20261023` | **Explicit spatial bisection: water96 endpoints** — Measured source: `f7aa8c87087608b2f07d63eb5cfe564312566c44`. |

## Phase 3 retired historical campaigns (2026-12-14)

Source snapshot: `5f4ff21bb2f6c9749b12b076991cdbd7b5d8cc84` (published `master`).
Restore offline via:

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-checkout-20261214-phase3/snapshot.manifest.json \
  --output .artifacts/retention-checkout-20261214-phase3
```

| Campaign | Title & summary |
| --- | --- |
| `a100-native-stages-20261102` | **Source-bound A100 acceptance for PRs 2902 and 2900** — The exact 868,556-byte molecular receipt stream is retained in existing merged Git history through `molecular/historical-snapshot.json`. The CPU reader verifies |
| `acceptance-closeout-20260922` | **Acceptance closeout audit — 2026-09-22** — This audit records completed checks and explicit failures for issues whose implementation was reported complete. It does not qualify the full production |
| `becke-normalize-20261006` | **Ordered Cooperative Becke Normalization** — This publication retains complete PBE0/def2-SVP RKS E+F pairs on n2's RTX PRO 6000 Blackwell, under finite `main/gpu:pro6000:1` Slurm allocations and ccache. |
| `bounded-dft-schedules-2475-2479` | **Bounded DFT scheduling experiments: #2475–#2479** — Qualification retains the existing defaults. Of 110 planned 12-call populations, 109 complete and 1 reaches the unchanged 1800-second point limit. |
| `cbs-fast-diagnosis-20261021` | **CCSD(T)/CBS Fast bottleneck diagnosis** — This follow-up to PR #2648 investigates why the published Fast mode has limited complete energy-and-force speedup. It does **not** promote a new default or |
| `cc-eri-orbits-20261003` | **cc-eri-orbits-20261003** — Historical campaign payloads retired to Git history. |
| `cc-force-phases-20261003` | **cc-force-phases-20261003** — Historical campaign payloads retired to Git history. |
| `cc-source-orbits-20261003` | **cc-source-orbits-20261003** — Historical campaign payloads retired to Git history. |
| `cuda-ks-seed-products-20261101` | **CUDA KS seed-validation products** — This campaign measures borrowing the existing FP64 GPU matrix provider for large CUDA KS seed validation. The seed, scientific equations, quadratures, |
| `df-hf-preconvergence-default-20261009` | **df-hf-preconvergence-default-20261009** — The original source patches are retained as XZ files. Before applying a patch, restore its original filename with `xz -dc NAME.patch.xz > NAME.patch`. |
| `dft-shared-rys-streaming-20261108` | **Native DFT shared-Rys XY streaming qualification** — Run `PYTHONPATH=.:python python benchmarks/results/dft-shared-rys-streaming-20261108/replay.py`. Replay uses complete retained FP64 energy/force/settings/work r |
| `dft-streaming-master-20261109` | **New-master native DFT streaming qualification** — This cohort qualifies the independent DFT optimization in PR #3051 against master `2bf3fd98da9c6cfba46ca83345e63e1d934e4780`, including its new derivative/AO |
| `force-class-domains-20261010` | **Exact mixed-f force class-domain qualification** — This source-matched cold ethane CCSD(T) E+F campaign qualifies execution-domain partitioning, not a new integral equation, precision policy or universal speedup |
| `hybrid-provider-crossover-20261013` | **Installed RTX 5090 hybrid-provider evidence, 2026-10-13** — This campaign records complete native 48-atom endpoints and independently accepted non-water coverage. Its conclusion for #2054 is that no qualified |
| `hybrid-provider-crossover-2054` | **#2054 hybrid provider crossover pilot** — This directory owns a benchmark protocol, not a crossover conclusion. The source-matched runner is [`tools/benchmark_hybrid_provider_crossover.py`](../../../too |
| `issue949-matched-768-20260923` | **Issue #949: matched 768-AO DF response qualification** — This directory contains a bounded protocol for the remaining complete energy-plus-force comparison. It is not a completed qualification receipt until |
| `lambda-frontier-20261010` | **Owner-local Lambda invariant frontier: cold ethane E+F** — Measured baseline: merged master `7685c251ded6c986b3cb63336e3c1cd31c0cd739`. Candidate: that exact base plus `measured-source.patch.gz`, **dirty**, not an |
| `occupied-xc-functionals-20261105` | **Cross-functional occupied-XC endpoint survey** — This survey asks whether the recovered generic initializer benefits functionals other than r2SCAN. **Yes for a qualified M06-2X population, but not universally: |
| `readme-cbs-fast-20261020` | **Standard and Fast DF-CCSD(T)/CBS: QM7 C1–C7** — The homepage curves are fresh measurements of both policies with the same native binary and physical GPU within each pair. See [complete timings, |
| `readme-defaults-20261020` | **README default-configuration endpoints (2026-10-20)** — Superseded by the [qualified README comparison](../readme-unified-20261021/README.md). This historical campaign retains its [original timings](timings.md); the  |
| `readme-final-20261024` | **Default-grid README comparison (2026-10-25)** — [Direct figure](../../../assets/readme-direct-defaults.svg) · [DF figure](../../../assets/readme-df-defaults.svg) · [All timings](timings.md) · [Executed work]( |
| `selective-eri-rhf-partial-20261011` | **Selective canonical ERI residency: scoped RHF E+F experiment** — The measured source is frozen master `637466c624c4c4c4dd4eb7c511a2c88675744325` plus `measured-endpoint-source.patch.xz`. It uses an experimental 14-bucket mask |
| `wb97mv-hessian-bounded-scaling-20261016` | **Bounded larger-than-water WB97M-V Hessian observations** — Measured October 16, 2026 on one Slurm-assigned NVIDIA GeForce RTX 5090 (32 GiB class), CUDA 12.9, GPU4PySCF 1.8.1 / PySCF 2.14.0 / CuPy 13.6.0. |
| `wb97mv-hessian-direction-reuse-20261016` | **Native WB97M-V Hessian direction/symmetry reuse** — Measured candidate: `5aa703721fdce6a220838676af615d574f0fed05` (clean compiled inputs). Native baseline: `f37f96a1c3fee0da04ea0cc2c490f04140d65ae6` (clean merge |
| `wb97mv-hessian-dispatch-20261017` | **Bounded WB97M-V Hessian dispatch optimization** — The four paired cases and ethane controls use the same-node RTX 5090 for a linked C++ CUDA compiler-AD Hessian. The corrected DF/ECP qualification and |
| `wb97mv-hessian-matched-cphf-20261016` | **Grid-aligned native WB97M-V Hessian comparison** — Measured source: `17c539db5aa05dce9e2396aef814732f68cdfcb6`. Slurm 3241 used an exclusive node2 allocation and one Slurm-visible NVIDIA RTX PRO 6000 Blackwell w |
| `wb97mv-vv10-default-20261018` | **Production default: bounded frozen-VV10 inner relaxation** — This is the production-default follow-up to the [original experiment](../wb97mv-vv10-inner-20261018/README.md). Base revision: `e4aff7810b0462204831eb5168f19b6e |
