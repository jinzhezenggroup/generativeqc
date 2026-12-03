# Decision: Close #2227 (R6.7 20-domain call-path audit) and #933 (prepared lifecycle and resource accounting)

Status: implemented
Date: 2026-12-03

## Problem

Tracking issue `#2227` (`[Tracking] Retire Python production orchestration in favor of the shared C++ runtime`) and infrastructure tracker `#933` (`[Infrastructure F] Unify CPU/CUDA prepared lifecycle, execution context, and resource accounting`) required a final post-integration actual call-path closure audit across all 20 delivery-ledger domains (`manifests/maintenance/python_native_runtime_delivery.json`) once every R0–R6 implementation slice landed on `master`, alongside closure of `#926` (scientific ownership, closed via `#3475`) and `#932` (response/derivative handoff, closed via `#3490`).

## Decision

Audit all 20 baseline delivery domains against integrated `master` `2437980a578bedf1a6a3ddc8846ad4fa17d55aef`, refresh `manifests/maintenance/python_native_runtime_delivery.json` to that exact commit, and close `#933` and `#2227` (R6.7) with every remaining Python call path explicitly classified as wrapper, intentional compiler/oracle, offline metadata estimate, explicit custom-operator/type hook, or documented bounded exception.

### 20-Domain Actual Call-Path Disposition (`2437980a578bedf1a6a3ddc8846ad4fa17d55aef`)

| # | Delivery Row | Final State | Authoritative Owner / Merged PRs | Retained Python Boundary (if any) |
| --- | --- | --- | --- | --- |
| 1 | `hf-energy-force` | `native-dispatch` | `src/methods/hf_method.cpp`, `src/api/c_api_batch.cpp`, `#3460` | Wrapper only |
| 2 | `ks-energy` | `native-dispatch` | `src/methods/dft_method.cpp`, `src/methods/named_ks_catalog.cpp` | Wrapper only |
| 3 | `ks-native-df-force` | `native-dispatch` | `src/methods/dft_method.cpp`, `src/api/ks_cpu_df_host_budget.hpp`, `#3466`, `#3492` | Wrapper only |
| 4 | `ks-python-cpu-force` | `native-dispatch` | `src/methods/dft_method.cpp` (`#3400`, `#3431`) | Wrapper only (`_public_dft_cpu_force` is private diagnostic only) |
| 5 | `ks-python-cuda-force` | `native-dispatch` | `src/methods/dft_method.cpp`, `src/dft/native_stationary_runtime.cuh` (`#3401`–`#3408`, `#3434`, `#3438`, `#3467`, `#3486`) | Wrapper only (`_public_dft_cuda_force` is private diagnostic/qualification hook only) |
| 6 | `posthf-energy-force` | `native-dispatch` | `src/api/c_api_cbs.cpp`, `src/methods/{mp2,ump2,rccsd,rccsdt,uccsd,df_rccsdt}_method.cpp` (`#3244`, `#3415`, `#3441`, `#3457`) | Wrapper only (`CBSBasis` explicit caller value object; global CBS `ResourceBudget` explicitly refused per R2.7; CPU RCCSD NumPy/TensorIR exception classified in `#926`/`#3475`) |
| 7 | `gfn2-energy-force` | `native-dispatch` | `src/methods/xtb_method.cpp`, `src/xtb/native/` (`#3475`) | Wrapper only (global `ResourceBudget` explicitly refused per R2.7) |
| 8 | `wb97mv-native-cuda-second-order` | `native-dispatch` | `src/api/c_api_ks_hessian.cpp`, `src/dft/cuda_ks_wb97mv_hessian.cu` (`#3447`, `#3490`, `#3494`) | Wrapper only |
| 9 | `ks-molecular-second-order` | `partial-cutover` | `src/api/c_api_ks_host_hessian.cpp`, `src/api/c_api_ks_hessian.cpp` (`#3437`, `#3449`, `#3469`, `#3471`, `#3490`) | Bounded exception: CPU-only `composite_rks_hessian` for non-linked CPU composites and opt-in non-linked D3 compatibility (`2026-12-03-r35-response-handoff-closure.md`); public `rks_hessian` fallback, `hessian_cli.py`, and default runtime D3 codegen retired |
| 10 | `shared-response-control` | `partial-cutover` | `src/response/{native_gmres,resident_gmres}.cpp`, `src/response/cuda_{cpks,gmres}.cu` (`#3436`, `#3455`, `#3490`) | Bounded exception: user-supplied custom Python linear-operator callbacks in `response_solver.py` and opt-in `Calculator.stable_singlepoint` |
| 11 | `resource-planning` | `partial-cutover` | `src/api/c_api_resource_planning.cpp`, `src/api/ks_{cpu_df,cpu_direct,cuda}_host_budget.hpp` (`#3280`, `#3395`, `#3413`, `#3416`, `#3427`, `#3447`, `#3456`, `#3460`, `#3462`, `#3463`, `#3465`, `#3466`, `#3474`, `#3492`) | Explicit offline (`library=None`) portable metadata estimates in `resources_planning.py`/`resources_ks.py`; never used as a fallback for a selected native library |
| 12 | `automatic-and-progressive-policy` | `partial-cutover` | `src/scf/progressive_hf.hpp`, `include/generativeqc/progressive_hf.h`, `src/api/c_api_{calculation,precision_admission,warm_seed}.cpp` (`#3426`, `#3441`, `#3442`, `#3451`, `#3454`, `#3468`, `#3471`, `#3476`) | Explicit custom-type/out-of-ABI research hooks in `force_aware_scf.py` and offline calibration metadata in `accuracy.py` |
| 13 | `prepared-snapshot-grid-ao-lifetime` | `partial-cutover` | `src/api/c_api_ks_snapshot.cpp`, `src/dft/cuda_ks_resident_grid.hpp`, `src/dft/cuda_xc_transition_integer.cuh` (`#3407`, `#3431`, `#3467`, `#3486`, `#3494`) | Public `PreparedBatch.execute` never constructs `SnapshotGridCache`, `_resident_ao_maps`, `_ResidentNonlocalForceOwner`, or `PreparedStationaryCudaExecution`; retained strictly for private diagnostic hooks and CPU-only `composite_rks_hessian` |
| 14 | `method-and-basis-resolution` | `partial-cutover` | `src/methods/named_ks_catalog.cpp`, `src/api/c_api_basis_builtin.cpp`, `src/molecule/basis_{catalog,template}.cpp` (`#3409`, `#3410`, `#3412`, `#3415`, `#3429`, `#3439`, `#3457`) | Explicit custom `MethodIR` / custom user-basis compiler lowering (`ks.py`, `_model_resolution.py`); default built-in options and role-aware auxiliary basis expansion are native |
| 15 | `native-cli-resource-profile` | `native-dispatch` | `src/cli/{main,resources,profiles}.cpp` (`#3462`, `#3471`, `#3492`) | None (Python-free native CLI) |
| 16 | `explicit-tuning-compiler` | `intentional-python` | `python/generativeqc/{tune_cli,autotune}.py` | Intentional explicit autotune compiler tool |
| 17 | `prepared-corrections-and-nonlocal` | `partial-cutover` | `src/api/c_api_{d3,d4,gcp,nonlocal}.cpp`, `src/methods/named_ks_catalog.cpp` (`#3448`, `#3449`, `#3462`, `#3463`, `#3486`) | Explicit standalone/custom correction composition and non-linked CPU composite D3(BJ) compatibility |
| 18 | `explicit-symbolic-compiler` | `intentional-python` | `python/generativeqc_compiler/` | Intentional symbolic IR/AD compiler authority |
| 19 | `independent-oracles` | `intentional-python` | `tests/` | Intentional independent reference/finite-difference oracles |
| 20 | `old-native-library-compatibility` | `compatibility` | `#3440` (`2026-12-02-r66-current-runtime-closure.md`) | Explicit offline and legacy v1-stub boundaries only; selected-native errors always fail closed |

### `#933` Prepared Lifecycle, Resource Accounting, and Vendor-Boundary Closure

- **Authoritative CPU/CUDA leases and inventories:** Direct and fitted CPU HF (`#3460`), Direct/DF-J/DF-JK/meta-GGA/D3/D4/r2SCAN-3c/VV10/packed-ERI/ECP/preliminary-guess CPU KS (`#3395`, `#3456`, `#3462`, `#3463`, `#3466`, `#3492`), Direct and fitted CUDA KS across LDA/PBE/PBE0/B3LYP/r2SCAN/r2SCAN+rVV10/WB97M-V/range-PBE/ECP/cold-guesses (`#3280`, `#3413`, `#3416`, `#3427`, `#3465`, `#3474`), and CUDA Hessian overlapped device capacity (`#3447`) all execute through shared native `HostResourceLedger` / `PreparedDeviceResources` leases with exact-cap acceptance, 1-byte-short `MemoryError` refusal, cold/warm/moved-geometry isolation, and zero-leak cleanup on close or failure.
- **Zero remaining vendor-boundary migrations:** `#3494` (`cbee95437`) encapsulated the last `"migration"` cuBLAS handle (`integer_blas` in `src/dft/cuda_ks_wb97mv_response.cu`) inside `transition_integer::Provider` in `src/dft/cuda_xc_transition_integer.cuh`, bringing `manifests/maintenance/vendor_boundaries.json` to 37 files, 0 errors, and 0 remaining migrations.
- **Original water96 failure resolved:** `#3280` reduced the water96/def2-SVP spherical PBE0 Direct tile-1024 E/F host estimate from 11,191,902,709,824 to 2,316,819,264 bytes and qualified it on real RTX 5090 hardware.

## Rejected alternatives

- **Deleting private diagnostic hooks (`_public_dft_cpu_force`, `_public_dft_cuda_force`) or offline metadata planning (`library=None`):** Offline qualification tooling (`tools/dft_mp_v1/qualify_capacity.py`, `tools/cuda_schedule_trials.py`) and offline capacity estimation intentionally depend on those private/offline surfaces. Behavioral tests prove public production `PreparedBatch.execute` never enters them.
- **Porting explicit custom Python operator callbacks (`response_solver.py`), custom `MethodIR` lowering, or CPU-only `composite_rks_hessian` speculatively:** Each is explicitly scoped and documented as a bounded exception rather than unverified runtime debt.

## Invariants

- Public `PreparedBatch.execute` and `Calculator` production paths never invoke `_public_dft_cpu_force`, `_public_dft_cuda_force`, `rks_hessian`, or silent Python/JIT fallbacks on native refusal.
- Selected-native resource failures never fall back to portable/offline estimates or unbudgeted execution.
- `manifests/maintenance/vendor_boundaries.json` must remain at 0 `"migration"` entries; any new vendor handle belongs inside a classified provider under `#933` resource/lifetime contracts.
- `tools/check_native_runtime_ownership.py --include-delivery` validates all 20 delivery rows and file anchors against `2437980a578bedf1a6a3ddc8846ad4fa17d55aef`.

## Evidence

Verified directly on integrated `master` `2437980a578bedf1a6a3ddc8846ad4fa17d55aef`:

- `python3 tools/check_vendor_boundaries.py`: 37 vendor boundary files, 0 errors, 0 `migration` entries.
- `python3 tools/check_provider_selection_boundaries.py`: 5 provider-selection files, 0 errors.
- `python3 tools/check_native_runtime_ownership.py --include-delivery`: 20 baseline + 20 delivery rows validated at `2437980a578bedf1a6a3ddc8846ad4fa17d55aef`.
- Python integrated suites (`test_rks_hessian_production_owner.py`, `test_response_production_owner.py`, `test_cuda_auto_dispersion_and_lifetime.py`, `test_cpu_meta_gga_host_leases.py`, `test_native_direct_cpu_ks_host_pool.py`, `test_ks_cuda_host_resources.py`, `test_native_basis_template.py`): **248 passed, 9 skipped, 0 failed** (55.48s).
- CTest (`generativeqc_cli_runtime_contract`, `generativeqc_progressive_hf_tests`, `generativeqc_ks_host_hessian_frontend_parity`, and all 10 installed SDK contract targets): **13/13 passed** (`cli_runtime` 57.87s + 12/12 SDK/parity/progressive_hf 20.34s).
- Real Slurm RTX 5090 (`sm_120`, `n4`) receipts from merged constituent PRs: `#3474` (38/38 CUDA KS host-lease cases), `#3486` (22/22 CUDA `precision="auto"` dispersion cases), `#3490` (60/60 CUDA Hessian/HVP/CLI/budget/AUTO/ECP cases), `#3494` (7/7 `test_semilocal_cartesian_hessian_cuda.py` cases).

## Consequences

- `#2227`, `#926`, `#932`, and `#933` close with an auditable 20-domain call-path ledger and zero unclassified Python production controllers.
- Future feature expansions (new arbitrary XC expressions `#2330`, GFN2 expansions `#2828`, new linked CPU composite Hessians, or global correlated/CBS `ResourceBudget`) proceed as independent scoped features with their own independent numerical and complete-endpoint qualification gates.

## Revisit when

- A new linked native CPU composite Hessian owner retires `composite_rks_hessian`, or
- A new correlated/GFN2 global `ResourceBudget` contract is introduced, or
- A future runtime migration adds or retires a production frontend/backend boundary.

## References

- Tracking issues: `#2227` (R0–R6), `#926` (closed by `#3475`), `#932` (closed by `#3490`), `#933` (closed by this audit).
- Delivery ledger: `manifests/maintenance/python_native_runtime_delivery.json` (audited at `2437980a578bedf1a6a3ddc8846ad4fa17d55aef`).
- Companion closure notes:
  - `.agents/notes/implemented/compatibility/2026-12-02-r66-current-runtime-closure.md`
  - `.agents/notes/implemented/architecture/2026-12-03-r62-r63-lifetime-and-cuda-auto-dispersion.md`
  - `.agents/notes/implemented/architecture/2026-12-03-r35-response-handoff-closure.md`
  - `.agents/notes/implemented/architecture/2026-12-03-cpu-meta-gga-host-leases.md`
