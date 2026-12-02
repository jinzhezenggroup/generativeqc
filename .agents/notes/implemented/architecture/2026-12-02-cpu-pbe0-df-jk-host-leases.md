# Explicit CPU PBE0 DF-JK Shared Native Host Leases

- **Status**: Implemented
- **Refs**: `#2227` (`R2.2`)
- **Date**: 2026-12-02

## Context

Previously, `CpuKsHostAdmission` (`src/api/ks_cpu_df_host_budget.hpp`), the CLI (`src/cli/resources.cpp`, `src/cli/main.cpp`), and the Python frontend (`python/generativeqc/resources_ks.py`, `python/generativeqc/calculator.py`) admitted shared native `HostResources` leases only for DF-J CPU semilocal KS (`pbe-rks/uks`, `lda-rks/uks`, `r2scan-rks/uks`, `r2scan-3c`). Explicit `--density-fitting cpu` PBE0 (`pbe0-rks`, `pbe0-uks`) executes CPU DF-JK exchange and exchange reverse-weight contractions whose scratch requirements exceed DF-J, and therefore refused host-resource planning across all frontends.

## Decision

1. **Distinct DF-JK inventory accounting (`src/scf/ks_host_resources.hpp`)**:
   - Added `bool exchange = false;` to `CpuKsDfHostShape`.
   - For DF-JK (`exchange == true`), `df_apply` prices CPU exchange apply scratch (`8*naux + 8*n + 8*n^2*(spins + 4)`) and `df_force_source` prices exchange reverse-weight scratch (`6*tensor + 8*n^2 + 13*metric + 128*naux`) alongside `pullback` lift scratch, keeping DF-J quotes byte-identical.
2. **Explicit CPU DF-JK program catalog & C bridge (`src/methods/named_ks_catalog.*`, `src/api/c_api_resources.cpp`, `src/api/ks_cpu_df_host_budget.hpp`)**:
   - Added `cpu_df_jk_program(identity)` and `generativeqc_ks_cpu_df_jk_program_v1` matching exact `"pbe0-rks"` and `"pbe0-uks"`.
   - Exported `generativeqc_resource_ks_cpu_df_jk_fleet_v1` and wired `CpuKsHostAdmission` to admit explicit `GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE` PBE0 RKS/UKS (including scalar ECP with an explicit ECP-free auxiliary basis), while continuing to refuse `GENERATIVEQC_DENSITY_FITTING_AUTO` (which selects Direct on CPU PBE0) and unsupported hybrids (`b3lyp-*`).
3. **Cross-frontend SDK/CLI/Python parity (`src/cli/resources.cpp`, `src/cli/main.cpp`, `python/generativeqc/resources_ks.py`, `python/generativeqc/calculator.py`)**:
   - CLI `resources` emits `"host_fleet_composition": "native-cpu-df-jk-capacity"`, and CLI `run --host-bytes` acquires a live `HostResources` lease through `CpuKsHostAdmission` with atomic 1-byte-short refusal.
   - Python reports distinct schedule identities (`"native-cpu-df-jk-v1"` / `"native-cpu-df-jk-force-v1"`) and enforces exact-cap cold/warm/moved replay and energy-only force fences.

## Verification

- `ctest --test-dir build/cpu -R "^(generativeqc_ks_host_resource_tests|generativeqc_cli_runtime_contract)$"`: 2/2 passed.
- `pytest` across `test_cpu_pbe0_df_jk_host_lease.py`, `test_dft_df_public.py`, `test_cpu_df_r2scan3c_resource_lease.py`, `test_ks_host_resources.py`, `test_ks_fleet_resources.py`, `test_native_api_contracts.py`: 178 passed (0 failed), including PySCF DF-PBE0, 4-point central FD on scalar-ECP `NaH`/`NaH+`, and Python-free CLI `resources`/`run` parity.
- `python3 tools/check_native_api_contracts.py`: 199 c-function, 7 c-callback, 13 cpp-type, 71 cpp-operation covered.
