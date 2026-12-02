# Decision: Bind native CPU meta-GGA global host leases across Direct, DF-J, and nonlocal KS (R2.2)

Status: implemented
Date: 2026-12-03

## Problem
After #3395 (CPU `r2SCAN-3c`), #3456 (composed preliminary inventory), #3460
(CPU HF host leases), #3463 (CPU VV10/rVV10 pair admission and
`screened_weights` SCF scratch), #3466 (explicit CPU PBE0 DF-JK host leases),
and #3462 (Direct CPU KS host leases across D3/D4/packed-ERI/ECP/preliminary
guesses), the final remaining gap in #2227 **R2.2** was an obsolete CPU
meta-GGA refusal in `python/generativeqc/resources_ks.py`
(`KS planning does not yet account for tau-dependent native XC workspace`),
along with admitting standalone CPU meta-GGAs (`r2scan-rks`/`uks`,
`r2scan-d4(bj-eeq-atm)-rks`/`uks`, `m06-2x-rks`/`uks`, `mn15-rks`/`uks`) in
the native Direct/DF-J host-lease owners and CLI `resources`/`run --host-bytes`.

## Decision
1. **Confirm exact CPU meta-GGA host workspace accounting:**
   - `src/dft/xc.cpp` evaluates point-local `tau` on the existing first-order
     AO tile during SCF (`host_xc_ao_tile_elements(n, count, 1)`) without
     allocating the GGA panel workspace or the legacy restricted GGA AO cache,
     and uses the second-order AO tile (`cpu_stationary_xc_workspace_bytes`)
     during stationary force pullback — both already accounted for in
     `src/scf/ks_host_resources.hpp` and `src/dft/host_force_resources.hpp`.
2. **Retire the obsolete `requires_tau` CPU refusal and disable the GGA AO cache for CPU meta-GGAs:**
   - Remove the `requires_tau` CPU refusal in `python/generativeqc/resources_ks.py`
     and bind `ao_grid_cache_policy = "disabled-native-cpu-mgga-v1"` /
     `ao_grid_cache_cap = 0` (`ao_cache_bytes = 0`), matching `r2scan-3c`.
   - Admit `native-cpu-force-v1` dense force inventories for local/full-range
     CPU meta-GGAs (`r2scan`, `r2scan-d4`, `m06-2x`, `mn15`).
   - Add `r2scan-rks`/`r2scan-uks` to `cpu_df_energy_program`
     (`src/methods/named_ks_catalog.cpp`) so both Direct and DF-J CPU `r2SCAN`
     bind native host leases with `ao_cache_bytes = 0`
     (`src/api/ks_cpu_df_host_budget.hpp`, `src/api/ks_cpu_direct_host_budget.hpp`).
   - Admit `m06-2x-rks`/`uks`, `mn15-rks`/`uks`, and `r2scan-d4(bj-eeq-atm)-rks`/`uks`
     in `CpuKsDirectHostAdmission` (`src/api/ks_cpu_direct_host_budget.hpp`),
     `direct_cpu_d4_program` (`python/generativeqc/_named_ks.py`), and native
     CLI `resources` / `run --host-bytes` (`src/cli/resources.cpp`).

## Rejected alternatives
- **Adding a separate synthetic tau buffer estimate:** Rejected because
  `src/dft/xc.cpp` computes `tau` point-locally in registers from the already
  budgeted first-order (SCF) or second-order (force) AO tile; charging a
  nonexistent buffer would create false OOM refusals and break exact-cap
  admission.

## Invariants
- CPU meta-GGA host inventories always use `ao_cache_bytes = 0` across Python
  (`resources_ks.py`), C++ Direct/DF host admission
  (`ks_cpu_direct_host_budget.hpp`, `ks_cpu_df_host_budget.hpp`), and native
  CLI (`src/cli/resources.cpp`).
- Exact-cap shared `HostResources` / `ResourceBudget` / CLI `--host-bytes`
  execution succeeds across cold and moved geometries and matches unbudgeted
  results; one byte short fails closed before allocation.
- Packed spherical ERI plans continue to reject meta-GGA / range-separated /
  nonlocal models.

## Evidence
- `generativeqc_named_ks_catalog_tests`: passed with `r2scan-rks`/`r2scan-uks`
  admitted in `generativeqc_ks_cpu_df_energy_program_v1`.
- `tests/python/test_cpu_meta_gga_host_leases.py`: covers Direct E/F exact-cap
  + 1-byte-short + moved-geometry + unbudgeted parity for `r2scan-rks`/`uks`,
  `r2scan-d4(bj-eeq-atm)-rks`/`uks`, `m06-2x-rks`/`uks`, `mn15-rks`/`uks`;
  DF-J E/F exact-cap + 1-byte-short + parity for `r2scan-rks`/`uks`;
  nonlocal `r2scan+rvv10-rks` and `wb97m-v-rks` resource planning; and native
  CLI `resources` + `run --host-bytes` for Direct and DF-J `r2scan-rks`.

## Consequences
- Completes the final CPU meta-GGA global host-lease remainder of #2227 R2.2.

## Revisit when
- If CPU meta-GGA SCF ever introduces a persistent whole-grid AO cache or a
  separate grid-wide tau panel, charge that exact storage in
  `ks_host_resources.hpp` before enabling it.

## References
- Tracking issue: #2227 (R2.2), #933
- Prior PRs: #3395, #3456, #3460, #3462, #3463, #3466
