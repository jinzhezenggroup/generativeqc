# Native CPU HF Host Leases Across SDK, CLI, and Python

- **Date**: 2026-12-02
- **Tracking**: Refs #2227 R2.2
- **Scope**: `src/api/hf_cpu_host_budget.hpp`, `src/api/c_api_calculation.cpp`, `src/api/c_api_batch.cpp`, `include/generativeqc/generativeqc.h`, `include/generativeqc/generativeqc.hpp`, `src/cli/resources.cpp`, `src/cli/main.cpp`, `python/generativeqc/batch.py`

## Decision

Generalize `CpuHfHostAdmission` in `src/api/hf_cpu_host_budget.hpp` so every qualified FP64 CPU RHF/UHF provider binds a live native `HostResourceLease` against the exact shared inventory (`CpuHfHostFleetResources` + `generativeqc_resource_ecp_workspace_v1` + `cpu_direct_preliminary_inventory`) across all three front ends:

1. **Direct all-electron and scalar-ECP CPU RHF/UHF**: charges orbital shells/primitives, DIIS/Fock scratch, and (when ECP terms are present) the two-grid ECP workspace.
2. **All-electron CPU density-fitted RHF/UHF (`DENSITY_FITTING_CPU_REFERENCE`)**: validates the auxiliary basis (same atoms/geometry, ECP-free, through-g) and charges both spin channels and auxiliary integral/response workspace; ECP density fitting stays explicitly refused.
3. **Preliminary initial guesses**: composes retained seed bytes (summed across fleet items) and serialized preparation scratch (max across fleet items) for explicit/automatic CPU guesses on Direct RHF and Hcore/Huckel (including `AUTO_HUCKEL_CPU`) on fitted RHF, while automatic policies on UHF or fitted non-Huckel decline cleanly to zero bytes matching `resolve_automatic_preliminary_guess`.
4. **Fleet batch API**: expose `generativeqc_batch_prepare_with_host_resources_v1` (and `generativeqc::Batch::prepare_with_host_resources`) so Python `PreparedBatch` binds both caller-supplied `HostResources` pools and private leases for `ResourceBudget(host_bytes=...)` without falling back to unleased `generativeqc_batch_prepare`.
5. **CLI parity**: `generativeqc run --host-bytes` for CPU RHF/UHF now constructs a native `HostResources` pool, prepares `generativeqc::Calculation(context, system, method, pool)`, asserts exact byte equality between the live lease snapshot and the quoted peak, and removes the CLI-only Direct ECP UHF refusal.

## Alternatives Considered

- **Preflight-only host checks in CLI and Python**: rejected because preflight checks do not enforce shared pool serialization or protect concurrent owners sharing a `HostResources` cap.
- **Re-deriving preliminary/ECP bytes in Python before calling a raw byte-reservation API**: rejected because the native runtime must remain the sole authority over capacity derivation from validated systems and method descriptors.

## Revisit Triggers

- Adding density-fitted ECP Hartree-Fock execution once scientifically validated.
- Adding mixed-precision (`PRECISION_AUTO`) CPU HF host resource inventories.
