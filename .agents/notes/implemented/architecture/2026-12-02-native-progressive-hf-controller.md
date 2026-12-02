# Native End-to-End Progressive HF Execution Controller (R4.4)

- **Date:** 2026-12-02
- **Status:** Implemented
- **Tracking:** Refs #2227 R4.4

## Context

Prior to this change, `generativeqc_progressive_hf_run_v1` / `run_v2` owned the
stage ordering and reverse-order cleanup schedule for `run_progressive_hf`, but
built-in `Calculator` runs still bounced back into Python for every stage
(`PREPARE_SOURCE`, `EXECUTE_SOURCE`, `PREPARE_TARGET`, `PROJECT`,
`EXECUTE_TARGET`, `RETAIN_TARGET`, `CLOSE_TARGET`, `CLOSE_SOURCE`, and
`AUDIT_TARGET`). In addition, `_progressive_native_handle_transfer` declined
transfers whenever `initial_guess` or `density_fitting` was set (producing
`native-v2-0` on default RHF Hückel runs and `native-v2-1` on fitted runs),
`projected_singlepoint` still drove its own Python `prepare_batch` / `execute` /
`initialize_from` sequence, `FleetPlan::project_fleet` rejected CUDA HF fleets,
and `physical_audit` rejected scalar ECP and CUDA contexts.

## Decision

1. **Single-call native progressive HF transaction
   (`generativeqc_progressive_hf_execute_v1`):** Added a transactional private
   C API in `src/scf/progressive_hf.hpp` and `src/api/c_api_progressive_hf.cpp`
   that owns the entire two-stage progressive HF lifecycle in C++ for built-in
   CPU and CUDA RHF/UHF `Calculator` pairs:
   - validates descriptors, ABI versions, and non-overlapping output buffers
     before touching caller storage;
   - creates and owns `source_context`/`source_batch` and
     `target_context`/`target_batch` via RAII guards;
   - executes source SCF (energy-only), projects density into target via
     `FleetPlan::initialize_from(..., allow_cuda=true)` when source succeeds
     (falling back cold on source failure, budget refusal, or projection
     rejection), executes target SCF (energy + optional forces), and retains
     the converged target density;
   - destroys target batch/context then source batch/context strictly BEFORE
     running the optional independent fixed-density target physical residual
     audit; and
   - publishes detached stage results, projection diagnostics, timings, receipt
     masks, retained density, forces, and audit observations atomically.
2. **Backend-aware physical audit & ECP support (`src/scf/hf_physical_audit.hpp`,
   `src/api/c_api_hf_physical_audit.cpp`):** Extended `physical_audit` to
   charge CPU scalar ECP workspace via `generativeqc_resource_ecp_workspace_v1`
   and evaluate CPU ECP and CUDA Fock providers via `PreparedFockPlan`
   (exposed additively as `generativeqc_hf_physical_audit_{query_,}v2` while
   preserving the unchanged `v1` CPU-only ABI). An explicit
   `min_provider_host_bytes` floor preserves preliminary-guess and CUDA host
   reservations without weakening historical verification budgets.
3. **Cross-backend host projection (`src/scf/fleet.cpp`, `src/scf/fleet_projection.cpp`):**
   Tracked `projection_sources_` unconditionally across CPU and CUDA `FleetPlan`
   instances and allowed `allow_cuda=true` inside the native progressive
   controller while keeping the legacy `generativeqc_hf_fleet_initialize_cpu_v1`
   contract unchanged.
4. **Explicit boundary retained:** Custom/duck-typed calculators, external
   `ResourceBudget` leases, custom `ProjectionPolicy` subclasses, and older
   `v1`/`v2`-only libraries intentionally keep the synchronous `run_hf_schedule`
   callback protocol and compatibility wrappers.

## Verification

- Native C++ (`generativeqc_progressive_hf_tests`,
  `generativeqc_hf_physical_audit_tests`): direct transactional argument/ABI
  checks, Direct/DF RHF/UHF end-to-end execution, failed-source cold fallback,
  and 1-byte verification budget exhaustion before Fock rebuild.
- Python CPU + independent PySCF suites (`test_progressive_controller_native.py`,
  `test_progressive_hf.py`, `test_native_progressive_execution.py`,
  `test_native_hf_physical_audit.py`, `test_native_fleet_projection.py`):
  verifies `execution_owner == "native-v3-cpu"` with `prepare_batch`,
  `PreparedBatch.execute`, `initialize_from`, `_retained_density`, and
  `_audit_target_physical_residual_python` monkeypatch-forbidden for Direct/DF,
  default `initial_guess="auto"`, `projected_singlepoint`, and scalar ECP.
- Real RTX 5090 CUDA build + execution via Slurm (`srun --partition=main
  --gres=gpu:5090:1 ...`): verifies `execution_owner == "native-v3-cuda"` with
  native projection and native CUDA fixed-density physical audit.
