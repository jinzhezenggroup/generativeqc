# Decision: Close #558 (installed-wheel AOT-first activation and built-in/custom optimization inheritance)

Status: implemented
Date: 2026-12-03

## Problem

Tracking issue `#558` (`[Architecture] Unified programmable extension API for built-ins and advanced users`) remained open solely for two extension-contract acceptance items after `#2227` (R0–R6), `#926`, `#932`, `#933`, `#3296`, `#3424`, and `#3425` landed on `master`:

1. **Item A (Installed-wheel AOT-first / explicit activation contract):** `docs/maintainer/runtime_compilation.md` predated `#3467` / `#3486` / `#3498` (still describing `_public_dft_cuda_force` as a public fallback), and `tests/python/test_builtin_aot_no_toolchain.py` only covered source-tree CPU `rhf` (E+F) and `pbe-rks` (energy) without empty-cache verification, `ptxas`/`sccache`/`ccache` blocking, CUDA built-in coverage, explicit JIT/corrupt-AOT refusal, or an installed-wheel isolated-venv test.
2. **Item B (Actual built-in/custom optimization inheritance and observability):** Existing tests covered canonical `MethodIR` identity and mocked AOT routing, but did not verify end-to-end execution-selector parity (native catalog, resource planning, SCF/force schedule, work counts, and CUDA transport diagnostics) across cold, prepared, and moved geometries for equivalent built-in vs user-composed semilocal/hybrid recipes, nor record the exact surrounding-owner inheritance and bounded exceptions for compiled user XC expressions (`#3296`).

## Decision

1. **Refresh `docs/maintainer/runtime_compilation.md` at `7f27810b9c08e23a198e4f1d8d47846641`:** Document that public `PreparedBatch.execute` and `Calculator.singlepoint` dispatch CPU/CUDA DFT energy and forces exclusively to the native prepared runtime (`generativeqc_batch_execute` → `add_prepared_native_forces`), reclassify `_public_dft_cuda_force` and `_public_dft_cpu_force` as private diagnostic/qualification hooks, and summarize second-order native AOT vs bounded CPU `composite_rks_hessian` and explicit opt-in compilation surfaces.
2. **Eliminate two concrete name-spelling discontinuities in `python/generativeqc/calculator.py`:**
   - `_direct_cpu_sealed_energy_plan` previously gated on `self._method_name in ("pbe0-rks", "pbe0-uks", "b3lyp-rks", "b3lyp-uks")` in addition to `select_named_program(self._library, options.method_ir, BACKEND_CPU_REFERENCE)`. User-composed `MethodIR` recipes for PBE0/B3LYP carry the ingredient carrier `"pbe-rks"`/`"pbe-uks"` as `_method_name` and therefore missed sealed energy-only CPU Direct resource quoting. Removing the redundant `_method_name` check unifies selection strictly on canonical `MethodIR.identity` via the native catalog.
   - `_supports_fitted_ecp_basis` previously gated CPU Auto semilocal ECP admission on `self._method_name in ("lda-rks", "lda-uks", "pbe-rks", "pbe-uks")`, which misclassified user-composed PBE0 (carrier `"pbe-rks"`) as semilocal PBE. Replacing that check with canonical `MethodIR.identity` matching (`resolve_ks_method` for `lda-rks`/`lda-uks`/`pbe-rks`/`pbe-uks`) preserves exact semilocal admission regardless of spelling.
3. **Add executable end-to-end acceptance suites for Items A and B:**
   - `tests/python/test_builtin_aot_no_toolchain.py`: fresh-process toolchain-free tests (blocking `cc`, `c++`, `gcc`, `g++`, `clang`, `clang++`, `nvcc`, `ptxas`, `sccache`, `ccache`, `cmake`, `ninja`, `subprocess.Popen`, and toolkit env vars, with an empty writable JIT cache) covering CPU Direct/DF built-in E+F, CUDA built-in E+F (`rhf`, `pbe-rks`, `pbe0-rks`, `wb97m-v-rks`), explicit TensorIR JIT refusal, corrupt/missing packaged AOT refusal without degrading built-ins, and an isolated-venv installed-wheel gate (`GENERATIVEQC_TEST_WHEEL`).
   - `tests/python/test_extension_optimization_inheritance.py`: verifies identical native catalog selection, `estimate_resources` plans/diagnostics, `capabilities`, `ks_options`, `_native_dft_force_eligible`, energies/forces (`1e-12`), `ks_diagnostic`, and CUDA `ks_transport_diagnostics` across cold, prepared, and moved geometries for built-in vs user-composed `pbe-rks`, `pbe-uks`, `pbe0-rks`, `pbe0-uks` (CPU Direct/DF and CUDA Direct); verifies distinct routing for changed recipes (`PBE50` → `libxc:pbe50`, custom `3/8` hybrid → `None`, no PBE0 AOT aliasing); and verifies surrounding native owner inheritance and explicit exceptions for compiled user XC expressions (`#3296`) on CPU Direct, CPU DF-J, and CUDA Direct.

### Admitted providers/profiles and explicit bounded exceptions

- **Equivalent user-composed semilocal/hybrid `MethodIR`:** Automatically inherits the exact same native catalog program (`select_named_program`, `direct_cpu_host_program`, `select_cpu_df_energy_program`, `select_cpu_df_jk_program`), sealed CPU/CUDA resource planning, packaged stationary CUDA AOT profiles (`manifests/stationary_aot_profiles.json`), native Direct/DF Fock and stationary force owners, and warm prepared-batch density reuse as the corresponding built-in selector.
- **Changed user-composed `MethodIR` (e.g., `PBE50`, `3/8` exact exchange):** Resolves to a distinct `MethodIR.identity`, never aliases onto PBE0's AOT profile or sealed PBE0 CPU energy plan, and executes through the shared native GGA+exact-exchange SCF/force owners.
- **Compiled user XC expressions (`extensions.xc.compile_expression_method`, `#3296`):**
  - *Inherited generic surrounding owners (no name whitelist):* native AO/grid quadrature (`GridSpec`), native Direct Fock and CPU DF-J (`density_fitting="cpu"`) Coulomb builders, native DIIS/SCF iteration control, native moving-grid stationary nuclear forces (`generativeqc_internal_batch_prepare_user_xc_v1` → `add_prepared_native_forces`), prepared-batch warm-density reuse across moved geometries, CUDA Direct FP64 energy + Cartesian through-d stationary forces (`native_cuda_stationary_binding`) with `ks_diagnostic` and `ks_transport_diagnostics`, and CPU RKS `response_order=2` native HVP/Hessian (`#3437`).
  - *Explicit documented exceptions (fail-closed):* no global `ResourceBudget` or `cpu_packed_eri_maximum_bytes`, no preliminary SCF initial guess (uses Hcore), no `precision="auto"`, no CUDA density fitting or spherical d-shell CUDA forces (tracked separately in `#3423`), and no built-in-specific algebraic XC specialization for arbitrary user formulas.

## Rejected alternatives

- **Creating a second extension optimizer registry or name-mapping shim:** Rejected because canonical `MethodIR.identity` and native catalog lookups (`select_named_program`) already unify built-in and custom compositions when name-spelling checks are removed.
- **Modifying `pyproject.toml` wheel triggers for this tracker:** Rejected per `#558` guidance to reuse existing wheel workflows and scoped receipts rather than triggering an unrelated multi-arch CI wheel rebuild on a non-packaging PR.

## Invariants

- Ordinary built-in CPU and CUDA E+F calculations in a fresh process (source tree or installed wheel) with an empty writable JIT cache must never invoke compilers, `ptxas`, `sccache`/`ccache`, or subprocesses, and must write zero files into the JIT cache.
- Explicit JIT requests and corrupt/missing packaged AOT artifacts must fail closed without falling back to JIT or degrading subsequent built-ins.
- Equivalent built-in and user-composed `MethodIR` recipes must select identical native catalog programs, resource plans, SCF/force schedules, and CUDA transport behavior based on canonical `MethodIR.identity`, never `_method_name` spelling.

## Evidence

Verified on clean `origin/master` base `7f27810b9c08e23a198e4f1d8d47846641` with a freshly built `sm_120` CUDA wheel (`dist/generativeqc-0.1.0-py3-none-linux_x86_64.whl`, `sha256=5c5eddb7b6b7c4c7e32779ecada183cc799033704a5dea6a83b6623c53ad2ce8`, built with `sccache 0.16.0` + Ninja):

- `sccache --show-stats`: pre-build 0 requests / 0 hits; post-build 1377 compile requests (3421 executed, 257 cache hits including 193 CUBIN hits, 0 cache timeouts/errors).
- Real Slurm RTX 5090 (`sm_120`, driver `580.95.05`, `main` partition, `--gres=gpu:5090:1`) with `GENERATIVEQC_TEST_WHEEL`:
  - `test_builtin_aot_no_toolchain.py`: **8/8 passed** (CPU built-ins + RTX 5090 CUDA `rhf`/`pbe-rks`/`pbe0-rks`/`wb97m-v-rks` E+F + isolated-venv installed wheel CPU & CUDA E+F + native CLI + explicit JIT refusal + corrupt AOT refusal, 0 files written to empty JIT cache).
  - `test_extension_optimization_inheritance.py`: **11/11 passed** (CPU Direct/DF + RTX 5090 CUDA Direct built-in/custom parity across cold/prepared/moved geometries, changed-recipe routing, and CPU Direct/DF-J + RTX 5090 CUDA Direct compiled user XC inheritance).
  - Companion suites (`test_stationary_aot_no_compiler.py`, `test_stationary_aot_cuda.py`, `test_extensions.py`, `test_extension_import_activation.py`, `test_extension_tensor_capabilities.py`, `test_extension_xc_capability.py`, `test_extension_tensor_jit.py`, `test_extension_tensor_cuda_jit.py`, `test_packaging.py`): **192 passed, 9 skipped, 0 failed** in 65.39s.
- Documentation and repository checks:
  - `sphinx-build -b html -W --keep-going docs`: passed with 0 warnings.
  - Documentation pytest suite (`test_basis_catalog_docs.py`, `test_mp2_force_documentation.py`, `test_public_method_doc_discovery.py`, `test_public_method_docs.py`, `test_python_api_docs.py`): **85 passed**.
  - `ruff check`, `ruff format --check`, `check_compiler_structure.py` (641 modules, 0 errors), `check_public_api_docstrings.py`, `check_native_runtime_ownership.py --include-delivery`, `check_vendor_boundaries.py` (37 files, 0 errors), `evidence.py check`: all passed.

## Consequences

- Closes `#558` with verified CPU, RTX 5090 CUDA, and isolated-venv installed-wheel receipts for both remaining acceptance items (A and B).
- Independent future feature expansion (`#3423` for broader compiled user-expression DF/CUDA domains) remains tracked separately.

## Revisit when

- `#3423` widens compiled user XC expressions to CUDA density fitting or spherical d-shell forces, or
- A future packaging change alters wheel AOT payload layout or default compiler-activation boundaries.

## References

- Tracking issue: `#558`
- Companion closed trackers: `#2227`, `#926`, `#932`, `#933`, `#3424`, `#3425`
- Related docs and tests:
  - `docs/maintainer/runtime_compilation.md`
  - `tests/python/test_builtin_aot_no_toolchain.py`
  - `tests/python/test_extension_optimization_inheritance.py`
