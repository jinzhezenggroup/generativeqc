# Decision: Generate Compact Host One-Electron Recurrences from a Typed Recurrence IR

Status: implemented
Date: 2026-12-03

## Problem

`python/generativeqc_compiler/integral/one_electron_cpu.py` (`emit_one_electron_cpu()`) emitted a **291,187-line (10.5 MB)** C++ header containing 64 symbolically unrolled `s/p/d/f` overlap, kinetic, and nuclear-attraction functions (`attraction_gradient_x_33` alone was 69,697 lines).

This identical 10.5 MB header was generated twice (`generated/generated_one_electron_st_cpu.hpp` and `generated/host_ks_response/generated_one_electron_cpu.hpp`) and compiled twice in every build:

- `src/integrals/s_integrals.cpp.o`: **202.34 s** compile time, **6.29 MB** `.o`
- `src/dft/host_nuclear_integrals.cpp.o`: **140.68 s** compile time, **7.62 MB** `.o`
- Isolated compile benchmark (`g++ -O3`): **169.56 s**, **3.58 MB** `.o` (plus thousands of `-Wunused-parameter` warnings).
- Additionally, `tests/python/test_host_nuclear_integrals.py` recompiled the 291k-line header on the fly in CI.

## Decision

Introduce a backend-neutral **Recurrence & Structured Loop IR**, compiler scheduling passes, and generic C++ emitter under `python/generativeqc_compiler/integral/` so `emit_one_electron_cpu(*, max_angular=3)` generates the entire host one-electron recurrence header automatically from IR (zero handwritten C++ math template strings):

- **`recurrence_ir.py`**: Typed structured loop/recurrence IR (`IdxExpr`, `CondExpr`, `ValExpr`, `RecurrenceStmt`, `RecurrenceFunc`, `RecurrenceModule` with deterministic `.identity` via `canonical_hash`) and two compiler transformation passes:
  1. `prove_inplace_reverse_schedule(CoulombRecurrence3D)`: verifies strictly negative dependency offsets `(dt, du, dv)` (rejecting non-negative offsets with `ValueError`) and lowers `R[0][t][u][v]` into branch-split, WAR-free descending-index in-place updates (1 buffer instead of 2).
  2. `factor_shared_axis_contractions(...)`: analyzes declarative 3D separable contractions `sum_{t,u,v} X[t]*Y[u]*Z[v]*R[t][u][v]`, factors shared inner-axis `z` partial contractions (`gz[t][u]`) across `x`/`y` gradient pairs, fuses outer pairs sharing `y`/`x`, and fuses remaining 3D contractions sharing `(x, y)` into dual-accumulator loops reading `R` once.
- **`recurrence_cpp.py`**: Generic C++/CUDA backend (`emit_recurrence_module_cpp`) containing zero integral mathematics; emits clean `-Wall -Wextra -Werror` C++20/CUDA code from any `RecurrenceModule`.
- **`one_electron_recurrence.py`**: Declarative builder (`build_one_electron_recurrence_module(*, max_angular=3)`) deriving `kComponentPowers` from `shell_spec.cartesian_components`, `boys_values_order` from `2 * max_angular + 1`, and exact stack table shapes symbolically from `max_angular`:
  - `s_table_shape = [max_angular + 2, max_angular + 3]`
  - `e_table_shape = [max_angular + 2, max_angular + 2, 2 * max_angular + 3]` (`[5, 5, 9]` for `max_angular=3`, `[6, 6, 11]` for `max_angular=4` — eliminating a 1-element stack OOB at `(a_i, b_i) = (L, L)` when `fill_hermite_1d` is called with `(a_i + 1, b_i + 1)`)
  - `r_table_shape = [2 * max_angular + 2] * 3` (`[8, 8, 8]` for `max_angular=3`, `[10, 10, 10]` for `max_angular=4`)
- **`one_electron_cpu.py`**: Composes `_emit_boys_support(2 * max_angular + 1)`, `_emit_pair_geometry()` (reused from `expr.py` via `one_electron_cuda`), `_emit_component_index(max_angular)`, and `emit_recurrence_module_cpp(build_one_electron_recurrence_module(max_angular=max_angular))`.

The entire `namespace generativeqc::integrals::generated_one_electron_cpu` API (`PairGeometry`, `make_pair`, `component_index`, `boys_values<Order>`, `overlap_kinetic`, `overlap_kinetic_gradient`, `attraction`, `attraction_gradient`) is preserved identically, while generalizing naturally to higher angular momentum (verified through `max_angular=4` / `g`-shells).

## Rejected alternatives

- **Handwritten C++ string template inside `one_electron_cpu.py`**: Solves header size for `max_angular=3` only, but bypasses compiler ownership, hardcodes table shapes (`[5][5][8]`, which hid a 1-element stack OOB at `(3,3)`), and cannot generalize to `g`-shells or CUDA backends.
- **Split the 291k-line header across multiple `.cpp` files**: Reduces peak single-TU time only modestly while keeping ~340 CPU-s total compile work, ~7 MB of code bloat, and L1i cache pressure.
- **Modify CUDA `one_electron_cuda.py` simultaneously**: CUDA kernels have separate register/shared-memory/occupancy characteristics requiring dedicated RTX 5090 qualification; keeping host and device changes decoupled avoids conflating CPU build hygiene with GPU kernel scheduling.

## Invariants

- Exact `namespace generativeqc::integrals::generated_one_electron_cpu` public types and signatures.
- Zero handwritten C++ math template strings in `one_electron_cpu.py`; all recurrence loops and contractions are lowered from `RecurrenceModule`.
- Zero CUDA qualifiers (`__device__`, `__forceinline__`, `__noinline__`) in emitted host code.
- Machine-precision parity (`<= 1e-12` relative / `<= 1e-14` absolute) against the independent symbolic DAG oracle across all 400 `s/p/d/f` Cartesian pairs (`max_angular=3`) and all 1,225 `s/p/d/f/g` pairs (`max_angular=4`), plus central finite-difference gradient verification.
- Clean compilation under `-Wall -Wextra -Werror` and zero errors under `-fsanitize=address,undefined` across all 400 (`max_angular=3`) and 1,225 (`max_angular=4`) component pairs.

## Evidence

Measured against the incumbent 291,187-line header (`origin/master`, GCC 11.4.0, `-O3`):

- **Header size**: `291,187 lines (10,491 KB)` -> `484 lines (19.8 KB)` for `max_angular=3` (**~600x smaller**), and `516 lines (20.6 KB)` for `max_angular=4` (`g`-shells).
- **Production TU compile time & object size (`Release`, GCC 11.4.0, Ninja + `sccache`)**:
  - `s_integrals.cpp.o`: `202.34 s` -> `27.75 s` (**7.3x faster**); `6.29 MB` -> `2.68 MB` (**-3.6 MB**), zero warnings from `generated_one_electron_st_cpu.hpp`.
  - `host_nuclear_integrals.cpp.o`: `140.68 s` -> `5.27 MB` (down from `7.62 MB`, **-2.35 MB**).
- **Isolated compile time (`g++ -std=c++20 -O3 -Wall -Wextra -Werror`)**: `169.56 s` -> `0.99 s` (`max_angular=3`, **~170x faster**) and `1.18 s` (`max_angular=4`).
- **Sanitizer verification (`-fsanitize=address,undefined -Wall -Wextra -Werror`)**: 0 errors across all 400 `s/p/d/f` pairs (`max_angular=3`) and all 1,225 `s/p/d/f/g` pairs (`max_angular=4`) for all 4 operators (`overlap_kinetic`, `overlap_kinetic_gradient`, `attraction`, `attraction_gradient`).
- **Native CTests & Python tests**: `generativeqc_cartesian_integral_tests`, `generativeqc_spherical_tests`, `generativeqc_stationary_integral_gradient_tests`, `test_one_electron_cpu_codegen.py` (`s/p/d/f` + `g` oracle & finite-difference parity), `test_compiler_structure.py`, `test_source_identity_manifest.py` all passed.

## Consequences

- Clean CPU and CUDA builds save >300 CPU-seconds of compilation and ~6 MB of `.text` across `s_integrals.cpp` and `host_nuclear_integrals.cpp`, and `test_host_nuclear_integrals.py` compiles in seconds instead of minutes.
- Zero `-Wunused-parameter` warning spam from `generated_one_electron_st_cpu.hpp`.
- `recurrence_ir.py` + `recurrence_cpp.py` establish a reusable structured recurrence IR and emitter already shared across both host one-electron S/T/V (`one_electron_recurrence.py` -> `one_electron_cpu.py`) and Gaussian ECP generating-function projectors (`ecp_gaussian_recurrence.py` -> `ecp_gaussian.py`), replacing ~800 lines of handwritten C++ math template strings with genuine compiler IR.

## Revisit when

- When migrating CUDA one-electron kernels (`one_electron_cuda.py`, `one_electron_derivatives_cuda.py`, `one_electron_families_cuda.py`) or `ecp_gaussian.py` onto `recurrence_ir.py`, extend `recurrence_cpp.py` with `__device__` / warp-cooperative qualifiers while keeping the IR backend-neutral.
- If CPU one-electron integral evaluation ever becomes a measurable endpoint bottleneck (e.g., giant all-electron s/p/d/f screening), shell-pair block evaluation (`fill_coulomb_r0` shared across all Cartesian components of a shell pair) can be expressed directly as an outer loop in `one_electron_recurrence.py` without reintroducing unrolled header bloat.

## References

- Issue #3489
- `python/generativeqc_compiler/integral/recurrence_ir.py`
- `python/generativeqc_compiler/integral/recurrence_cpp.py`
- `python/generativeqc_compiler/integral/one_electron_recurrence.py`
- `python/generativeqc_compiler/integral/one_electron_cpu.py`
- `python/generativeqc_compiler/integral/ecp_gaussian_recurrence.py`
- `python/generativeqc_compiler/integral/ecp_gaussian.py`
- `tests/python/test_one_electron_cpu_codegen.py`
- `tests/python/test_ecp_gaussian_recurrence_codegen.py`
- `tests/python/test_host_nuclear_integrals.py`
