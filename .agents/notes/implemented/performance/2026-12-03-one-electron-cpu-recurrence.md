# Decision: Replace 291k-Line Unrolled `one_electron_cpu.hpp` with Compact Obara–Saika / McMurchie–Davidson Recurrence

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

Keep `one_electron_cpu_inventory()` backed by the shared symbolic IR, and replace the unrolled 291k-line host C++ body in `emit_one_electron_cpu()` with exact, compact, L1i-cache-resident recurrences for all `s/p/d/f` Cartesian component pairs (`0..19` × `0..19`):

- **Overlap & kinetic (`overlap_kinetic`, `overlap_kinetic_gradient`)**: 1D Obara–Saika overlap tables (`5 × 6`) with exact Gaussian kinetic and center-A raising/lowering differentiation identities.
- **Nuclear attraction (`attraction`, `attraction_gradient`)**: 1D McMurchie–Davidson Hermite coefficients `E[a][b][t]` with an in-place descending-index Hermite Coulomb recurrence `R[0][t][u][v]` (no second 4 KiB plane buffer), dynamic-order Boys evaluation (`boys_values_order`), and shared `z`-contraction across the `x`/`y` gradient pairs (computing `R` once for all 6 nuclear gradient components instead of 3 separate coordinate-permuted passes).

The entire `namespace generativeqc::integrals::generated_one_electron_cpu` API (`PairGeometry`, `make_pair`, `component_index`, `boys_values<Order>`, `overlap_kinetic`, `overlap_kinetic_gradient`, `attraction`, `attraction_gradient`) is preserved identically.

## Rejected alternatives

- **Split the 291k-line header across multiple `.cpp` files**: Reduces peak single-TU time only modestly while keeping ~340 CPU-s total compile work, ~7 MB of code bloat, and L1i cache pressure.
- **Modify CUDA `one_electron_cuda.py` simultaneously**: CUDA kernels have separate register/shared-memory/occupancy characteristics requiring dedicated RTX 5090 qualification; keeping host and device changes decoupled avoids conflating CPU build hygiene with GPU kernel scheduling.

## Invariants

- Exact `namespace generativeqc::integrals::generated_one_electron_cpu` public types and signatures.
- Zero CUDA qualifiers (`__device__`, `__forceinline__`, `__noinline__`) in emitted host code.
- Machine-precision parity (`<= 1e-12` relative / `<= 1e-14` absolute) against both the incumbent unrolled header and the independent dynamic-Jet oracle across all 400 `s/p/d/f` Cartesian pairs.
- Clean compilation under `-Wall -Wextra -Werror`.

## Evidence

Measured against the incumbent 291,187-line header (`origin/master` `bb066dfaf`, GCC 11.4.0, `-O3`):

- **Header size**: `291,187 lines (10,491 KB)` -> `460 lines (17 KB)` (**~630x smaller**).
- **Production TU compile time & object size (`Release`, GCC 11.4.0, Ninja)**:
  - `s_integrals.cpp.o`: `202.34 s` -> `27.71 s` (**7.3x faster**); `6.29 MB` -> `2.6 MB` (**-3.7 MB**).
  - `host_nuclear_integrals.cpp.o`: `140.68 s` -> `75.94 s` (**1.85x faster**); `7.62 MB` -> `5.1 MB` (**-2.5 MB**).
- **Isolated compile time (`-O3`)**: `169.56 s` -> `1.54 s` (**110x faster**); `.o` size `3,582.6 KB` -> `42.6 KB` (**84x smaller**).
- **Differential accuracy across all 400 `(s,p,d,f) × (s,p,d,f)` pairs × 4 geometries (including coincident centers)**:
  - `S`: `max_abs = 8.88e-16`, `max_rel = 4.29e-15`
  - `T`: `max_abs = 6.11e-15`, `max_rel = 8.92e-14`
  - `dS`: `max_abs = 1.69e-15`, `max_rel = 1.17e-13`
  - `dT`: `max_abs = 5.27e-15`, `max_rel = 3.26e-13`
  - `V`: `max_abs = 1.78e-15`, `max_rel = 7.28e-14`
  - `dVa`: `max_abs = 2.00e-15`, `max_rel = 1.64e-13`
  - `dVb`: `max_abs = 1.67e-15`, `max_rel = 2.38e-13`
- **Microbenchmark (`200 × 400` all `s/p/d/f` pairs, all 4 operators)**: `95.47 ms` vs `81.65 ms` (1.19 us per 4-operator evaluation; negligible fraction of CPU SCF wall time).

## Consequences

- Clean CPU and CUDA builds save >300 CPU-seconds of compilation and ~7 MB of `.text` across `s_integrals.cpp` and `host_nuclear_integrals.cpp`, and `test_host_nuclear_integrals.py` compiles in seconds instead of minutes.
- Zero `-Wunused-parameter` warning spam from `generated_one_electron_st_cpu.hpp`.

## Revisit when

- If CPU one-electron integral evaluation ever becomes a measurable endpoint bottleneck (e.g., giant all-electron s/p/d/f screening), shell-pair block evaluation (`fill_coulomb_r0` shared across all Cartesian components of a shell pair) would yield a further ~10x runtime speedup without reintroducing unrolled header bloat.

## References

- Issue #3489
- `python/generativeqc_compiler/integral/one_electron_cpu.py`
- `tests/python/test_one_electron_cpu_codegen.py`
- `tests/python/test_host_nuclear_integrals.py`
