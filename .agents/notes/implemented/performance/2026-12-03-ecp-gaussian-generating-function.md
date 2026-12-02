# Decision: Replace Unrolled Symbolic `ecp_gaussian` Codegen with Factorized Generating-Function Recurrence

Status: implemented
Date: 2026-12-03

## Problem

`python/generativeqc_compiler/integral/ecp_gaussian.py` symbolically differentiated the 6-variable Gaussian ECP seed $S(\mathbf{A}, \mathbf{B})$ up to 8th order through the scalar expression `Graph`, emitting 134 C++ translation units of straight-line `scratch[i] = ...` assignments (up to 312,720 lines / 16 MB in `ecp_gaussian_4_4_projector2_1.cpp`). On `origin/master` (`b2989a610`), this single subsystem cost:

- **232.12 s** of single-threaded Python codegen;
- **>1,500 CPU-seconds** of C++ compilation (forced down to `-O1` to avoid optimizer exhaustion, with individual TUs taking 92–136 s);
- **71.23 MB** of compiled x86_64 `.o` code in `libgenerativeqc.so` (larger than the entire rest of CPU `libgenerativeqc.so` combined); and
- **4 MiB** (`GAUSSIAN_MAX_SCRATCH_DOUBLES = 1 << 19`) of reserved runtime scratch per evaluation, alongside repeated `pow(r2, -0.5)` calls in the scaled branch.

## Decision

Replace the 134 straight-line unrolled `.cpp` files with a single compiler-emitted C++ translation unit (`ecp_gaussian_kernels.cpp`) that evaluates the exact same Cartesian-raised Gaussian ECP blocks via their closed exponential generating function:

$$G(\mathbf{u}, \mathbf{v}) = e^{\frac{|\mathbf{u}|^2}{4\alpha} + \frac{|\mathbf{v}|^2}{4\beta}} S\!\left(\mathbf{A} + \frac{\mathbf{u}}{2\alpha},\, \mathbf{B} + \frac{\mathbf{v}}{2\beta}\right) = \sum_{\mathbf{a}, \mathbf{b}} R(\mathbf{a}, \mathbf{b}) \frac{\mathbf{u}^{\mathbf{a}} \mathbf{v}^{\mathbf{b}}}{\mathbf{a}!\,\mathbf{b}!}.$$

Two exact algebraic reductions eliminate the symbolic explosion:

1. **Local channel (`channel == -1`)**: The 3D Gaussian factors into three independent 1D Obara–Saika recurrences along $x, y, z$.
2. **Nonlocal projectors (`channel in {0, 1, 2}`)**: The scaled branch $e^{E_{\text{scaled}}} \cdot (e^{-s|\mathbf{A}||\mathbf{B}|} F_m(y))$ is identically equal to the unscaled branch $e^{E_{\text{unscaled}}} F_m(y)$, so every $\pm \nabla(s|\mathbf{A}||\mathbf{B}|)$ derivative term cancels identically to zero. Evaluating the overflow-safe exponential once at $(\mathbf{A}, \mathbf{B})$, the combined exponent separates into 1D quadratics in $u_i$ and $v_i$, while the Bessel shift $\Delta y = s^2(B^2 p(\mathbf{u}) + A^2 q(\mathbf{v}) + p(\mathbf{u}) q(\mathbf{v}))$ couples $\mathbf{u}$ and $\mathbf{v}$ only through a small $(l_a+1)\times(l_b+1)$ scalar matrix $W(r, c)$ ($l_a, l_b \le 5$). The angular polynomial $P_l(\tilde{\mathbf{A}}, \tilde{\mathbf{B}})$ acts via 2-term / 4-term shifts directly on the 56-term canonical tetrahedral Taylor polynomials $U[r](\mathbf{u})$ and $V[c](\mathbf{v})$.

`GAUSSIAN_MAX_SCRATCH_DOUBLES` in `python/generativeqc_compiler/integral/ecp_policy.py` is reduced from `1 << 19` (524,288 doubles / 4 MiB) to `1 << 11` (2,048 doubles / 16 KiB; actual kernel scratch is 1,158 doubles / ~9.3 KiB). The public header contract (`ecp_gaussian_kernel`, `ecp_gaussian_frontier`, `ecp_gaussian_component_jet`, `ecp_gaussian_scratch_doubles`) is preserved unchanged.

## Rejected alternatives

- **Keep symbolic Graph unrolling with better CSE / `1/sqrt` rewrites**: Even with perfect CSE, symbolically differentiating an 8th-order coupled 6-variable expression still produces tens of thousands of scalar assignments per high-$l$ block and retains the 134-TU build footprint.
- **Keep `GAUSSIAN_MAX_SCRATCH_DOUBLES = 1 << 19`**: Unnecessarily inflates CPU ECP host workspace quotes by ~4 MiB per system even though all kernels now require 1,158 doubles. Both native (`c_api_resources.cpp`) and portable (`resources_hf.py`) quotes read the single policy constant.

## Invariants

- All 134 `(first, second, channel, scaled)` symbols in `gaussian_ecp_specs()` remain addressable via `ecp_gaussian_kernel(first, second, channel, scaled)` with the exact same `EcpGaussianKernel` signature.
- `ecp_gaussian_kernels.cpp` is compiled with `-ffp-contract=off` (GNU/Clang) to preserve deterministic FP64 rounding.
- Scaled (`argument > 50`) and unscaled branches remain smooth and overflow-free without differentiating $|\mathbf{A}|$ or $|\mathbf{B}|$ or dividing by radii.
- `ecp_gaussian_scratch_doubles <= GAUSSIAN_MAX_SCRATCH_DOUBLES`.

## Evidence

Measured on `origin/master` (`b2989a610` baseline vs `antigravity/3480-ecp-gaussian-recurrence` on `a3a6faf05`, Release build, GCC 11.4.0, Ninja, `sccache 0.16.0`):

- **Python codegen time**: `232.12 s` -> `0.354 s` (**656x faster**).
- **Generated C++ source**: 134 files / ~160 MB (up to 312,720 lines per file) -> 1 file / `47 KB`.
- **C++ compile time (`ecp_gaussian` kernels)**: `>1,500 CPU-s` (134 TUs, top TU `135.5 s` at `-O1`) -> `9.10 s` (1 TU at `-O3`).
- **Compiled `.o` size (`ecp_gaussian` kernels)**: `71.23 MB` -> `157 KB` (**453x smaller**; entire CPU `libgenerativeqc.so` is `52 MB`).
- **Scratch reservation**: `4 MiB` (`1 << 19` doubles) -> `16 KiB` (`1 << 11` doubles; actual `1,158` doubles).
- **Numerical & contract validation**:
  - Direct verification against the previous symbolic `Graph` oracle across local/projector channels (`-1, 0, 1, 2`) and both `scaled=False` / `scaled=True`: max relative error `<= 5e-13`, max abs error `<= 2.2e-16`.
  - `generativeqc_ecp_gaussian_tests` (primal, contracted gradient, complete contracted Hessian vs independent real-space projector quadrature & 4-point finite differences on Cartesian & spherical s/p/d/f shells): **Passed**.
  - `generativeqc_ecp_direction_tests`: **Passed**.
  - Python suites (`test_ecp_gaussian_response.py`, `test_ecp_gaussian_snapshot_inputs.py`, `test_ecp_resources.py`, `test_ecp_schedule.py`, `test_ecp.py`): **122 passed, 0 failed** (22 CUDA-only skipped on host).

## Consequences

- Clean CPU and CUDA builds are dramatically faster and smaller, and CPU ECP workspace quotes drop by ~4 MiB.
- Future extensions beyond $l_a, l_b \le 5$ (e.g., higher angular momentum or higher derivative orders) only require adjusting `kMaxDeg` / `kPolySize` / `kMaxComp` and the factorial table instead of exploding symbolic differentiation graphs.

## Revisit when

- If Gaussian ECP kernels are extended to CUDA device execution, the same factorized generating-function recurrence can be emitted with `__host__ __device__` qualifiers sharing the single mathematical owner.

## References

- Issue #3480
- `python/generativeqc_compiler/integral/ecp_gaussian.py`
- `python/generativeqc_compiler/integral/ecp_policy.py`
- `cmake/GenerativeQCGeneratedSources.cmake`
- `tests/native/test_ecp_gaussian.cpp`
