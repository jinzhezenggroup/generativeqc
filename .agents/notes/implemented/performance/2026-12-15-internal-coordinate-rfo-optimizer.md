# Decision: Delocalized Internal Coordinates + Lindh Model Hessian + Trust-Radius RFO Optimizer

Status: implemented
Date: 2026-12-15

## Problem

`include/generativeqc/geometry_optimizer.hpp` previously implemented only a pure Cartesian L-BFGS (`history = 8`, identity initial Hessian $H_0 = I$, Armijo halving line search). Because stiff covalent stretches, soft angle bends, and torsional modes are strongly coupled in Cartesian coordinates and step 0 lacked chemical curvature estimates, organic molecules routinely required 18–60+ geometry steps (with additional wasted SCF + analytic-force evaluations on Armijo backtracks) on both the native CLI and the browser WebAssembly workbench.

## Decision

Keep `include/generativeqc/geometry_optimizer.hpp` 100% header-only C++20 with zero external library dependencies (no Eigen header requirement, preserving the public installed header contract and standalone `NO_GENERATIVEQC` test target), while adding a new atomic-number-aware overload:

```cpp
Result minimize(std::span<const int> atomic_numbers, std::span<const double> initial,
                const Options& options, const Evaluator& evaluate);
```

and wiring it into `src/cli/geometry_command.cpp` and `examples/web/bridge.cpp` (`gqc_web_optimize`).

Key design choices:

1. **Redundant -> Delocalized Internal Coordinates via sparse $B^T B$ eigendecomposition**:
   - Bonds are detected via Pyykkö (2009) covalent radii (`1.30 * (R_i + R_j)`), with Kruskal MST bridge edges connecting disconnected fragments so non-covalent dimers/complexes form a single connected graph.
   - Regular bends ($\theta \in (5^\circ, 175^\circ)$), orthogonal nonsingular linear-bend pairs ($q = \mathbf{p} \cdot (\mathbf{u} \times \mathbf{v})$ for $\theta \ge 175^\circ$), Blondel-Karplus singularity-free proper torsions (with `std::remainder(..., 2*pi)` wrapping), and improper out-of-plane torsions on degree-3 centers (ensuring full rank on planar $sp^2$ / tricoordinate centers such as $\text{H}_2\text{CO}$, $\text{BF}_3$, and carbonyls) form the redundant primitive set.
   - Rather than forming and diagonalizing the larger $N_{\text{prim}} \times N_{\text{prim}}$ matrix $G = B B^T$, we assemble the smaller $3N \times 3N$ matrix $C = B^T B$ in $O(N_{\text{prim}})$ time using sparse primitive rows ($\le 4$ atoms per row), diagonalize $C$ via self-contained Householder + implicit QL (`tred2` + `tql2`), and recover the orthonormal delocalized basis $u_k = \sigma_k^{-1} B v_k$ ($m \le 3N - 5$ active vibrational modes).
   - Rank completeness against the physical vibrational dimension ($3N - 5$ collinear, $3N - 6$ non-collinear) is verified before optimization; rank-deficient topologies augment with shortest non-bonded pairs/improper torsions or fall back cleanly to Cartesian L-BFGS.
2. **Lindh (1995) Model Initial Hessian + Trust-Radius RFO + Guarded BFGS/PSB**:
   - Primitive diagonal force constants ($k_r = 0.45\rho_{ij}$, $k_\theta = 0.15\rho_{ij}\rho_{jk}$, $k_\phi = 0.005\rho_{ij}\rho_{jk}\rho_{kl}$, $k_{\text{oop}} = 0.045\rho_{ja}\rho_{jb}\rho_{jc}$ in atomic units) are projected into the delocalized subspace $H_s^{(0)} = U^T H_q^{(0)} U$.
   - Each step solves the shifted trust-region RFO subproblem $(H_s - \mu I)\Delta s = -g_s$ ($\|\Delta s\|_2 \le \tau$) via exact Moré-Sorensen safeguarded Newton iterations on $\phi(\mu) = \|\Delta s(\mu)\|^{-1} - \tau^{-1}$, eliminating Armijo backtracking overhead on downhill moves.
   - Accepted moves update $H_s$ with BFGS (positive curvature), Powell-damped BFGS (small/noisy curvature), or PSB (clearly negative curvature), resetting to Lindh if ill-conditioned.
   - Iterative back-transformation solves $U^T \text{wrap}(q(x) - q_0) = \Delta s$ using frozen-$B_s$ updates switching to exact $B_s(x)$ Newton updates when nonlinear curvature slows convergence, strictly enforcing `options.max_atom_step`.
   - Proactive linearity refresh (`needs_coordinate_refresh` with $1^\circ$ hysteresis at $176^\circ / 4^\circ$) rebuilds delocalized coordinates cleanly when a bending angle linearizes during optimization (e.g., $\text{O}-\text{H}\cdots\text{O}$ hydrogen bonds or bent $\text{CO}_2$).
3. **Explicit Bounded Fallbacks**:
   - Systems with $N \le 1$ or $N > 120$ atoms (where dense $3N \times 3N$ eigendecomposition and $m \times m$ Hessian storage would exceed lightweight overhead bounds), or topologies failing rank verification / repeated refresh limits, fall back transparently to Cartesian L-BFGS (also upgraded with quadratic-interpolated Armijo backtracking).
   - The legacy `minimize(initial, options, evaluate)` overload remains 100% source- and behavior-compatible.

## Rejected alternatives

- **Pulling Eigen into `include/generativeqc/geometry_optimizer.hpp`**: Rejected because `geometry_optimizer.hpp` is a public installed header tested with `NO_GENERATIVEQC NO_SRC_INCLUDE` and consumed by downstream C++ users without an Eigen include dependency.
- **Diagonalizing $G = B B^T \in \mathbb{R}^{N_{\text{prim}} \times N_{\text{prim}}}$ directly**: Rejected because $N_{\text{prim}}$ is typically $2\text{--}4\times$ larger than $3N$, making $G$ $8\text{--}64\times$ more expensive to diagonalize than $B^T B$ for the exact same active singular subspace.
- **Re-projecting $U$ every step**: Rejected because keeping $U$ fixed across well-conditioned steps preserves accumulated BFGS curvature in a consistent $m$-dimensional basis without basis-drift projection loss; $U$ is only rebuilt when $G_s = B_s B_s^T$ loses conditioning or an active angle approaches collinearity.

## Invariants

- **Last-evaluation ownership**: On normal convergence, the final evaluator invocation always corresponds to the returned `Result::coordinates` and `Result::energy` (required by `examples/web/bridge.cpp` orbital/force snapshot caching and `wasm-smoke.mjs`).
- **Convergence & error contract**: Convergence strictly requires `maximum_atomic_norm(forces) <= options.force_tolerance`; step-budget exhaustion, nonfinite outputs, and electronic solver exceptions are never masked.
- **Atom-wise displacement bound**: Every evaluated trial geometry honors `options.max_atom_step`.
- **Analytic derivative parity**: Wilson B-matrix rows match central finite differences to $< 10^{-8}$ across bonds, bends, linear bends, proper torsions (including the $\pm\pi$ branch cut), and improper torsions.

## Evidence

### Algorithmic & Contract Tests
- `ctest --test-dir build --output-on-failure -R "geometry"`: `generativeqc_geometry_optimizer_tests` (eigensolver orthogonality/reconstruction, B-matrix FD `< 1e-8`, back-transformation `< 1e-9`, diatomic, bent/linear CO2, planar H2CO, coupled chain, 6-ring, water dimer with linearizing H-bond, 1-atom & 121-atom bounded fallback, last-eval invariant) and `generativeqc_cli_geometry` both pass.
- `node examples/web/wasm-smoke.mjs build-web-mt/examples/web/site` and `node examples/web/vibration-smoke.mjs build-web-mt/examples/web/site`: pass (6T WASM MT).
- WASM MT binary size: `19,871,449` bytes -> `19,939,163` bytes (+67.7 KB / +0.34%).

### Real Quantum-Chemistry Before vs After (`fmax <= 3e-4` Ha/Bohr)

| Molecule | Method / Basis | Before (steps / evals) | After (steps / evals) | Eval Reduction | WASM 6T Wall Time (Before -> After) | Native CLI Wall Time (Before -> After) |
|---|---|---:|---:|---:|---:|---:|
| Distorted H2O (3 atoms) | GFN2-xTB | 7 / 9 | **5 / 6** | 1.50x | 66.3 ms -> **45.6 ms** (1.45x) | 24.9 ms -> **22.8 ms** (1.09x) |
| Distorted Formic Acid (5 atoms) | GFN2-xTB | 12 / 13 | **6 / 7** | 1.86x | 78.4 ms -> **41.5 ms** (1.89x) | 55.9 ms -> **39.5 ms** (1.42x) |
| Distorted Ethanol (9 atoms) | GFN2-xTB | 24 / 26 | **7 / 8** | **3.25x** | 167.4 ms -> **67.2 ms** (2.49x) | 98.9 ms -> **53.0 ms** (1.87x) |
| Distorted Glycine (10 atoms) | GFN2-xTB | 59 / 62 | **10 / 11** | **5.64x** | 786.9 ms -> **146.0 ms** (5.39x) | 332.1 ms -> **120.1 ms** (2.77x) |
| Distorted Benzene (12 atoms) | GFN2-xTB | 18 / 19 | **7 / 8** | **2.38x** | 262.2 ms -> **116.6 ms** (2.25x) | 205.7 ms -> **92.3 ms** (2.23x) |
| Distorted H2O (3 atoms) | PBE / def2-SVP | 7 / 10 | **5 / 6** | 1.67x | 4,151 ms -> **2,092 ms** (1.98x) | 14,926 ms -> **9,173 ms** (1.63x) |
| Distorted Formic Acid (5 atoms) | PBE / STO-3G | 12 / 14 | **5 / 6** | **2.33x** | 10,347 ms -> **3,712 ms** (2.79x) | 44,568 ms -> **21,359 ms** (2.09x) |
| Distorted Ethanol (9 atoms) | PBE / STO-3G | 28 / 32 | **7 / 8** | **4.00x** | 30,366 ms -> **8,066 ms** (3.76x) | — -> **67,872 ms** |

All 8 real QC benchmarks converged with zero rejected steps (`evaluations == steps + 1`) and matched or improved equilibrium energies within convergence tolerance.

## Consequences

- `include/generativeqc/geometry_optimizer.hpp` grows from 174 lines to ~1,600 lines of self-contained header-only C++20, adding ~67 KB to the Release WASM binary.
- Maintenance stays localized to one header and its unit test file, with thin 1–3 line call-site updates in the CLI and Web bridge.

## Revisit when

- Constrained geometry optimizations (frozen bonds/angles/dihedrals, relaxed PES scans) or transition-state RFO (saddle-point mode following in internal coordinates) are requested in the public `geometry_optimizer.hpp` API.
- Multi-fragment non-covalent complexes with many floppy degrees of freedom need explicit TRIC translation-rotation internal coordinates (Wang & Song 2016) instead of MST inter-fragment bridges.

## References

- `include/generativeqc/geometry_optimizer.hpp`
- `src/cli/geometry_command.cpp`
- `examples/web/bridge.cpp`
- `tests/native/test_geometry_optimizer.cpp`
- Lindh, Bernhardsson, Karlström & Malmqvist, *Chem. Phys. Lett.* 241 (1995), 423–428
- Baker, Kessi & Delley, *J. Chem. Phys.* 105 (1996), 192–212
- Blondel & Karplus, *J. Comput. Chem.* 17 (1996), 1132–1141
- Bakken & Helgaker, *J. Chem. Phys.* 117 (2002), 9160–9174
