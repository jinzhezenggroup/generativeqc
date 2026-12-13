# Production GFN1-xTB via Compiler-Generated Science and Shared SCC Runtime

- **Date**: 2026-12-13
- **Issue**: #837
- **Scope**: Public CPU energy, analytic forces, and prepared batch execution for `gfn1-xtb` (alias `gfn1`, ABI ID `23`)

## Decision and Architecture

GFN1-xTB is integrated as a first-class public semiempirical method (`manifests/public_methods.json`, `PublicProvider::Xtb`) without duplicating handwritten scientific formulas or forking a second xTB runtime stack:

1. **Compiler-owned GFN1 scalar/triplet science (`python/generativeqc_compiler/geometry/gfn1_runtime.py`, `tools/generate_gfn1_native.py` -> `generated_gfn1_native.hpp`)**:
   - Exponential coordination numbers (`k = 16`, inclusive 25-bohr cutoff) and screened nuclear repulsion (`Z_i Z_j exp(-sqrt(a_i a_j) r^(3/2)) / r`) with compiler-generated forward-AD `d/dr` derivatives.
   - Halogen-bond correction `(nearest-neighbor, donor in {Cl, Br, I, At}, acceptor in {N, O, P, S})` with inclusive 20-bohr cutoff and exact 9-component Cartesian reverse-mode VJP generated via `transpose_program` from the pinned TensorIR graph.
   - Atom-resolved third-order electrostatics (`potential = gam3 * q_A^2`, `energy = gam3 * q_A^3 / 3`) lowered directly from `generativeqc_compiler.method.gfn1_es3`.
2. **Model-neutral native runtime reuse (`src/xtb/native/src/model/gfn1/gfn1_cpu_execution.{hpp,cpp}`)**:
   - **Basis & integrals**: Reuses `common::BasisPlan` (`shell_is_valence` preserves hydrogen's non-valence `2s` polarization shell), `common::expand_sto_shell`, `common::orthogonalize_to_first`, `common::evaluate_overlap_cpu`, and `common::add_overlap_gradient_cpu`.
   - **Core Hamiltonian (`H0`)**: Populates shared `gfn2::H0Plan` from pinned `parameters::gfn1` (exact `tblite` `get_hscale` with `kpol = 2.85`, `enscale = -0.007`, `wexp = 0.0`, and `pair_scale` overrides) and invokes shared `gfn2::evaluate_h0_cpu` and `gfn2::add_h0_vjp_cpu`.
   - **Second-order electrostatics (`ES2`)**: Calls existing `gfn2::make_es2_plan_from_shell_hardness(..., ES2HardnessAverage::kHarmonic, ...)` and shared `update_es2_geometry_cache_cpu`, `evaluate_es2_potential_system_cpu`, `add_es2_energy_system_cpu`, and `add_es2_gradient_cpu`.
   - **Dispersion (`D3(BJ)`)**: Calls existing compiler-owned `dft::dispersion::evaluate_d3_bj` with GFN1 parameters (`s6 = 1.0`, `s8 = 2.4`, `a1 = 0.63`, `a2 = 5.0`, `s9 = 0.0`, `cn_cutoff = 25.0`, `pair_cutoff = 50.0`).
   - **SCC & eigensolution**: Reuses `gfn2::WavefunctionLayout` (generalized with explicit `model` metadata via `make_wavefunction_layout_from_reference_occupations`), `gfn2::EigensolverPlan` (LAPACK/OpenBLAS/MKL generalized eigensolver + 300 K Fermi occupations), `gfn2::SpinPolarizationPlan` (for explicit two-channel spin polarization), and `solver::cpu::BroydenPlan` (single-field `qsh`-only Johnson modified-Broyden mixing).
3. **Explicit capability and fail-closed boundaries**:
   - Standard public `gfn1-xtb` preserves the `tblite`/`xtb` and public `gfn2-xtb` shared-orbital open-shell contract (`spin_channels = 1` with `unpaired = multiplicity - 1`).
   - Native CUDA execution fails closed with `GENERATIVEQC_STATUS_NOT_IMPLEMENTED` until independently qualified generated CUDA kernels are added.
   - Unsupported elements (`Z > 86`), Gaussian basis/ECP descriptors, density fitting, non-FP64 precision, coincident atoms, invalid charge/multiplicity parity, and SCC non-convergence fail closed with explicit native statuses.

## Independent Qualification Evidence

Built with `sccache 0.16.0` (`RelWithDebInfo`, CPU) and verified against pinned independent `tblite` (`fa8a4416e8fe093d0075bc10ac875494c2a449a9`) / `xtb` goldens and reconverged central finite differences (`h = 1e-5 bohr`):

- **MB16-43/01 (16 atoms, Na/B/N/O/F/Al/Cl/H)**: `E = -33.0403451158 Eh` vs pinned `tblite`/`xtb` golden `-33.0403451036 Eh` (`|dE| = 1.22e-8 Eh`), net force `< 1e-10 Eh/bohr`, analytic vs central-FD force max error `1.48e-8 Eh/bohr`.
- **Analytic vs central-FD forces**:
  - `H2O`: `max_err = 3.07e-10 Eh/bohr`
  - `Br2-OCH2` (halogen TripletIR VJP): `max_err = 2.08e-9 Eh/bohr`
  - `H3O+` (charged cation): `max_err = 4.50e-10 Eh/bohr`
  - `OH` (doublet): `max_err = 6.61e-10 Eh/bohr`
  - `O2` (triplet): `max_err = 1.01e-10 Eh/bohr`
- **Symmetry and regression**: Rigid translation, 3D rotation, and atom permutation invariance verified to `< 1e-11`; GFN2 native (`generativeqc_gfn2_batch_warm_tests`) and Python (`tests/python/test_gfn2_xtb.py`) suites pass without regression.
