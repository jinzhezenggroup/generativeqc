# Stable unrestricted electronic roots

`Calculator.stable_singlepoint` explicitly requires a qualified real internal
UHF/UKS stationary root before returning an energy or analytic force. Ordinary
`singlepoint` retains its existing convergence contract. Install
`generativeqc[stability]` for the bounded linear algebra.

```python
from generativeqc import Calculator
from generativeqc.spin_roots import SpinRootPolicy

calc = Calculator("uhf", basis="sto-3g", max_iterations=200,
                  energy_tolerance=1e-12, density_tolerance=1e-11,
                  initial_guess=None)
root = calc.stable_singlepoint(
    [("H", (0, 0, 0)), ("H", (0, 0, 4.0))],
    properties=("energy", "forces"), policy=SpinRootPolicy())
next_root = calc.stable_singlepoint(
    [("H", (0, 0, 0)), ("H", (0, 0, 4.02))],
    previous=root, properties=("energy", "forces"))
print(root.energy, root.spin_squared, next_root.root_relation)
```

The complete occupied-to-virtual real alpha/beta Hessian is twice the shared
spin response action. Every column and every eigenpair is checked with a fresh
action, including self-adjointness, residual and reference uncertainty. A stable
initial state is retained. A negative mode proposes both signs of each finite
rotation; each downhill proposal must reconverge through native SCF and pass an
independent complete stability and nonlinear Fock/energy check. An energy decrease
alone is insufficient. A near-singular or unresolved root fails qualification.
An empty rotation space still requires the nonlinear stationary-reference gates.
This is a local internal-stability certificate, without a global-minimum,
complex-orbital or spin-flip stability claim.

(spin-root-parameterization)=
## Orbital-rotation parameterization and classification

Real, `(N_alpha, N_beta)`-conserving internal rotations are packed in
alpha-then-beta, occupied-major order `x = (x_alpha, x_beta)` of dimension
`N_alpha * (N_ao - N_alpha) + N_beta * (N_ao - N_beta)`, where occupied columns
precede virtual columns in the canonical `S`-orthonormal MO frame `C_sigma`.
A finite rotation by angle `theta` (radians) along direction `x` forms
skew-symmetric generators `K_sigma` with `K_sigma[:n_occ, n_occ:] = X_sigma`
and `K_sigma[n_occ:, :n_occ] = -X_sigma.T`, updates canonical orbitals as
`C_sigma(theta) = C_sigma @ expm(-theta * K_sigma)`, and constructs idempotent
spin densities `D_sigma(theta) = C_sigma(theta)_occ @ C_sigma(theta)_occ.T`.

Around a stationary determinant, `E(theta) = E(0) + 0.5 * theta^2 * (x^T H x) + O(theta^3)`,
where the real internal orbital Hessian `H = 2 * A` is twice the coupled spin
response action `A` (`SpinCPKSOperator`):

```text
(A x)^sigma_{ia} = (eps^sigma_a - eps^sigma_i) x^sigma_{ia}
                 + (C^sigma_occ.T @ G^sigma[Delta] @ C^sigma_vir)_{ia}
```

with symmetric AO density perturbation
`Delta^sigma = C^sigma_vir X_sigma.T C^sigma_occ.T + C^sigma_occ X_sigma C^sigma_vir.T`
and linear two-electron plus XC response `G^sigma[Delta] = J[Delta^alpha + Delta^beta] - c_x K[Delta^sigma] + f_xc^sigma[Delta^alpha, Delta^beta]`.

- **Eigenvector normalization**: the symmetrized dense Hessian
  `0.5 * (H + H.T)` is diagonalized with `numpy.linalg.eigh`, yielding
  orthonormal unit-Euclidean-norm eigenvectors (`||v_k||_2 = 1`). When the
  lowest mode is unstable, its eigenvector sign is canonicalized so its
  largest-magnitude entry is positive, and both signed rotations
  (`+angle * v_0` and `-angle * v_0`) are tested for each angle in
  `SpinRootPolicy.angles`.
- **Residual and stationarity tolerances**:
  - Physical stationarity (`stationarity_tolerance`, default `1e-8`, hard cap
    `<= 1e-7`) gates the SCF residual, the max-abs Fock discrepancy against the
    rebuilt physical Fock `F`, the generalized eigen residual
    `max|F C - S C diag(eps)|`, the orthonormalized commutator Frobenius norm
    `||C.T @ (F @ D @ S - S @ D @ F) @ C||_F` (not divided by the number of
    orbitals), and the dimensionless occupied-projector drift
    `||C.T @ S @ D @ S @ C - diag(occupations)||_F`.
  - Nonlinear energy consistency (`energy_tolerance`, default `2e-7` Hartree)
    verifies the SCF energy against the rebuilt physical energy.
  - Self-adjointness (`symmetry_tolerance`, default `1e-9` Hartree) requires
    `||H - H.T||_F <= symmetry_tolerance`.
  - Fresh-action eigenpair residual (`eigen_residual_tolerance`, default `1e-9`
    Hartree) requires `sqrt(sum_k ||H(v_k) - lambda_k v_k||_2^2) <= eigen_residual_tolerance`
    using fresh operator applications on every eigenvector.
- **Near-zero curvature handling**: the total curvature uncertainty bound is
  `uncertainty = eigen_residual_bound + symmetry_defect / 2 + reference_curvature_bound`,
  where `reference_curvature_bound = max_sigma 4 * ||C_sigma.T @ F_sigma @ C_sigma - diag(eps_sigma)||_F`,
  and the classification threshold is `threshold = curvature_tolerance + uncertainty`
  (`curvature_tolerance` default `1e-6` Hartree). The spectrum is classified as:
  - `EMPTY` when `dimension == 0` (stationarity gates still apply);
  - `UNSTABLE` when `lambda_0 < -threshold`;
  - `STABLE` when `lambda_0 > threshold`;
  - `NEAR_SINGULAR` when `|lambda_0| <= threshold`.
  Any `NEAR_SINGULAR`, unconverged, or unresolved solve fails closed with
  `SpinRootUnqualified` and never publishes a partial energy or force or claims
  stability.

Recanonicalizing `F` alone does not qualify a different retained occupied
projector; binding `D` to the occupied columns catches projector drift even
when `F` is degenerate.

(spin-root-backends)=
## Spin root backends

The endpoint admits explicit native CPU (`device="cpu"`) and CUDA
(`device="cuda"`), all-electron FP64, Direct exact J/K execution. Native SCF
candidates use a screening tolerance no larger than `1e-12`; certification
rebuilds unscreened exact J/K (`FockPlan(..., screening_tolerance=0.0)` on the
configured CPU or CUDA device) and the complete nonlinear SCF-domain XC
potential over the live snapshot's quadrature grid.

Supported open-shell methods on both CPU and CUDA:
- `uhf`
- `ump2` (qualifying its UHF reference determinant only)
- polarized `LDA` (`lda-uks` / `lda_xc_pw-uks`), `PBE` (`pbe-uks`)
- global hybrids `pbe0-uks` and `b3lyp-uks`

On CUDA, `lda-uks`, `pbe-uks`, and `pbe0-uks` execute both exact J/K and the
polarized XC second-derivative response natively on the selected GPU device,
borrowing the live SCF snapshot's resident grid and density. `b3lyp-uks`
executes SCF and unscreened exact J/K on the selected GPU device and pairs them
with the exact production-domain (`b3lyp-vwn-rpa-tail-v1/density-vacuum-1e-18`)
polarized B3LYP response over the live CUDA snapshot's quadrature grid.

Unsupported execution modes and models fail closed before native SCF with
`SpinRootUnqualified`: external instabilities (complex orbitals, spin-flip/GHF),
density fitting, COSX, ECPs, mixed/lower precision, composite dispersion,
application precision budgets, user XC, double hybrids, range-separated
functionals, meta-GGAs, and nonlocal (VV10/rVV10) correlation.
SciPy supplies eigensolves and finite rotations; native SCF/J/K/XC and the
shared spin response own the scientific model. No PySCF or developer-tool oracle
runs in production.

`ump2` uses the same controller on its actual native UHF
reference. Restarts seed the existing native correlated batch, and the reference
returned by that batch is requalified before its correlated result is published.
Explicit `properties=("energy", "forces")` uses the same qualified reference for
[complete native CPU UMP2 analytic forces](methods.md#unrestricted-mp2-on-cpu).
`root.reference.energy` is the UHF reference energy; `root.energy` is the requested
method's total energy. UCCSD(T) is not admitted by this endpoint because it
does not expose the required CPU prepared-batch contract. This qualifies the electronic reference, not coupled-cluster
amplitude stability or the unrestricted reaction benchmark. Every attempted
correlated endpoint counts in the complete call's cost. Supported force properties
remain subject to the method's ordinary native capability and resource contract.

(spin-root-values)=
## Spin root values

Coordinates are Bohr, energies/curvatures Hartree, forces Hartree/Bohr, rotations
radians. The force is minus the nuclear gradient. `SpinRootPolicy` admits by
response plus nonlinear model actions (4096 by default), signed rotations (six
SCF attempts), and controller numeric memory (256 MiB by default). Callers may
also set `maximum_ao` and `maximum_dimension` to impose tighter limits. Numeric
memory covers references, response, rotation and continuation buffers; native
SCF/J-K/correlation arenas retain their existing resource contracts. These are work
and admission limits, not endpoint performance guarantees. Tolerances and policy
identity are retained with the receipt.

`SpinRootResult.reference` contains immutable two-spin AO projectors, canonical
orbitals, 1/0 occupations, physical Fock, overlap, orbital/reference energies,
residual and deterministic model/source identity. The receipt reports the initial
and final stability status, full eigenvalue spectrum, determinant `<S^2>`, alpha
and beta AO Mulliken populations, atom sums, root relation, native SCF attempts,
seed consumption, response/nonlinear work, projection receipts and synchronous
endpoint time including cleanup. Population values depend on the AO basis.

Geometry continuation projects the previous occupied spaces with native metric
projection and the cross-geometry AO overlap, then independently reconverges and
requalifies. Root identity uses the Hilbert-space occupied-projector distance,
which is invariant under occupied gauge and nonsingular AO basis changes. Global
alpha/beta inversion is equivalent only for equal spin counts. Equivalent
restart roots are collapsed only when their energies also agree. Arbitrary spatial
symmetries are not inferred: distinct projector classes remain distinct. Ordered
nuclei, basis/model, charge and multiplicity must agree across the sequence.

`tracking_tolerance` gates the maximum per-spin projector distance to the previous
root; its default is 0.25. It measures the actual geometry step as well as electronic
change, so large steps can require smaller geometry increments. A root switch
raises unless `allow_root_switch=True`, in which case the receipt says `switched`
and records the distance. This is a deterministic proximity policy, not a proof
that a distant state has the same chemical character.

(spin-root-errors)=
## Spin root errors

Bad policy/input types raise `TypeError`/`ValueError`. `SpinRootUnqualified` blocks
publication for failed admission, budgets, stationarity, instability, unresolved
curvature, model/lifetime mismatch or intended-root tracking. Existing native SCF,
capability and resource errors may propagate. Missing SciPy requests installation
of the stability extra. No failed call returns a partial energy or force result.
A finite SCF restart failure may try the next signed seed; scientific or ownership
qualification failures abort. A changed geometry/model always needs a new call.

(spin-root-ownership)=
## Spin root ownership

The synchronous call owns and closes all native batches, snapshots and Fock plans,
including failed and discarded attempts. Each restart has an independent native
owner so it cannot invalidate retained XC/state leases. Receipt numeric arrays
are backed by immutable bytes; diagnostic access returns a detached copy. The
nested ordinary `Result` retains its standard metadata ownership contract.
The retained numeric reservation includes the KS snapshot wire and its independent
grid copies, including closed models whose Python buffers remain live.
A previous receipt is detached evidence and a seed, never an executable provider
or a certificate for the next geometry. Do not mutate a Calculator concurrently
with this workflow.

## Independent qualification

`tests/python/test_spin_root_control.py` uses an analytic Hubbard dimer and failure
injection. `tests/python/test_spin_root_native.py` runs native CPU UHF/LDA-UKS/PBE-UKS
stable and broken H2, open-shell Li, geometry tracking, equivalent spin roots,
post-HF references and publication failures. `tests/python/test_spin_root_cuda.py`
verifies CUDA admission, out-of-scope rejection, fail-closed near-singular/unresolved
gates, finite-difference orbital-Hessian parity, and real-GPU RTX 5090 parity
against CPU and PySCF across `uhf`, `ump2`, `lda-uks`, `pbe-uks`, `pbe0-uks`,
and `b3lyp-uks`. PySCF 2.14.0 independently supplies
libcint/Libxc, reconverged energies, determinant spin/populations, full response
spectra, multi-step finite orbital curvature and analytic moving-grid gradients.
Reconverged geometry differences verify published forces. The oracle is forbidden
during public production calls. Acceptance gates are explicit in the tests;
small fixed-grid equality is separate from production quadrature convergence.
