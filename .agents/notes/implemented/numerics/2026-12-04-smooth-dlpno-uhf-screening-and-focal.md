# Decision: Smooth DLPNO-UHF SO(3)-Invariant Screening, PCG CPHF, and Multi-Cardinal Focal Driver

Status: implemented
Date: 2026-12-04

## Problem

Extending smooth analytic nuclear gradients from closed-shell Smooth DLPNO-CCSD(T) to open-shell
DF-UHF radicals, Br/I small-core scalar MDF ECPs (`ECP10MDF`/`ECP28MDF`), and unified multi-cardinal
Smooth DLPNO-F12 / UHF-ECP focal-point endpoints exposed two critical numerical failure modes:

1. **Axial $SO(2)$ Goldstone mode breaking on linear $^2\Pi$ radicals (e.g., `OH` doublet)**:
   The UHF reference of a linear $^2\Pi$ radical has an exact zero-eigenvalue orbital-rotation
   Goldstone mode rotating the singly occupied $\pi$ hole around the molecular axis. Any local
   screening proxy that breaks $SO(3)$ / $SO(2)$ rotational invariance (such as AO-resolved
   $d_{\text{AO}}[i,\mu] = ((SL)_{\mu i})^2$, which produces $\cos^4\theta + \sin^4\theta$
   anisotropy across $p_x/p_y$ orbitals) creates a nonzero gradient along the exact UHF zero mode,
   making the coupled UHF CPHF RHS inconsistent and corrupting analytic forces by $O(1\text{ }E_h/\text{bohr})$.
2. **Coupled UHF CPHF convergence on small-gap radicals and heavy-halogen ECPs**:
   Simple Jacobi+DIIS iteration can oscillate or stall when spin-unrestricted HOMO–LUMO gaps are
   small or near-degenerate $\pi$ orbitals are present.

## Decision

1. **Strictly $SO(3)$-invariant atom-summed screening proxies**:
   Define occupied-orbital atomic Mulliken-like support
   $d_{\text{atom}}[i, A] = \sum_{\mu \in A} ((S L)_{\mu i})^2$ (which is strictly invariant under
   orthogonal rotations of spherical-harmonic shells on atom $A$), and form smooth pair screening
   scores $s_{ij} = \sum_A d_{\text{atom}}[i, A]\,d_{\text{atom}}[j, A]$ and smooth triple screening
   scores from $s_{ij} s_{jk} s_{ik}$, with exact Fréchet pullbacks through $S$ and $L$.
2. **Preconditioned Conjugate Gradient (PCG) for symmetric coupled UHF CPHF**:
   Solve the symmetric coupled UHF orbital-response system $A Z = -g$ with diagonal-Hessian
   preconditioned CG (tolerating exact Goldstone null directions cleanly whenever the RHS is
   orthogonal to the zero mode by $SO(3)$ invariance).
3. **Unified Multi-Cardinal Smooth DLPNO-F12 / UHF-ECP Focal-Point Driver**:
   Provide matching public E+F (`execute_smooth_dlpno_focal_cpu`) and strict energy-only
   (`execute_smooth_dlpno_focal_energy_cpu`) endpoints in `src/posthf/smooth_dlpno_focal.{hpp,cpp}`
   combining multi-cardinal CBS HF(+CABS) and local MP2(-F12/3C(FIX)), matched local CCSD(-F12b)
   increments, Kállay local `(T0+)`/`(T1+)` via build-time AOT `f12::evaluate_tplus_cpu` with exact
   chain-rule cotangents, additive $\Delta\text{CV}$ (closed-shell and same-determinant UHF),
   additive spin-free X2C-1e $\Delta\text{SR}$, and build-time AOT `f12::combine_focal_components_cpu`.
   All hot open-shell PNO filter, weighted-residual, and pair-density kernels and their VJPs are
   compiler-owned in `python/generativeqc_compiler/cc/smooth_uhf_pno.py` and emitted to CPU+CUDA AOT
   headers by `tools/generate_f12_aot.py`.

## Rejected alternatives

- **AO-resolved screening proxy $d_{\text{AO}}[i,\mu] = ((S L)_{\mu i})^2$**: Rejected because it is
  not invariant under rotations within $p/d/f$ shells, injecting `3.62 Eh/bohr` error on linear `OH`
  doublet along the exact $^2\Pi$ Goldstone mode.
- **Jacobi+DIIS coupled UHF CPHF**: Rejected because it stalled on open-shell doublet radicals; PCG
  converges monotonically on SPD UHF orbital Hessians.
- **Hard step-function PNO/TNO truncation or omitting Fréchet filter derivatives**: Rejected because
  omitting filter pullbacks produces `1.04e-3 Eh/bohr` force errors on `OH` doublet (ablation-verified).

## Invariants

- Every smooth screening weight and domain filter in UHF/RHF must preserve exact $SO(3)$ invariance
  so linear degenerate radicals never acquire spurious forces along exact UHF Goldstone modes.
- Empty minority-spin channels ($n_{\text{occ},\beta} = 0$, e.g., `H2` triplet) must execute cleanly
  with zero triples contribution and exact forces.
- Public E+F and strict energy-only focal endpoints must return identical energies within machine
  integral rounding (`< 1e-11 Eh` even on `-416 Eh` heavy-halogen ECP totals) and match 4-point
  Richardson finite differences of the energy-only endpoint to `< 1e-6 Eh/bohr`.
- Small-core MDF ECP nuclear derivatives on Br (`ECP10MDF`) and I (`ECP28MDF`) must contribute
  analytically across all HF, MP2, CCSD, `(T0)`/`(T1)`, and $\Delta\text{CV}$ terms.

## Evidence

- `tests/python/test_smooth_uhf_pno_compiler.py`: 3/3 TensorIR VJP and AOT CPU+CUDA codegen tests.
- `tests/native/test_smooth_dlpno_phase4_uhf.cpp`:
  - `H2` triplet (`n_occ=(2,0)`): PySCF parity `|dE_UHF|=5.33e-12`, `|dE_CC|=1.54e-13`; smooth FD `TOT=1.58e-11 Eh/bohr`.
  - `OH` doublet: canonical `(T0)` vs PM localized `(T1)` invariance `|dE|=8.29e-12`, `max|dF|=1.87e-11`;
    all-coupled smooth FD `(T0) TOT=1.71e-9`, `(T1) TOT=1.72e-9 Eh/bohr` (ablation fails at `1.04e-3`).
  - `HBr (ECP10MDF)` `TOT=2.85e-7`, `HI (ECP28MDF)` `TOT=2.37e-8`, `BrH2` doublet `(T0/T1) TOT=1.71e-8`,
    `IH2` doublet `(T0/T1) TOT=5.63e-9/5.60e-9 Eh/bohr`.
  - Distorted benzene near-degeneracy: `cpl_res=2.70e-17`, `max_fd_err=2.81e-8 Eh/bohr`.
- `tests/native/test_smooth_dlpno_phase4_focal.cpp`:
  - Multi-cardinal `H2O+H2` DZ/TZ Smooth DLPNO-F12 + `(T0+)`/`(T1+)` + $\Delta\text{CV}$ + X2C-1e $\Delta\text{SR}$
    15-coord 4-pt Richardson FD: `T+_err=8.5e-11/8.9e-11`, `CV_err=4.6e-13`, `SR_err=1.9e-10`, `TOT_err=1.42e-8 Eh/bohr`.
  - Multi-cardinal `BrH2` doublet UHF + `ECP10MDF` + `(T0)` + UHF $\Delta\text{CV}$ FD verified `< 1e-6 Eh/bohr`.

## Consequences

- Atom-summed screening is slightly coarser than per-AO screening on large molecules, which is a
  favorable tradeoff because it guarantees exact rotational invariance and eliminates Goldstone-mode
  instability.
- Open-shell F12/CABS and UHF X2C-1e $\Delta\text{SR}$ currently fail loudly with explicit
  `std::invalid_argument` diagnostics (heavy-atom open-shell scalar relativity uses small-core MDF ECPs).

## Revisit when

- Adding native open-shell UHF-F12/CABS or UHF X2C-1e $\Delta\text{SR}$ support.
- Adding large-scale sparse block-compressed PNO/TNO storage for $>100$-atom production workloads.

## References

- `python/generativeqc_compiler/cc/smooth_uhf_pno.py`
- `src/posthf/smooth_dlpno_uhf.{hpp,cpp,cuda.cu}`
- `src/posthf/smooth_dlpno_focal.{hpp,cpp}`
- `tests/native/test_smooth_dlpno_phase4_uhf.cpp`
- `tests/native/test_smooth_dlpno_phase4_focal.cpp`
