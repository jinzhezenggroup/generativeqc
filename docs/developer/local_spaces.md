# Local spaces and native Smooth PNO/DLPNO

GenerativeQC contains two distinct local-correlation layers:

1. **Native C++/CUDA Smooth PNO / Smooth DLPNO runtime** (`generativeqc::local_cc`
   under `src/posthf/smooth_dlpno*.{hpp,cpp,cu}`), which uses build-time
   TensorIR AOT kernels for smooth spectral PNO filtering, Pipek–Mezey coupled-perturbed
   localization (CPL), closed-shell and open-shell UHF analytic nuclear forces,
   local `(T0)`/`(T1)`/`(T+)` triples, and multi-cardinal Smooth DLPNO-F12/ECP
   focal-point execution.
2. **Experimental Python local-space prototype** (`tools.generativeqc_local_cc`),
   which builds immutable local occupied/pair spaces on CPU from canonical RHF
   references for standalone inspection and benchmarking.

Neither layer is registered as a public Python `Calculator` selector yet.

## Native Smooth PNO / Smooth DLPNO runtime

The native `generativeqc::local_cc` runtime eliminates discontinuous potential
energy surfaces from hard PNO rank cutoffs by replacing step truncation with a
$C^2$ quintic spectral filter and propagating exact reverse-mode Fréchet
derivatives through the localization, pair-density, amplitude, Lambda, and
coupled-perturbed response stages.

### Core components and source ownership

- **Compiler-owned AOT kernels**: `python/generativeqc_compiler/cc/smooth_pno.py`
  and `python/generativeqc_compiler/cc/smooth_uhf_pno.py` define the smooth
  PNO filter, pair-density, weighted-residual, and reverse-mode VJP TensorIR
  programs emitted to CPU/BLAS and CUDA/cuBLAS headers by
  `tools/generate_f12_aot.py`.
- **Closed-shell Smooth PNO DF-CCSD** (`src/posthf/smooth_dlpno.{hpp,cpp,cuda.cu}`):
  - Native Mulliken Pipek–Mezey occupied localization
    (`localize_pipek_mezey_mulliken`) with analytic Jacobi sweeps and exact
    CPL response for gradients.
  - `SmoothPnoMode` supports `FullCanonical`, `HardPnoMp2Recovery`,
    `StepWeight`, and `SmoothQuintic` ($f(x) = 6x^5 - 15x^4 + 10x^3$ on
    finite $[n_{\text{lo}}, n_{\text{hi}}]$ with $n_{\text{lo}} < n_{\text{hi}}$),
    with calibrated `SmoothPnoPreset` windows (`SmoothNormal`:
    `(1.0e-7, 3.33e-7)`, `SmoothTight`: `(5.0e-8, 1.0e-7)`).
  - `compute_smooth_pno_ccsd_cpu` evaluates energies, per-pair occupation and
    weight diagnostics, and relaxed analytic Cartesian forces (`-dE/dR`,
    Hartree/Bohr); analytic forces require a full-rank OBS overlap and reject
    reduced-rank overlaps.
- **Spatial screening and local triples**
  (`src/posthf/smooth_dlpno_spatial.{hpp,cpp,cuda.cu}`,
  `src/posthf/smooth_dlpno_triples.{hpp,cpp,cuda.cu}`): atom-summed
  $d_{\text{atom}}[i, A] = \sum_{\mu \in A} ((SL)_{\mu i})^2$ PAO, local-fitting,
  pair, triple screening, and smooth triple-local DF fitting
  (`enable_triple_local_fitting`, `triple_fit_lo/hi/gamma`) weights (strictly
  $SO(3)$-invariant on real-spherical AO shells), active-space `n_frozen_core`
  support, energy-only `hard_spatial_domain` control for 4-way hard/smooth
  crossing audits, per-pair PNO spectrum diagnostics, and semicanonical local
  `(T0)` plus iterative local `(T1)` with full off-diagonal localized occupied
  Fock couplings and exact reverse-mode triple-local-fit adjoints. For spatial
  calculations with `include_ccsd=true`, analytic forces require `SmoothQuintic`
  (with finite $n_{\text{lo}} < n_{\text{hi}}$) or `FullCanonical`;
  `HardPnoMp2Recovery`, `StepWeight`, and `hard_spatial_domain=true` reject
  analytic force requests.
- **Open-shell Smooth DLPNO-UHF**
  (`src/posthf/smooth_dlpno_uhf.{hpp,cpp,cuda.cu}`):
  - Supports full open-shell dual-domain smooth locality: spin-resolved moving
    PAO virtual domains (`enable_pao_domain`, `pao_lo/hi` via $U_v = S^{1/2}
    C_{\text{vir}}$), regularized local DF fitting (`enable_local_fitting`,
    `fit_lo/hi/gamma`), independent smooth UMP2-PNO compression
    (`mp2_mode = SmoothMp2Pno`, `mp2_n_lo/hi`), and Smooth CC-PNO / `(T0)` /
    `(T1)` with separate `mp2_anchor_forces` for $E_{\text{CC,inc}} =
    E_{\text{CC,pair}} - E_{\text{MP2,anchor}}$ and exact reverse-mode analytic
    forces.
  - Uses atom-summed Mulliken support proxies
    $d_{\text{atom}}[i, A] = \sum_{\mu \in A} ((SL)_{\mu i})^2$, which are
    strictly $SO(3)$-invariant for real-spherical AO shells so linear
    degenerate radicals (such as $^2\Pi$ OH) preserve exact axial $SO(2)$
    Goldstone invariance and avoid spurious orbital-rotation forces. The native
    driver also accepts Cartesian AO input, where summing unmetricized
    Cartesian component squares for $l \ge 2$ shells (such as Cartesian $d$
    shells) does not retain strict $SO(3)$ invariance.
  - Normalizes per-orbital singles filters $W_{s,\sigma}[i]$ by the smooth
    partner-weight sum $S_i = \sum_j w_{ij}$ (with a $C^2$ quintic floor for
    $S_i < 10^{-3}$) so distant zero-weight fragments preserve size consistency,
    and accepts external `initial_density_alpha` / `initial_density_beta`
    (`dm0`) initial guesses (including converged native CPU/CUDA DF-UKS spin
    densities) for DF-UHF reconvergence.
  - Solves symmetric coupled UHF CPHF with preconditioned conjugate gradients
    (PCG) and handles empty minority-spin channels ($n_{\text{occ},\beta} = 0$)
    and small-core scalar MDF ECPs (`ECP10MDF`, `ECP28MDF`) analytically.
- **Unified multi-cardinal focal-point driver & upstream P4 integration**
  (`src/posthf/smooth_dlpno_focal.{hpp,cpp}`, `src/posthf/f12_focal.{hpp,cpp}`):
  - `execute_smooth_dlpno_focal_cpu` (E+F) and
    `execute_smooth_dlpno_focal_energy_cpu` (strict energy-only) combine
    multi-cardinal CBS HF(+CABS) and local MP2 + molecular DF-MP2-F12/3C(FIX)
    corrections (both closed-shell RHF and open-shell UHF), conventional local
    CCSD increments (explicitly flagged in
    `provenance.is_hybrid_f12_conventional_cc` when paired with F12),
    `SmoothFocalTriplesModel` (`None`, `LocalT0`, `LocalT1`, `LocalT0Plus`,
    `LocalT1Plus` via per-occupied-orbital build-time AOT Kállay `(T+)` in the
    shared localized active occupied frame with exact cotangents and CPL
    pullback), and optional additive `ΔCV` and closed-shell/open-shell X2C-1e/DLU
    `ΔSR` slots.
  - Upstream `f12::execute_f12_focal_cpu` directly supports Smooth DLPNO
    dispatch via `F12FocalRequest::smooth_dlpno` (including dual-cardinal
    `high_ccsd_slot` and `(T+)`), preserving exact parity with the canonical
    F12 focal path when `full_canonical=true`.
  - Smooth focal slots enforce same-root HF and active occupied subspace
    agreement (both RHF and UHF $\alpha/\beta$) between F12 and Smooth local
    solvers, reject mismatched `n_frozen_core` vs
    `delta_cv_slot.options.n_frozen_valence` to prevent core-valence double
    counting, and reject unshared separate `df_jk_aux_system` on Smooth F12
    slots. Open-shell UHF F12/CABS fails closed on `n_frozen_core != 0` and
    `(T+)` (use `LocalT0`/`LocalT1` with `n_frozen_core == 0`).
- **Bounded sparse-block Smooth/Hard DLPNO execution core**
  (`src/posthf/smooth_dlpno_sparse.{hpp,cpp}`,
  `src/posthf/smooth_dlpno_sparse_cuda.cu`):
  - `compute_sparse_dlpno_cpu` executes the single unified `generativeqc::local_cc`
    stack without dense $O^2 V^2$ or $O^3 V^3$ allocations when spatial/PNO/TNO
    locality is active, supporting `FullCanonical`, `HardPnoMp2Recovery`, and
    `SmoothQuintic` modes with `LocalT0` (streaming $O(r_{\text{tno}}^3)$ scratch,
    zero persistent $T_3$, and contiguous local-fitting AO transform when
    $m_{\text{aux}}(ijk) < 0.75 N_{\text{aux}}$) and iterative `LocalT1`
    (bounded active compressed $r_{\text{tno}}^3$ blocks).
  - Combines $SO(3)$-invariant atom-summed PAO/fit/pair/triple domains,
    compact $m_{\text{ao}} \times m_{\text{ao}}$ Gram PAO orthogonalization,
    1-orbital-slice BLAS-3 iterative LMP2, smooth $C^2$ MP2 pair-energy
    screening (`enable_pair_energy_screening`, retaining 100% of weak-pair
    LMP2 dispersion energy in `mp2_pno_recovery_energy`), local-AO Löwdin
    neighborhood outer-$k$ BLAS-3 exchange-ring CCSD, and CSR strong-pair triple
    enumeration with 3-split shared $T_3$ contractions.
  - Enforces explicit `host_memory_budget_bytes` (fail-closed preflight) and
    `device_memory_budget_bytes` (automatic multi-chunk batching, fail-closed if
    a single padded pair/triple exceeds budget), and provides bucketed GPU
    acceleration (`use_cuda=true`, `run_sparse_dlpno_ladder_buckets_cuda`,
    `run_sparse_dlpno_triples_gemm_batch_cuda`) through the shared
    `CudaContractionContext` / `generativeqc_tensor::gemm` provider with
    resident reusable device workspace buffers and aligned rank/aux bucketing.

See the
[Smooth DLPNO-UHF and focal decision note](../../.agents/notes/implemented/numerics/2026-12-04-smooth-dlpno-uhf-screening-and-focal.md),
the
[Smooth DLPNO invariants and per-orbital (T+) note](../../.agents/notes/implemented/numerics/2026-12-05-smooth-dlpno-invariants-and-per-orbital-tplus.md),
the
[Sparse-block Smooth DLPNO performance note](../../.agents/notes/implemented/performance/2026-12-05-sparse-block-smooth-dlpno-core.md),
and the
[Smooth DLPNO audit completion and 4-way crossing note](../../.agents/notes/implemented/numerics/2026-12-06-smooth-dlpno-audit-completion.md)
for the $SO(3)$ invariance analysis, 4-way hard/smooth crossing methodology,
UHF dual-domain/F12/SR integration, calibration benchmarks, sparse scaling
evidence, and verification gates.

## Experimental Python local-space prototype

`tools.generativeqc_local_cc` builds experimental local spaces from the immutable
canonical RHF reference and bounded integral providers. It implements Mulliken
Pipek–Mezey occupied localization, projected AO virtual domains, and restricted
pair-natural orbitals (PNOs). It does not register local MP2, local CCSD(T), or
local-correlation gradients as production methods.

### Mathematical conventions

Occupied localization maximizes `sum(A,i) q[A,i]**2`, where `q` contains spatial
orbital Mulliken atomic populations. Symmetrized atomic population operators
resolve the occupied identity in the actual AO overlap metric. Jacobi rotations
optimize each occupied pair analytically. The result records the initial/final
objective, gradient, sweeps, timing, atom partition and occupied rotation. Failure
to satisfy the gradient gate raises; a converged local maximum is not declared
the unique global solution.

For canonical occupied coefficients `Co`, virtual coefficients `Cv`, and
localization rotation `U`, the local occupied coefficients are `Co @ U`.
The complete occupied Fock `U.T @ diag(eps_occ) @ U` is retained. Localized
occupieds are noncanonical, so diagonal local denominators would change MP2.
This implementation instead rotates the independently audited canonical MP2
amplitudes exactly:

```text
T_local[i,j,a,b] = sum(k,l) U[k,i] U[l,j] T_canonical[k,l,a,b]
G_local[i,j,a,b] = sum(k,l) U[k,i] U[l,j] (k a|l b)
```

A selected AO domain `E` is projected out of the occupied metric. In canonical
virtual coordinates its columns are `X = Cv.T @ S @ E`. Spectral normalization
of `X.T @ X` removes unsupported directions under explicit absolute/relative
cutoffs. Duplicate or occupied-contaminated input directions produce diagnosed
rank loss, not invented virtual orbitals. All AOs recover the complete virtual
space for a valid full-rank reference.

For each unordered occupied pair `i<=j`, project its amplitude into the chosen
orthonormal virtual domain. The restricted PNO density is

```text
tildeT = 2*T - T.T
D = (tildeT.T @ T + tildeT @ T.T) / (1 + delta_ij)
```

Equivalently, for `T=S+A` with symmetric `S` and antisymmetric `A`, the numerator
is `2*S@S + 6*A.T@A`, which is positive semidefinite. PNO eigenvalues are spatial
pair-density occupations with this convention; they are not energy-error bounds.
Adjacent eigenvalue clusters are retained together if any member passes the
explicit occupation threshold. Near-threshold clusters are flagged as rank
crossings. `keep_full_space=True` also retains zero-occupation directions, which
is necessary for an unambiguous full-space recovery gate.

For PNO columns `Q` in canonical virtual coordinates, the recorded pair energy is

```text
t = Q.T @ T_local[i,j] @ Q
g = Q.T @ G_local[i,j] @ Q
E_pair = (2 - delta_ij) * sum(t * (2*g - g.T))
```

The multiplicity accounts for the two ordered off-diagonal occupied pairs.
Full virtual retention recovers the canonical MP2 energy and amplitudes for the
same Hamiltonian. With truncation, this is a projection of canonical MP2 into
pair spaces. It does not solve the coupled approximate local-MP2 equations and
is not marketed as DLPNO-MP2 or another established local method.

### Ownership, identities and budgets

Records own immutable FP64 arrays. Parent reference, Hamiltonian, localization,
domain, pair labels, spectra, thresholds and ranks remain explicit. Projectors
describe mathematical subspaces; `gauge_identity` additionally records the basis
used for amplitude coordinates. Exact numeric hashes are reproducibility keys;
compare projectors numerically when testing equivalent eigensolver gauges.
`PairSpace.overlap(other)` supplies the rectangular `Q_pair.T @ Q_other` needed
for future pair-coupled equations. Changed parent states cannot reuse overlaps or
amplitudes based only on equal dimensions.

`build_local_mp2` reserves its numeric storage first and passes the remaining
budget to a fresh conventional or DF provider. Only one localized pair transform
is formed at a time; retained pair spaces and amplitudes are counted. The
provider supplies bounded native AO tiles and never creates a molecular AO
four-index tensor. Small-denominator failure propagates from audited canonical
MP2 without clipping. Unfrozen, real, closed-shell references are required.

The initial local-space consumer runs on CPU with explicit NumPy transforms.
Budgets cover numeric arrays and provider reservations; Python/interpreter and
library allocator overhead are outside that scope. Dense canonical MP2
amplitudes remain necessary for this prototype and are budgeted. This is not
yet a linear-scaling local-correlation implementation.

```python
from tools.generativeqc_local_cc.localization import localize_occupied
from tools.generativeqc_local_cc.spaces import projected_virtual_space
from tools.generativeqc_local_cc.mp2 import build_local_mp2

# snapshot and source are validated reference objects for the same Hamiltonian;
# ao_atoms contains the physical atom owner of every AO, in source order.
localized = localize_occupied(snapshot, ao_atoms)
domain = projected_virtual_space(snapshot)
result = build_local_mp2(
    snapshot,
    source,
    localized,
    domain,
    occupation_threshold=1e-7,
    budget_bytes=128 << 20,
)
print(result.observed_energy_difference)
```

Supply the matching `metric=...` for a DF reference. The provider validates the
exact auxiliary metric identity. No conventional/DF substitution is implicit.

Localization/domain response and PNO-rank derivatives are **unsupported**.
Even away from rank crossings, a force cannot omit that response. The
[benchmark report](../../benchmarks/results/local-spaces-182/README.md) gives
independent references, full-space recovery, truncation errors and measured costs.
