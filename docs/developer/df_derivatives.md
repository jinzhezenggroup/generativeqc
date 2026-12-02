# Generated density-fitting response

CUDA DF-HF gradients use generated two-/three-center derivatives and contract
external response weights before downloading the gradient. The former
coordinate-wise CUDA force implementations and `GENERATIVEQC_DF_DERIVATIVES` selector
are removed. CPU DF calculations and independent CPU/libcint validation remain
available. Overlap, kinetic, and nuclear-attraction response now always uses the
compiler-owned generated consumer; only its diagnostic schedule mapping remains selectable.

## Independent response contract

For raw three-center integrals `A[mu,nu,P]` and the auxiliary Coulomb metric
`M[P,Q]`, the generic consumer evaluates

\[
 g_{ax}=\sum_{\mu\nu P}\bar A_{\mu\nu P}
          \frac{\partial A_{\mu\nu P}}{\partial R_{ax}}
       +\sum_{PQ}\bar M_{PQ}\frac{\partial M_{PQ}}{\partial R_{ax}}.
\]

The C API `generativeqc_system_df_gradient_cuda` accepts full row-major weights,
including arbitrary nonsymmetric matrices. The auxiliary index is contiguous
in A: `((mu*nbf+nu)*naux+P)`. Each dense element contributes once; there are no
implicit triangular factors. A null weight pointer denotes zero for that
operator, with the declared full dimension still required. The returned
quantity is a **positive energy gradient**, without one-electron, overlap
Pulay, or nuclear-repulsion terms. HF force assembly negates the total once.
The interface does not require a density matrix or an HF energy expression.

For a complete contiguous metric panel, the cooperative CUDA schedule evaluates
the generated derivative once per unordered auxiliary pair, since `M[P,Q]` and
`M[Q,P]` are the same function of physical centers. It scatters the two original
weights separately; weights need not be symmetric, diagonal terms are not
doubled, and adding large opposing weights cannot overflow an intermediate sum.
Partial, offset, strided and serial panels, and distributed gradient sinks,
retain the dense traversal. `GENERATIVEQC_DF_METRIC_DERIVATIVE_PAIRS=0` restores
dense metric evaluation; unset or `1` admits the eligible reuse route, while
other values reject. The control participates in resource/checkpoint identity.
Component traces retain dense weight count, actual pair tasks and folded-panel
count; reducing derivative work does not reduce the dense weight storage.

When every auxiliary shell is at most g and every AO polynomial is harmonic
(spherical shells, or Cartesian s/p), a complete metric panel instead runs one
thread per ordered auxiliary shell pair. A harmonic degree-l polynomial S obeys
`S(r-A) exp(-a|r-A|^2) = (2a)^-l S(d/dA) exp(-a|r-A|^2)`, so each AO is an exact
combination of degree-l Hermite Gaussians. The thread projects the symmetric
weight block `W[P,Q]+W[Q,P]` onto those monomials and contracts it with the
compiler-owned DF radial recurrence raised by one order, differentiating only the
first center; the ordered sum over both orientations is the full gradient, and
same-atom pairs, which cancel exactly, are skipped. The host builds the
coefficient table from the same normalized expansions as the derivative view and
rejects any non-harmonic polynomial. Range-separated operators, auxiliary h,
Cartesian d and above, partial panels and serial or distributed sinks keep the
per-AO route. `GENERATIVEQC_DF_METRIC_DERIVATIVE_SHELLS=0` keeps the per-AO pair
route, unset or `1` admits the shell route, other values reject; it is reached
only while the pair control above is unset or `1`. The control participates in
resource/checkpoint identity, and `metric_derivative_shell_panels` counts
admitted panels. The standalone API uses the same route when one uploaded tile
holds the whole metric.

Orbital and auxiliary systems share physical atom coordinates, but their
shells can have different owners, orderings, and Cartesian/spherical
representations. Both auxiliary centers move in dM. The three mathematical
centers of dA accumulate on their actual atoms, including shared-atom cases.
The standalone API changes its output only on success and restores the
calling thread's CUDA device after stream cleanup.

## Mathematical generation

`python/generativeqc_compiler/integral/df_derivatives.py` differentiates the physical value DAG
introduced by the generated DF value implementation. The interpreter covers
the prefactor, Gaussian decay, shifts, and Boys argument; differentiating a
Boys node uses `dF_m(T)/dT = -F_(m+1)(T)`.

The CUDA emitter rewrites the same Gaussian axis-moment DAG as coefficients
in `u=t^2`. Products of the three axis polynomials integrate against shared
Boys moments F0 through F10. Center derivatives use the Gaussian identity
`d_A g_a = 2*alpha*g_(a+1) - a*g_(a-1)`; A/B responses share primitive and
axis-polynomial intermediates, and C follows from translation. This avoids
differentiating fitted quadrature roots and avoids runtime AD objects. The
mixed-axis covariance is `(.5/p) * (p/(p+q)) * u`.

Public shells remain s/p/d/f. Raising one internal orbital power to four is
an implementation requirement of differentiation and does not expose a new
public shell family. A metric primitive uses its two real auxiliary centers;
no normalized dummy basis contributes to its derivative.

Bulk coordinate tensors, bounded metric/three-center source tiles, and the
externally weighted consumer instantiate the same generated derivative policy.
`src/runtime/cuda_gaussian_products.cuh` owns rank-generic traversal of normalized
primitive products and sparse Cartesian AO terms. Its policy supplies the
scientific evaluator and accumulated channels; the traversal supplies cyclic
lane ownership, physical atom projection, and final gradient scatter. DF values
instantiate this same runtime with a separately generated value policy.
Adding a supported angular class therefore does not require another native
formula-specific contraction loop. Coordinate consumers project the contracted
center channels, while weighted consumers scatter them after contraction.

The shared generated scalar headers use internal device linkage so independent
CUDA translation units can include them safely. Value and derivative policies
have separate headers; a derivative-only consumer does not register unused Rys
value tables. CPU and libcint definitions remain independent numerical oracles.

`--derivatives` selects these programs in `tools/generate_df_kernels.py` and
`tools/validate_df_values.py`. Raw all-class fixtures include coincident
centers, center translation, independent libcint derivatives, spherical
projection, and multiple finite-difference steps.

## HF reverse chain

`DensityFittingRHFResponsePlan` now represents the RHF method-level reverse
algebra through the common `StationaryProblem` boundary. The native response
adapters remain execution owners for dynamic-size tiling, cuBLAS/cuSolVER,
resident/packed storage and callbacks; they are not a second source of integral
derivative mathematics. Geometry pullbacks terminate at the generated
three-center/metric derivative providers. The RHF force entry takes its `cJ=1` and
`cK=1/4` contract from this plan, and the dense A/M Coulomb/exchange accumulation
kernels are emitted from the same stationary-plan identity.

For a symmetric density D, write `rho_P = sum_ij D_ij A_ijP` and
`Q_PQ = A_P : (D^T A_Q D)`. A contribution to the two-electron energy has form

\[
E=\tfrac12 c_J\rho^T M^+\rho-c_K Q:M^+.
\]

For full-rank pure-Coulomb CUDA response, the optional Hermite owner contracts
the metric term directly from `v = M^-1 rho`: `-c_J/2 * v^T (dM) v`.
It refreshes the auxiliary Hermite density from the current signed `v`, then
reuses the generated raised-potential contraction and center projection.
Exchanging the two metric indices makes their derivative contributions equal;
one complete target-center traversal cancels the energy factor of one half.
This avoids constructing the dense metric cotangent and requires no additional
owner allocation. The output is additive, including graph replay with changed
or zero potentials. The callback requires matching owner, stream, device and
atom extent; exchange, truncated metrics, diagnostic schedules and unavailable
owners retain the general bounded metric-weight consumer below.

The bounded host adapter in `src/scf/df_response_weights.cpp` forms

\[
 \bar{M^+}_{PQ}=\tfrac12 c_J\rho_P\rho_Q-c_K Q_{PQ},\qquad
 \bar A_{ijP}=c_J D_{ij}(M^+\rho)_P
              -2c_K\sum_Q(M^+)_{PQ}(D^T A_Q D)_{ij}.
\]

RHF uses `(c_J,c_K)=(1,1/4)`. UHF adds total-density `(1,0)` and the two
spin-density `(0,1/2)` contributions. The adapter retains only a bounded
auxiliary block of raw AO matrices and response weights. Its two-dimensional
strided callback submits that whole block, avoiding a complete transpose into
dense A-weight storage. The same range mapping preserves row position when an
upload splits a block inside an AO row. Exposing auxiliary and AO-pair work in
one launch avoids underfilling the GPU with one small kernel per auxiliary.
Callback uploads finish before these host buffers are reused.
Partial auxiliary blocks deliberately reread Q slices and recompute exchange
responses. Retaining all such responses can exceed the same hard budget;
secondary blocking or an explicitly charged optional cache remains future
performance work. The generated adapter applies the metric reverse map once
per HF response. Raw coordinate derivatives remain available through the generated
integral API; complete CUDA HF response no longer materializes those tensors.

The metric weight is the self-adjoint spectral Frechet response of the
truncated pseudoinverse applied to `bar_(M+)`. Its versioned custom rule is
owned by `SymmetricMatrixFunctionSpec`; the runtime-sized CUDA lowering is
compiler-generated and the DF owner supplies the validated eigensystem, cutoff,
scratch and stream. In an eigenbasis its divided
difference is `(f(lambda_i)-f(lambda_j))/(lambda_i-lambda_j)`, with
`f(lambda)=1/lambda` in the retained subspace and zero in the discarded
subspace. Retained/retained pairs use `-1/(lambda_i*lambda_j)`; discarded pairs
use zero. Mixed pairs preserve finite discarded eigenvalues. For example,
retained eigenvalue 1 and discarded eigenvalue .2 give a mixed coefficient
+1.25. Replacing the discarded eigenvalue with zero incorrectly gives +1.
This includes motion between retained and discarded subspaces
without differentiating an arbitrary eigenvector gauge.

An eigenvalue within `128*epsilon*largest_eigenvalue` of the requested cutoff
is diagnosed as an unresolved rank crossing. An inverse whose retained mask
disagrees with that cutoff is rejected. The legacy helper can infer a mask
when given threshold zero, but only callers supplying the actual positive
threshold can diagnose distance from their cutoff; HF supplies that threshold.

## Boundaries, memory, and replay

The iterative CUDA DF J/K, density, and eigensolver path remains intact.
Generated force finalization replaces complete coordinate-indexed dA/dM
storage with a small device gradient and bounded weight tiles. `thread`
(the retained default mapping name) uses a generated 32-thread block schedule:
four lanes split one element's primitive products, and eight elements progress
per warp. Generic subgroup reduction combines center channels before one lane
scatters them to physical atoms. Zero weights and ragged tile tails preserve
complete participating subgroups. `serial` is an explicit deterministic traversal selected with
`GENERATIVEQC_DF_DERIVATIVE_MAPPING=serial`.

The standalone `maximum_bytes` limit bounds owned numeric host staging and
owned device allocations separately. `maximum_tile_elements` can further
bound the uploaded weight tile. Caller weights/system data and opaque CUDA
storage are outside those counters. Only `3*Natom` doubles return to the
standalone caller.

Positive-budget source plans keep the complete HF density response on device.
The setup eigensystem and inverse square root remain resident; bounded raw
value slices, A weights, and the spectral Frechet reverse map are computed on
the owning stream. Only basis metadata and physical densities are uploaded,
and only the final `3*Natom` gradient is downloaded. The map includes finite
discarded metric eigenvalues; unresolved rank crossings fail before response
allocation. [The device replay ledger](df_device_replay.md) describes its
lifetimes, allocation floor, transfer counters and validation.

The compatibility resident plan still borrows host raw values and computes
weights through the independently maintained host adapter. Its transfers are
reported explicitly. This adapter is not a fallback for a failed source plan.
Standalone arbitrary external weights also retain their documented upload
boundary. Primitive values and center derivatives use the same generated
interfaces in both execution modes.

For a positive DF working-set request, the public value is a hard upper bound
on the combined value/response owners and is never enlarged. Energy-only J/K
uses the whole resolved allowance. Force calculations divide the same total
according to the staged value/response workload instead of an unconditional
50/50 split; UHF also charges its total spin-density temporary against the
response owner. With a zero request, AO/auxiliary/atom/batch/DIIS dimensions
resolve a bounded automatic allowance. CUDA owners use live free/total device
memory when available while reserving explicit headroom; CPU/probe-unavailable
resolution uses a deterministic conservative fallback. The resolved contract
is frozen on the prepared owner and replayed without re-probing. A resource
ledger, when requested, enforces total owned device allocations across the
complete execution.
Prepared response state and its CUDA plan are invalidated together when the
mapping, effective budget, or metric cutoff changes; geometry invalidation follows
the existing fixed-topology plan contract. Energy-only caches do not require a
bound response. Generated response failures propagate through CUDA force assembly. Python singlepoint errors
retain the native scientific diagnostic before destroying its context.

## Completed shared-traversal retirement

The final [DF ownership bundle](../../benchmarks/results/cuda-ownership/df/README.md)
binds the complete five-sample, 18-case comparison to the source and original
optimized objects that include the old response's removal. It retains all four
energy-plus-force geometry phases and the separate energy-only numerical and
2% non-regression gates. Independent CPU/libcint/PySCF comparisons, full native
and Python integration tests, and actual-library sanitizer results accompany it.

## Validation and archived evidence

Numerical and integration tests cover arbitrary nonsymmetric weights, mixed
basis representations, auxiliary shell permutation, shared and independent
centers, constrained budgets, partial tiles, deterministic repeats, and
allocation rejection. Complete HF checks compare RHF and UHF against
independent PySCF energies, analytic forces, and finite differences, including
auxiliary-only atom motion, replay, and rank-crossing diagnostics.

The compact archived RTX 5090 summary and Nsight profile CSVs from the earlier
opt-in qualification remain under
[`benchmarks/results/df-derivatives-rtx5090/raw-summary.json`](../../benchmarks/results/df-derivatives-rtx5090/raw-summary.json)
(162 fixtures, 67,679 primitive records, maximum error 3.63e-13). Those
historical snapshots describe their recorded revision only; the retired
coordinate-wise selector no longer exists in the current tree.

When live free memory is smaller than the desired reservation, automatic DF
planning retains its half-free fallback and reports the actual reservation,
not a target larger than observed free memory. This does not change the resolved
value/response budget or establish device endpoint qualification.
