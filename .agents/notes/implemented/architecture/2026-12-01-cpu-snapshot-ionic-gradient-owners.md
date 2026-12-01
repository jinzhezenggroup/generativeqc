# Decision: Contract CPU ECP and ionic derivatives on the prepared owner

Status: implemented
Date: 2026-12-01

Compatibility forces still need separate local and nonlocal ECP diagnostics.
Do not export their coordinate/AO panels merely to obtain those two atom
vectors. For analytic Gaussian ECPs the same triangular shell-pair traversal
can scatter both weighted derivative blocks before retaining the result. The
combined unsplit consumer keeps its existing accumulation order. For the
remaining operators, keep the checked coarse/fine quadrature and its refusal
gate exactly as before, but contract its bounded dense panels inside C++.

Bind both paths to the current snapshot and its immutable ordered spin density.
Charge the extra UKS spin sum and output stage to the provider inventory; charge
caller buffers separately. Neither a stale token nor a too-small reservation
may publish an output or work receipt. An unavailable ABI can use the existing
compatibility consumer; a budget refusal must not retry that consumer.

Nuclear repulsion uses the existing native signed gradient over effective ionic
charges. A fitted compatibility force does not create a Python nuclear executor
when this owner is present. Preserve the effective work count of one ionic pair
per unordered pair, independent of which owner evaluates it.

The focused regressions compare Gaussian and checked-grid ECP components with
dense contraction, Gaussian complete forces with reconverged energy differences,
and nuclear gradients with independent pair-energy finite differences. The route
test forbids the old nuclear JIT for a fitted compatibility endpoint.
