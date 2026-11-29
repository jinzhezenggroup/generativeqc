# Decision: Bind explicitly compiled user XC to the prepared KS owner

Status: implemented for CPU and CUDA (bounded FP64 domain)
Date: 2026-11-29

## Problem

#2330 needs original scalar XC to change the self-consistent Hamiltonian and
its stationary derivative. Standalone order-0/1/2 point programs do not establish
that behavior. Treating an LDA basis/grid/provider selector as scientific model
identity would incorrectly inherit curated capabilities.

## Decision

Project a standalone `UserExpressionXCPrimitive` through the common MethodIR
and KsExecutionPlan. Keep scalar differentiation in Graph and compile an
order-one module explicitly; the runtime owns a local DSO pin through the
immutable native plan. Artifact source, runtime headers and binary are checked;
native loading verifies the science identity and ingredient mask. Geometry
rebuilds copy the owning plan, not a borrowed Python callback. The native final
state records the expression identity and checks Direct FP64 before use. Model
export for verification does not qualify legacy response/force consumers.

Use the existing polarized point ABI for both spin counts. The RKS quadrature
folds both spin derivatives into the original total-density derivative. The
adapter converts scalar sigma derivatives to Cartesian gradient coefficients and
vtau to the existing half-weight weak-form coefficient. The stationary grid and
Pulay owner consumes the very same point function. Reject nonvanishing vacuum
energy for molecular execution; keep old standalone LDA identity and grammar
behavior distinct from molecular admission. No source compiler or dynamic
functional registry runs inside replay.

## Qualification

The CPU FP64 molecular tests use HeH+, H₂ and water RKS, and LiH+ and H₂+ UKS, with independent libcint
overlap, one-electron and ERI inputs and NumPy integration of hand-derived
energy and vxc on the exact native quadrature. They compare the actual physical
Fock, reconstructed occupied density, residual and forces on two geometries per
spin/ingredient combination. Complete forces are compared to independently
reconverged plus/minus displacements without warm starts. Run:

```sh
python -m pytest -q tests/python/test_xc_user_expression{,_program,_scf}.py
python tools/check_compiler_structure.py
```

## CUDA ownership and qualification

Do not register a custom expression in the global automatic CUDA table. Carry
the device point program through XC sizing, dense traversal and final-token
construction; the owner retains the module across geometry replacement. Select
a packaged staged stationary consumer of the same ingredient mask and spin,
and attach that same point producer to an owner-local binding before evaluating
forces. This reuses integral weights, AO and moving-grid response without
borrowing a built-in functional's model identity. Unavailable consumers are
energy-only; no compatibility force path is allowed.

On an RTX 5090 (`sm_120`), the six scheduled HeH+ RKS / LiH+ UKS tests cover
LDA, GGA and meta-GGA, two geometries, strict CPU energy/force agreement,
reconverged CUDA finite differences, loaded artifact identity, device capacity
and staged point work. The reduced CUDA validation build disabled optional shell
AOT and used fast compilation; this is scientific endpoint coverage, not a
release performance measurement. With the CUDA build settings in
`docs/developer/custom_xc_expressions.md`, run:

```sh
export GENERATIVEQC_LIBRARY=/path/to/cuda/libgenerativeqc.so
export GENERATIVEQC_TEST_USER_XC_NVCC=/path/to/nvcc
export GENERATIVEQC_TEST_USER_XC_ARCH=sm_120
# Optional: point GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY at a separate CPU
# library if the CUDA build omitted the packaged host derivative inventory.
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  python -m pytest -q tests/python/test_xc_user_expression_scf.py -k cuda_native
```
