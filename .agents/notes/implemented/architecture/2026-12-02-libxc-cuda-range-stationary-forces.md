# Decision: Reuse native stationary forces for Libxc range/VV10 recipes

Status: implemented
Date: 2026-12-02

## Decision

Compile both stationary spin layouts from each structurally admitted range/VV10
recipe. The staged point program supplies the exact physical-spin E/vxc already
used by SCF. Native Direct J/SR/LR, one-electron, Pulay, and moving-grid sources
complete the stationary reduction. Pure LR omits the semantic SR slot even
though the Direct derivative ABI can transport a fixed J/SR/LR packet. VV10
supplies a separate resident six-channel cotangent lease, potentially on a
different grid; it must not be replaced by the staged semilocal point tile.

## Invariants

- Bind the complete electron Hamiltonian, including the absence of SR or VV10.
- Preserve strict FP64, fused order-3 grids, and all-electron Direct s/p force
  admission. Omitted stationary bindings are energy-only, without Python/JIT
  fallback. The resource quote includes the actual recipe's XC and VV10 owners.
- Separate structural admission from numerical qualification; no fixture-name
  gate belongs in the default stationary package.

## Evidence

`tests/python/test_libxc_range_cuda.py` discovers all 32 spin-specific bindings
and validates their exact source inventory. The Slurm RTX 5090 endpoint gate
passed for both omega-B97X aliases, pure LR (omega-B97 RKS and LC-QTP UKS),
range+VV10 (omega-B97X-V RKS), and VV10-only (B97M-V UKS), including separate
VV10 grids. Analytic forces agree with centered differences of separately
reconverged energies to 2e-6 hartree/bohr and conserve total force to 2e-8.
This gate forbids Python force orchestration and checks resource quotes. It
used freshly compiled stationary, point, and dependent KS objects linked
against existing unaffected objects, not a full fresh release build.

## References

- PR #3420 and `.agents/notes/implemented/architecture/2026-12-01-libxc-cuda-structural-admission.md`.
- `docs/user/libxc.md`.
