# Decision: Public periodic Cell, result metadata, and fail-closed admission contract (P0.3)

Status: implemented
Date: 2026-12-20

## Problem
Issue #805 establishes a multi-phase periodic/materials roadmap (P0–P8). Phases P0.1 and P0.2 already landed the periodic asset ownership inventory (`manifests/maintenance/periodic_asset_inventory.json`) and internal lattice/system primitives (`generativeqc_compiler.periodic.PeriodicCell` and `PeriodicSystem`). Before implementing periodic GFN2 (P1) or Γ-point Gaussian DFT (P2), the repository needed a stable public `Cell` input contract, periodic result/stress metadata, and endpoint-specific capability gates that preserve finite-system callers and fail closed without claiming periodic execution prematurely.

## Decision
1. Added a dedicated backend-neutral public module `python/generativeqc/periodic.py` (re-exporting `Cell` at top level `generativeqc.Cell`) containing:
   - `Cell`: immutable 3-D periodic system wrapping `PeriodicCell`/`PeriodicSystem`, preserving unwrapped Cartesian Bohr coordinates and atom order, exposing explicit fractional/Cartesian/wrapping/image-offset transforms and generation-incrementing `with_positions`/`with_lattice`, and rejecting partial periodicity (`pbc != (True, True, True)`) with `NotImplementedError`.
   - `KPointSampling`, `OccupationMetadata`, `StressConvention`, and `PeriodicMetadata`: detached, validated, JSON-serializable metadata records for periodic results.
   - `PeriodicCapabilities`: endpoint-specific capability record attached to `MethodCapabilities.periodic`, defaulting to `supported=False` with empty capability sets and failing closed on inconsistent combinations.
2. Frozen the single canonical Cauchy stress convention up front:
   - $\sigma_{\alpha\beta} = \frac{1}{\Omega}\frac{\partial E}{\partial \varepsilon_{\alpha\beta}}$ in `Hartree/Bohr^3` under homogeneous strain $A' = A (I + \varepsilon^\top)$, with hydrostatic pressure $P = -\frac{1}{3}\mathrm{Tr}(\sigma)$ and direct-lattice row derivatives in `Hartree/Bohr`.
3. Added optional `None`-defaulted `stress` and `periodic` fields on `Result` and `BatchItemResult` (leaving finite molecular outputs unchanged) and added fail-closed `Cell` rejection across `Calculator`, `PreparedBatch`, and `PrecisionCalculator` entrypoints before native allocation.
4. Registered `python/generativeqc/periodic.py` under `"generic-lattice"` in `manifests/maintenance/periodic_asset_inventory.json` so `tools/check_periodic_asset_inventory.py` enforces zero GFN2-internal dependencies on the public periodic module too.

## Rejected alternatives
- **Making `Cell` iterable over `Atom` entries**: rejected because passing a `Cell` to any finite-molecule helper or external consumer expecting `Iterable[Atom]` could silently drop the lattice and run a finite molecular calculation.
- **Encoding periodicity in method names (e.g. `pbc-gfn2`, `pbc-pbe`)**: rejected per #805 Architecture Principle 2; boundary conditions belong to the system (`Cell`), not a forked method namespace.
- **Deferring stress convention or k-point/occupation metadata until P1/P4**: rejected because freezing the Cauchy stress sign, occupation objective, and per-axis `PeriodicCapabilities` schema up front prevents downstream ABI/API churn across P1–P6.
- **Importing `PeriodicCapabilities` eagerly inside `_api_types.py`**: rejected to avoid a circular import cycle between `_api_types.py` (`Atom`) and `periodic.py` (`Cell`); `_api_types.py` uses a lazy `default_factory` instead.

## Invariants
- `Cell` must never implement `__iter__` over atoms.
- `python/generativeqc/periodic.py` and `python/generativeqc_compiler/periodic.py` must never depend on GFN2-specific internals (`model/gfn2/`, `gfn2_`, `gfn2.`).
- Partial periodicity (`pbc != (True, True, True)`) fails closed with `NotImplementedError` until explicitly qualified.
- `MethodCapabilities.periodic.supported` remains `False` until a periodic endpoint is independently qualified and admitted.
- Finite molecular callers experience zero behavior change (`Result.stress is None`, `Result.periodic is None`, single-use system generators in batch APIs are consumed only once).

## Evidence
- `python3 tools/check_periodic_asset_inventory.py`
- `python3 tools/check_public_api_docstrings.py`
- `pytest tests/python/test_public_periodic_contract.py tests/python/test_periodic_asset_inventory.py tests/python/test_periodic_cell.py tests/python/test_periodic_system.py`

## Consequences
- P1 (periodic GFN2-xTB) and P2 (Γ-point periodic Gaussian DFT) can plug directly into `generativeqc.Cell`, `MethodCapabilities.periodic`, `Result.periodic`, `Result.stress`, and `Cell.prepared_identity` without redefining public types or conventions.
- Maintaining `manifests/python_api_contracts.json` requires keeping all public `generativeqc.periodic` declarations covered.

## Revisit when
- Partial periodicity (1-D wires or 2-D slabs) is mathematically qualified with explicit dipole/vacuum-axis Coulomb conventions.
- P1.1 admits the first periodic GFN2 CPU energy endpoint, which will flip `MethodCapabilities.periodic` for that exact qualified context while keeping unadmitted methods/backends fail-closed.

## References
- Issue #805 (`[Tracking] Periodic/materials roadmap: Cell/PBC, Γ-point DFT, k-points, stress, hybrids, and phonons`)
- `python/generativeqc/periodic.py`
- `python/generativeqc_compiler/periodic.py`
- `docs/reference/python_execution_contracts.md`
- `manifests/maintenance/periodic_asset_inventory.json`
