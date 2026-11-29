# Decision: Keep Named KS Defaults Backend-Bound

Status: implemented
Date: 2026-11-29

## Problem

The Python facade previously obtained authenticated named-KS execution defaults
only from the v1 policy query, which deliberately accepts CPU catalog entries
only. CUDA-only named methods therefore used Python resolver defaults even
though the native catalog is the authority for their method identity, grid
defaults, nonlocal-correlation metadata, and SCF preparation domain. Widening v1
would have changed its established CPU-only contract.

## Decision

Keep v1 CPU-only and add v2 with an explicit backend selector and echoed backend
receipt. V2 accepts only an exact selector/identity binding present on the
requested backend; it returns catalog preparation-input SCF domain and grid
policy metadata without admitting an endpoint, system, or resource budget.
CUDA Calculator uses v2 only when a named catalog graph was discovered. Older
libraries without v2 retain Python compatibility defaults; once v2 is present,
a selected refusal is an error and never retries the Python resolver.

Implicit standard/tight Treutler levels remain 3/4. For nonlocal methods, a
changed Treutler XC level receives the independent default VV10 level 3, while
explicit primary and nonlocal grids retain precedence. Explicit graph
compositions do not borrow named catalog defaults. CUDA runtime SCF-domain
specializations remain controlled by native execution gates and are not
performed by this receipt.

## Rejected alternatives

- Widening v1 would silently change its CPU-only ABI semantics.
- Treating a selected v2 refusal as a cache/catalog miss would let the Python
  resolver override a native authority that was present but refused the request.
- Using the receipt to admit CUDA execution or select runtime SCF specialization
  would conflate preparation metadata with endpoint and execution gates.

## Invariants

- V1 accepts CPU catalog rows only; v2 binds defaults to the requested backend.
- V2 failure is transactional and does not mutate the output receipt.
- A backend-bound defaults receipt is not method, endpoint, system, or resource
  admission.
- Explicit composition and explicit grid choices preserve their existing
  behavior, and the independent nonlocal grid remains independently overridable.
- A library that predates v2 retains the facade's previous Python defaults.

## Evidence

- The generated catalog contains CUDA-only and CPU-only rows; v2 tests verify
  that backend membership and exact identity are enforced while the v1 CPU-only
  restriction remains intact.
- `./build/generativeqc_named_ks_catalog_tests` passed against the source-built
  C API library.
- `PYTHONPATH=python GENERATIVEQC_LIBRARY="$PWD/build/libgenerativeqc.so" \
  python -m pytest -q tests/python/test_native_named_ks_grid_policy.py` passed
  (20 tests), including CUDA facade policy selection, refusal, compatibility,
  and explicit-composition behavior.
- The exact predecessor tree passed the focused and adjacent Python policy
  tests (35 passed, one skipped). Slurm job 2164 on an RTX 5090 compared PBE
  and r²SCAN+rVV10 RKS at standard and tight accuracy before and after the
  cutover: the four endpoint receipts (grid levels, SCF domain, energy, and
  force) were bit-identical, and each migrated endpoint invoked v2.

## Consequences

The catalog remains authoritative for named defaults on both backends without
weakening the v1 contract. The facade now has a versioned optional-query
compatibility branch, and maintainers must keep preparation metadata distinct
from CUDA runtime admission and specialization.

## Revisit when

Revisit if a future ABI provides a common backend-neutral policy query, the
catalog no longer owns these defaults, or a policy receipt is proposed to
control endpoint admission or runtime specialization.

## References

- `docs/reference/python_execution_contracts.md`
- `src/api/ks_dispersion.hpp`
- `src/methods/named_ks_catalog.cpp`
