# Role-Aware Native Catalog and Template Expansion for Source-Only DF Auxiliary Bases (R5.3)

- **Date:** 2026-12-02
- **Status:** Implemented
- **Tracking:** Refs #2227 R5.3

## Context

Previously, `Calculator._create_native_system` bypassed both native built-in
catalog expansion (`generativeqc_system_create_builtin_basis_v1`) and native
template expansion (`generativeqc_system_create_basis_template_v1`) whenever
constructing a source-only DF auxiliary handle (`correlation_df` / `full_df`,
`ks_df`, `scf_df`). Python expanded atom-local shells and primitives via
`_shells_for_atoms`, flattened them into `ShellDescriptor` / `PrimitiveDescriptor`
arrays, and submitted them to `generativeqc_{correlation,ks,scf}_auxiliary_system_create_v1`.

## Decision

1. **Role-Aware Native Auxiliary Constructors:**
   - Added `GENERATIVEQC_AUXILIARY_ROLE_CORRELATION = 1`,
     `GENERATIVEQC_AUXILIARY_ROLE_KS = 2`, and `GENERATIVEQC_AUXILIARY_ROLE_SCF = 3`
     in `include/generativeqc/generativeqc.h` and shared internal dispatcher
     `src/api/auxiliary_system_internal.hpp`.
   - Added `generativeqc_system_create_builtin_auxiliary_v1` in
     `src/api/c_api_basis_builtin.cpp` (expanding the bundled AOT catalog with
     checksum and `maximum_expansion_bytes` verification, then invoking the
     role-specific normalization owner).
   - Added `generativeqc_system_create_basis_template_auxiliary_v1` in
     `src/api/c_api_basis_catalog.cpp` (expanding general contractions from
     `BasisSet` templates, rejecting ECP terms on source-only DF auxiliary
     handles, and invoking the role-specific normalization owner).
2. **Python Wiring (`_native.py`, `_basis_builtin.py`, `calculator.py`):**
   - Routed built-in catalog auxiliary bases and custom `BasisSet` auxiliary
     templates directly to the role-aware native constructors without expanding
     shells or primitives in Python.
   - Preserved distinct source-only handle roles (handles remain forbidden as
     orbital bases or across incompatible roles) and retained the raw
     descriptor path only for caller-supplied raw `Sequence[Shell]` descriptors
     and older libraries lacking the new symbols.

## Verification

- `test_native_basis_builtin.py` (all 3 auxiliary roles on `cc-pvtz-ri` `l=4`,
  invalid-role refusal, fitted calculator forbidding `_shells_for_atoms`),
  `test_native_basis_template.py` (custom `BasisSet` auxiliary forbidding
  `_shells_for_atoms`, invalid-role and ECP-auxiliary rejection),
  `test_df_mp2_native.py` (`test_correlation_auxiliary_g_handles_are_source_only`),
  and `test_native_api_contracts.py` (`50 passed`).
