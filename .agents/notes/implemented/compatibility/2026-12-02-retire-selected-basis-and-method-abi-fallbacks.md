# Decision: Require the current basis-record and method-registry ABI

Status: implemented (pending integration and CI)
Date: 2026-12-02

## Problem

The current linked basis-record query and method-name registry already own
identity. The earlier additive migration retained absence-only Python fallbacks
for older catalogs and numeric-only libraries. Those alternatives can hide
an incompatible selected library even though native rejection is otherwise
final. Repository instructions require migration to the current interface
before the first release.

## Decision

Require the record query for installed named basis resolution and exact
bundled-snapshot authentication. CBS binds original selectors directly to its
selected native catalog, including when all catalog symbols are missing.
Require the current method-name registry for Calculator's canonical selection
and selected KS resource carrier identity. Keep the existing identity checks,
native refusal and malformed-receipt checks. Neither change deletes a public
C ABI symbol or widens a scientific domain.

Keep native-free caller input snapshots, custom records/JSON, explicit
compiler workflows, and library-free resource descriptors. Standalone
metadata-only resource estimates without a catalog adapter remain an explicit
planning boundary; they are not an execution retry. Test doubles that exercise
the selected ABI now publish current record receipts with borrowed byte
storage. Historical source provenance and scientific resource fallbacks remain
unchanged.

## Rejected alternatives

- Keep absence-only compatibility in installed execution: this preserves
  separate identity authority and hides incompatible native products.
- Remove portable metadata altogether: breaks legitimate offline, explicit
  custom and independent-reference workflows.
- Delete other versioned native ABIs based on symbol names: may remove
  supported telemetry, resource or scientific fallbacks. Audit each separately.

## Evidence

Current record transport and identity were qualified in the merged native
basis record and registry changes. This change updates executable refusal,
offline boundary and facade-double tests in
`tests/python/test_native_basis_builtin.py`,
`tests/python/test_native_basis_catalog.py`,
`tests/python/test_selected_native_method_capabilities.py`,
`tests/python/test_native_ks_resource_method_id.py` and
`tests/python/test_ccsdt_cbs.py`.
Local source build is unavailable (GitHub DNS unavailable in the execution
environment); full source-matched CPU CI remains required. No CUDA numerical
kernel is changed, and no new device measurement is claimed.

## Revisit when

Only if a supported native product is deliberately versioned with a documented
older ABI contract, or a new explicit metadata-only planning boundary is
needed. R6.6's remaining provider/controller-specific candidates are tracked
in #2227; fitted preliminary ownership is coordinated with R2.2/R2.5.

## References

- #2227, R6.6.
- [Native basis record transport](../architecture/2026-12-01-native-basis-record-transport.md).
- [Native KS resource method identity](2026-11-29-native-ks-resource-method-id.md).
- [Calculator native method name resolution](2026-11-29-calculator-native-method-name-resolution.md).

Agent: ChatGPT
Model: GPT-6.2
