# Shared Gaussian basis catalog

Status: implemented
Date: 2026-12-02

## Decision

Keep the curated, generated BSE snapshot in `data/basis_pack.json`. Compile it
into the native SDK/CLI, copy it unchanged into Python wheels for native-free
metadata, and render the Sphinx table from it. Store explicit aliases with that
same data instead of duplicating them in Python and C++.

## Invariants

Keep upstream decimal strings and all contractions for each selected element.
This expansion stays inside the bundled all-electron s–f domain; do not make
QZ entries fit by dropping higher-angular-momentum shells. The catalog does
not replace method/backend admission. Runtime package/native checksum matching
still covers the entire catalog including aliases. Historical DFT-MP-v1 and
CCSD(T) reference evidence binds the exact original three records and pack
metadata through the original serialization; new entries must not change that
evidence identity.

The basis record's provenance source names the installed wheel resource
`generativeqc/data/basis_pack.json`, not the source checkout layout. Native
basis records and Python snapshots must agree on that string as well as the
full pack checksum. The two exporter receipts and the shared fixture-definition
receipt approve only the exact post-move source bytes; the historical hashes
and numerical archives remain unchanged.

## Evidence

BSE 0.11 regeneration preserves all three previous records and rejects an alias
if `6-31G**` and `6-31G(d,p)` do not expand identically. Native catalog tests
compare expansion with the shared decimal source. CPU RHF tests additionally
use independent PySCF integrals and gradients; the Pople test supplies the
exact BSE decimals because PySCF's named table is rounded differently.
