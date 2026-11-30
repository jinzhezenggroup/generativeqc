# Decision: Reuse the fitted Coulomb owner's immutable source audit

Status: implemented
Date: 2026-11-30

Full-rank RKS Coulomb actions borrow the same immutable raw three-center
source that the owner authenticates and audits for symmetry and finiteness
at preparation. Separate generated maps scanned that entire source again
on every direction. This duplicate pass consumes 79,691,776 visits at
256 AOs and 1216 auxiliaries.

The affine schedule accepts a per-map list of authenticated inputs and uses
the same list for emitted checks and its work quote. Only the exact full-rank
restricted Coulomb action maps reuse the audit. Preparation, pointer and
stream checks, fresh direction input audits, intermediate checks, and final
finite/symmetry status and publication gates all retain their contracts.
