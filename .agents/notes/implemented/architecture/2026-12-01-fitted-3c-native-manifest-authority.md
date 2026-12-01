# Decision: Use the native composite manifest for fitted r2SCAN-3c force admission

Status: implemented
Date: 2026-12-01

Fitted force capability used to reconstruct the canonical r2SCAN-3c MethodIR
after native discovery, even for an already bound catalog name. Query the
selected backend's bound native catalog record and compare both its semantic
identity and its full provenance digest. The fitted check deliberately keeps
the canonical manifest requirement: the lighter electronic-graph comparison
used for stationary admission does not attest the composite's provenance.

A present manifest protocol is authoritative, including misses. Libraries
without that protocol retain the previous complete manifest comparison rather
than treating a legacy semantic digest as equivalent. The fitted electronic
force predicate, defining basis, ECP/precision guards, resource plan and
D4/gCP publication remain separate and unchanged.

Regression gates cover the linked CPU/CUDA catalog for both spins, same-science
but different provenance, an authoritative miss, and public cold/warm/moved CPU
energy and forces with the resolver forbidden during named construction.
