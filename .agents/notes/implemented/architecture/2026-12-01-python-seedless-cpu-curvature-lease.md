# Decision: Lease CPU seedless semilocal curvature with its primal

Status: implemented
Date: 2026-12-01

## Decision

An ordinary linked Direct FP64 LDA, PBE or PBE-D3(BJ) RKS Hessian or HVP with an explicit
host cap and no preliminary guess now uses the native prepared host owner
already used by the CLI. A frontend staging charge remains outside the lease
and is subtracted before native admission. The prepared batch closes before
the short-lived metadata handle. The named PBE-D3(BJ) prepared owner retains
its correction alongside the primal and derivative workspace; there is no
second frontend correction owner on this path.

This does not change the default seed, enable the lease for approximate or
incremental providers, or require it for a budget with no host limit. Existing
modeled initial-guess and other correction paths remain separate.

## Evidence

Public tests verify a live lease, exact and byte-short envelopes and agreement
with independent PySCF reconverged gradients. Twelve balanced endpoint pairs
per method and property on the frozen `c204317c` native product kept eight
primal Fock builds and one (HVP) or six (Hessian) response solves; the median
ratios ranged from 1.004 to 1.025. PBE-D3(BJ) exact and byte-short caps passed
with a live lease; independently reconverged PySCF and s-dftd3 moving gradients
passed. Twelve paired PBE-D3(BJ) endpoints per property retained identical
values, Fock builds and D3 work (3/18 pair visits for HVP/Hessian) with medians
1.03235/1.00710. This is not an RSS claim.

## References

#2227, #933; `docs/maintainer/resource_planning.md`.
