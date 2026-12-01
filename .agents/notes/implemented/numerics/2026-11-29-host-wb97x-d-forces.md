# Decision: Original ωB97X-D correction on the host

Status: implemented
Date: 2026-11-29

Libxc 471 is only the electronic part of the named method. The native named
graph also binds the Chai–Head-Gordon radial damping (PCCP 10, 6615–6620,
DOI 10.1039/B810189B) and Grimme's D2 element constants. The pair owner uses
the Psi4 CHG conventions, including the 1.1 radius scale, geometric C6 mixing
and no upper distance cutoff. Its source element table ends at Xe; we reject
unsupported elements instead of inventing parameters.

The analytic pair gradient is additive to the stationary electronic gradient,
with no finite-difference fallback. The SDK exposes a CHG-specific correction
receipt rather than misidentifying it as D3. RKS and UKS LiH/LiH+ were checked
against PySCF/Libxc and an independent Psi4-convention pair transcription,
plus reconverged central differences as an independent force check.

The native named-graph receipt carries a typed `chg` primitive. This lets the
SDK authenticate the same semantic and manifest identities as native discovery
without rediscovering the recipe or treating the CHG table as a D4 record.
