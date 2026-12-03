# Decision: select exact long-range exchange on a WB97X DF response refusal

Status: implemented
Date: 2026-12-03

For FP64 spherical CUDA WB97X RKS with explicit auxiliary fitting, prepare
both radial fits with their original cutoff. If the long-range fit refuses
metric response and the full-range fit admits it, unwind the initial fitted
candidate and prepare the existing exact erf provider. J and full-range K
stay fitted. This is a response-based decision before the first SCF, shared
by energy and force requests. Allocation failure and full-range response
refusal do not select this fallback.

The exact erf provider supplies the SCF and its stationary derivative under
the same resolved Fock identity. The per-item diagnosis reports the executed
LR operator. Capacity quotes cover both candidates, which have exclusive
lifetimes. A displaced fitted replay with a long-range metric refusal
requires a freshly prepared geometry. Exact replay keeps the selected exact
operator. CUDA stack backing follows the existing Direct leases from #3509.

The Transition1x `C6H12O/rxn5941:1941` fixture places an erf metric eigenvalue
inside the existing response guard at the original relative cutoff. The
matched GPU4PySCF diagnostic changes only the long-range operator and its
derivative. It motivates the mixed route while preserving the factory's
ordinary fitted behavior for neighboring frames.

This supersedes part of the fixed radial selection in
[WB97X CUDA radial fits](2026-12-02-wb97x-cuda-radial-fits.md) and
[WB97X fitted forces](2026-12-02-wb97x-fitted-forces.md).
