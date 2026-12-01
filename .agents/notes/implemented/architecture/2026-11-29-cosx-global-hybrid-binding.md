# Decision: Bind COSX to the full-range hybrid composition

Status: implemented
Date: 2026-11-29

The [initial COSX adapter](2026-11-29-public-cosx-provider.md) qualified PBE0
first. COSX approximates the full-range K matrix, not the functional's
semilocal XC. Share the full-range hybrid composition check already used for
exact/DF K; derive both the spin-resolved K coefficient and the XC scale checks
from that metadata. The host driver and stationary derivative bind the same
prepared XC family; the final-state check authenticates the composition and
the separate public RI-J/COSX grid and thresholds together.

PBE0 and B3LYP have qualified host values and moving-grid XC derivatives for
both spin modes. A global fraction in metadata does not by itself authorize
another recipe: it also needs the host XC bindings and complete endpoint
qualification. Range-separated K is a different operator and is not admitted.
The provider remains opt-in and its version, grid and defaults are unchanged.

Qualification checks energy and the commutator against independent XC/J/K
assembly, analytic forces against cold displaced energies from the same COSX
model, and fixed/moved warm replay. B3LYP public replay also covers an
asymmetric p-shell molecule with both spin densities occupied.
