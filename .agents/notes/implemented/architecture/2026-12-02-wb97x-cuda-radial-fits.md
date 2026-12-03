# CUDA WB97X RKS radial fits

The matched WB97X electronic graph uses the compiled Libxc 464 point from the
CUDA catalog. The exchange weights lower as `0.157706*K_full +
(1 - 0.157706)*K_erf(0.3)`. This uses the existing Direct and fitted range
exchange owners also used by WB97M-V.

An explicit CUDA fit prepares two radial providers against the supplied
spherical auxiliary basis. The Coulomb operator supplies J and the full-range
exchange contribution. The erf exchange provider builds its own three-center
integrals and metric. Both owners receive the public relative cutoff. The
resource inventory splits a nonzero DF budget between them and accounts for
their overlapping lifetimes. Geometry replay keeps the chosen approximation.

Through-d spherical RKS on order-3 partition grids uses the common Standard
energy history, physical orbital-gradient check and resident canonical proof.
Explicit tight controls retain the strict stopping policy. The fitted route
uses the same order-3 domain as its resource quote.

On SM90 with the point and stationary artifacts from the #3420 dependency,
five geometries from 4 to 23 atoms were evaluated on Treutler levels 3 and 5
with the same BSE spherical 6-31G(d) and explicit def2-universal-JKFIT. Three
are frozen Transition1x frames. The 4- and 23-atom cases are constructed
formaldehyde and all-trans heptane. The largest tight energy differences were
`4.67e-12 Eh` against Direct PySCF and `6.45e-11 Eh` against GPU4PySCF with the
same relative metric cutoff. The exported native provider identities confirm
exact J, full-range K and erf K in Direct mode and fits for all three terms
in DF mode. Tests also exercise the two-provider inventory and cap rejection.

In the eight-atom fixture, the stock GPU4PySCF 1.9.0 absolute threshold
selects a different erf metric rank. Its energy differs from the
relative-cutoff reference by about `4.10e-9 Eh`. Timing fixtures can share
the same retained subspace when there are no eigenvalues between the two
cutoffs.

[The WB97X LR metric-response fallback decision](2026-12-03-wb97x-lr-metric-response-fallback.md)
adds an exact LR route on initial preparation when only erf response is refused.
