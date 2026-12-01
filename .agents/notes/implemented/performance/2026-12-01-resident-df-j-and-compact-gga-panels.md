# Restricted Coulomb preparation and compact GGA panels

Status: implemented

## Work and selection

The H100 trace for rMD17 PBE/def2-SVP recorded 35,730,900 ordered three-center
values for aspirin (222 AOs and 725 auxiliaries) and 48,170,736 for azobenzene
(246 AOs and 796 auxiliaries). Generating these took 0.55 and 0.70 seconds on
individual geometries. Both endpoints requested only Coulomb contraction.
Raw packed values use AO-pair symmetry and, for a full-rank accepted metric,
allow whitening to be replaced by the existing vector solve. The rank-zero
restricted owner now considers that representation from 128 MiB of dense
values. Positive budgets still go through the resident capacity check.

The SCF exchange-correlation integration visited 747,034 and 835,364 grid
points respectively. Doubling the tile width halves the number of AO panel
submissions per SCF grid evaluation. The strict fitted pure GGA schedule considers
2048 SCF points on full-rate FP64 devices when the grid has at least 524288
points and four AO jets fit a 16 MiB panel. The force owner keeps its own
1024-point schedule. Explicit controls and resource promises retain priority.

The selected AOs are a function of the current basis, geometry and quadrature.
The strict fitted GGA owner can retain those FP64 panels across SCF densities
when its complete map fits 6 GiB and one eighth of observed free device memory.
Only the AO input is retained. Each density, potential and quadrature reduction
still runs. A new geometry constructs its own panels. The cold preparation,
validation fence and retained bytes are charged to the XC owner.

## Endpoint evidence

On the first four fixed tuning geometries per molecule, the original H100
schedule took 2.977 and 3.283 seconds per steady label. Packed storage alone
took 2.450 and 2.603 seconds. With 2048 SCF points and 1024 force points,
the same geometries took 2.306 and 2.444 seconds. All finished the four
quality gates with identical iteration counts. Each steady mean excludes
the first cold geometry according to the original stream protocol.
