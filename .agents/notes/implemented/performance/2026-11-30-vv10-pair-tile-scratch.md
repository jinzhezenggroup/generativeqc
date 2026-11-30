# Decision: Size VV10 response pair tiles from reusable scratch

Status: implemented
Date: 2026-11-30

## Problem
Fixed and moving VV10 grids rejected pair tiles wider than 256, even with
sufficient reserved bytes. The ordered active-pair count and the buffer for
one tile are separate limits; a wider tile need not authorize more pairs.

## Decision
Alias the transient pair tile with affine-map scratch. The pair reduce drains
the tile before a later map reuses the same storage on the authenticated
stream, including graph replay. The automatic width fits within the sum of the
old pair and map reservations, and is limited by the grid and the independent
pair-work budget. The old 256-point width is only the sizing seed, not a limit.
Nonzero explicit widths remain subject to grid and checked workspace sizing.

## Evidence
On RTX 5090 (Slurm 12724), a 1,061-point fixture visited the same 1,123,600
pairs per accepted action with the old width, automatic sizing, and an
explicit width of 511. Fixed/moving numeric outputs agreed and the automatic
moving arena decreased from 7,591,968 to 7,568,592 bytes. The existing host
contract and 40 native-grid cases (including VV10 and rVV10) passed without
new CI cases.

Full FP64 Direct WB97M-V Hessians for a water monomer and dimer (Slurm 12726,
12727) retained identical pair counts and agreed within 1.3e-14 Ha/Bohr²
between arms and 3e-7 Ha/Bohr² in independent PySCF projected curvature.
Completed endpoint profiles did not change launch counts. Report performance
separately from admission; a larger eligible width does not necessarily
change the number of tiles at a particular active-point count.
