# Decision: Admit ragged CUDA XC groups by launch and arena capacity

Status: implemented
Date: 2026-11-30

Ragged XC used a 1,024-active-AO ceiling inherited from its qualification
range. The prepared kernels already tile over the actual map, including
cross-block terms and ordered scatter. An oversized map therefore need not
disable grouped contractions when the existing arena and CUDA launch fit.

Use the same compiler-selected tile size to price the triangular grid.x
domain. Keep the byte cap on the simultaneous AO, work, local potential,
feature and descriptor storage, and the existing shrink/replay fallback. Keep
the explicit non-ragged control restricted to its original 32–128-AO domain.
The emitted device arithmetic and tile/addition order are unchanged.

The existing native RKS/UKS regression already visits 1,025 AOs with overlapping
maps and changed-density replay. It now requires grouped execution for that
case and compares the complete energy and potential to the one-tile executor
bitwise. The existing small-domain tests retain independent bilinear oracles.
The host planner probe reuses its existing compile/run step to check the larger
matrix accounting and rejection of an unrepresentable launch. No new default
CI case or compilation target is required.

On an RTX 5090, the existing native ragged suite passed. A matched 1,075-AO
fitted PBE energy/force pair executed 16 Fock/XC builds each; compact groups
changed from 0 to 12 with the same 128 MiB allowance. Endpoint times were
8.28 s and 8.12 s, below what one pair can establish as a speedup. Energy and
max force differed by 1.36e-12 Eh and 1.65e-13 Eh/Bohr respectively.
