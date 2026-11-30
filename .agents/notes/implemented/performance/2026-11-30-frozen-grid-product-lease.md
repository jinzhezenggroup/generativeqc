# Decision: lease frozen wide-grid AO products after the other response maps

Status: implemented
Date: 2026-11-30

## Problem

The outer dense Hessian owner stopped optional density–AO retention at
768 MiB, the product of the earlier 256-AO and 98,304-point limits for four
FP64 panels. Wider valid shapes could fit their local grid workspace and the
aggregate device budget but still had to recompute the products and build
their frozen AO adjoint using the uncached schedule.

## Decision and invariants

Let the grid decide from the four actual panel sizes, its local lease and the
remaining aggregate device budget. Consider retention only after the other
response maps; a larger frozen grid must not take memory from projected CPKS,
retained DF or Becke-weight work. Count only successful allocations. A budget
or allocation refusal keeps the original uncached GPU response, not a host
path or an approximation. Index, arena and semantic-work checks are unchanged.

Do not make this boundary a required CI endpoint. The existing native CUDA
grid probe checks the product budget at exactly enough space and one byte
short, and the existing host Hessian test covers aggregate ownership.

## Evidence and limitation

With the wide-point admission from #3288, a manual 176-AO, 147,200-point
PBE probe on RTX 5090 (Slurm 12603) retained 829,030,400 bytes. Neither
the old 768-MiB lease nor an allowance one byte short retained the panels.
The two existing PBE/r2SCAN moving-grid oracle tests also passed against
the same CUDA grid object. The wide molecular trial stopped in its SCF,
so these results qualify product admission, not an end-to-end Hessian
speedup. The independent grid work and workspace bounds still apply.
