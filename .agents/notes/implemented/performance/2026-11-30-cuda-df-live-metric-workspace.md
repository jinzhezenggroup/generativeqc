# Decision: Recheck rejected pure-J plans against the CUDA metric workspace query

Status: implemented
Date: 2026-11-30

## Problem and decision

The DF planner uses a fixed-floor quadratic allowance for a portable
shape-only quote. This is a safe default, but it can reject a streamed
CUDA plan well before its actual metric eigensolver allocation would
exhaust the selected device. For a rejected automatic pure-J plan, query
the selected provider without allocating numeric input, then replan the
bounded stream using the original value budget and original response
reservation. Do not reduce the portable allowance, override an explicit
pair storage request, or change the host workspace gate. If the early
provider cannot quote the workspace, preserve the conservative rejection.
Setup queries again with the live matrix and spectrum and cannot allocate
more device workspace than the accepted planner quote.

## Evidence

On CUDA 12.9.1 and RTX 5090 (Slurm 12779/12780), the 11,300-AO FP64 metric
quote is 4,097,824,856 device bytes, versus 16,345,368,576 bytes charged by
the shape-only planner. The provider returned identical byte counts with
and without the matrix/spectrum pointers. On other providers the early
query is optional, and the live setup budget is still checked.

The frozen #3170 300-atom PBE DF case with 2,400 orbital AOs and a 24 GiB
explicit budget previously failed before SCF. Matched replacement objects
on RTX 5090 (12783) pass preparation and converge the energy endpoint in
18 SCF iterations (135 seconds in the traced run). The 5090 force
endpoint still exceeded a 420-second test limit (12784). Neither result
qualifies the original H100 failure matrix.

At 24 atoms, the original plan refused 128 MiB. The retry ran the full
energy and force endpoint within that cap, matched the 768 MiB baseline's
16 SCF iterations, and differed by `1.2e-13 Ha` and `5.9e-12 Ha/bohr` at
most (12784). A central difference on the high-budget energy matches the
first-coordinate force within `2.24e-8 Ha/bohr` (12785, acceptance `1e-6`).
These checks run offline, outside required CI.
