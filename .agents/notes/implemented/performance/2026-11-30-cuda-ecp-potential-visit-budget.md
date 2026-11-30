# Decision: bound CUDA ECP serial potential visits

Status: implemented
Date: 2026-11-30

The residual CUDA ECP response scans the entire term list with one thread for
each center and radial layer. The generic reduction limit admits about 16.78
billion such visits per action for the two-AO, single-center fixture. That count
is a planner bound, not a measured runtime.

Cap this work separately at 9.6 million visits per action by default. Charge
every center, both incumbent grids, and the confirmation grid when it is
admitted. Leave the independent reduction, affine, index, and memory limits
unchanged. If only confirmation exceeds the limit, reserve the incumbent pair
and retain the existing fail-closed convergence gate. Internal callers can
choose a different visit budget; do not reinstate a dimension-only cutoff.

Slurm job 12791 on an RTX 5090 measured three synchronized value-plus-contraction
pairs per size after warm-up. A split-coefficient two-AO, single-center fixture
passed the independent libcint oracle at 25,000, 50,000, and 100,000 terms. Median
times were 13.29, 25.94, and 51.21 seconds for 19.2, 38.4, and 76.8 million
visits per pair. Each pair recorded 768 radial layers and no confirmation. The
default uses the smallest measured point (9.6M per action).

With the cap enabled, job 12805 passed the same 25,000-term libcint check and
17 native CUDA probe tests. The three pairs took 28.12–29.11 seconds (28.65 s
median), with the same visit and action counts and only the incumbent workspace
reserved. These are separate jobs, not a controlled performance comparison. The
cap bounds serial scan work, not total latency; in particular, it does not
guarantee a 15-second pair. The old theoretical ceiling was not timed. Revisit
with wider device/shape evidence or a parallel potential schedule. See PR #3357.
