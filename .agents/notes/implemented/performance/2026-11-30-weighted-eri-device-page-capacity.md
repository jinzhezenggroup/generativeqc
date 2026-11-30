# Decision: size Weighted ERI device pages by available capacity

Status: implemented
Date: 2026-11-30

The Weighted ERI device consumer used an independent 65,536-record page even
when the caller's stage budget could hold a coarser host partition. It now
reserves the result first, bounds the input page by the existing lease and the
target's one-thread-per-block launch capacity, and shrinks the page only on a
device allocation refusal. The fixed output and all record contributions still
belong to the same invocation; no CPU evaluation or relaxed screening is used.
Host allocation/bookkeeping failures and other CUDA errors remain terminal.

Slurm 12802 (RTX 5090) compared two replacement-object builds with the same
capacity-based host partition from #3365 and a 128 MiB stage lease. For 83,521
records per quartet, shell uploads went from 2 to 1 and complete two-center
weighted ERI uploads from 32 to 16; result readbacks remained 1 and 16. A
forced refusal of the full input page retained numerical agreement after
shrinking. Errors against PySCF were below 1.4e-15 for both endpoints. Seven
existing weighted ERI GPU tests passed. Warm complete medians were 25.10 vs.
25.15 ms (shell) and 342.03 vs. 343.98 ms (molecule); the lower upload count
did not yield a timing gain on this fixture. The original host partition
generally cannot reach the device boundary; #3365 addresses that separate
layer. No default CI work was added.
