# Decision: budget CUDA HVP nuclear pair visits independently of storage

Status: implemented
Date: 2026-11-30

The tools' final CUDA HVP accumulator used one 4,096-atom cutoff for both
its linear storage and its quadratic nuclear contraction. The dense/scatter
operations do not need to reserve nuclear work. Budget the actual device
arena at creation and the exact triangular pair count at each nuclear reset.
The reset refuses excess work before uploading inputs or changing the result.

The default of 16,777,216 pair visits per direction matches the native CUDA
KS Hessian policy. Single and batched RHF tools can request a different
explicit pair budget without relaxing byte limits or compact atom indexing.
The budget is per direction, not a bound on an entire Hessian or on the
electronic integral and response work.

On RTX 5090 under Slurm, 4,097 centers visited 8,390,656 pairs and used a
327,764-byte arena. Nuclear reset plus result download took 0.031 s and
matched the analytic two-charge HVP exactly. One less pair or one less
allocation byte refused; a one-atom reset accepted a zero-pair budget.
This is an assembly test, not a complete RHF timing or a default CI test.
