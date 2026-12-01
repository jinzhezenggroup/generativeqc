# Decision: Size weighted ERI bridge batches by stage budget

Status: implemented
Date: 2026-11-30

The dense molecular and one-shell CUDA external-weight ERI derivative bridges
forced a new synchronous consumer call after every 4,096 primitive records,
even when the caller's stage budget could hold the entire quartet. This repeats
stream setup, result initialization and readback without reducing primitive work.

Share a one-result staging owner between the bridges. Keep the small initial
reservation, but grow geometrically on emission until the byte budget is full.
Do not reserve an entire caller lease for sparse or zero weights. If host growth
fails after the initial allocation, drain and reuse the buffer already owned.
Subtract retained producer capacity from the consumer budget. The stage plan
includes both record copies and both result copies; during host growth there is
no live device record buffer and the old and new host copies fit the same bound.
Keep separate center slots, shell-local result scatters, atomic endpoint
publication and the consumer's independent device upload paging unchanged.

An offline RTX 5090 check (Slurm 12734, CUDA driver 580.95.05) used two He atoms
at `(0, 0, 0)` and `(0.63, 0.24, 2.8)` Bohr, each with one 12-primitive s shell
(geomspace exponents 0.13–7.5, linspace coefficients 0.035–0.2). The shell
quartet `(0, 1, 0, 1)` and a dense `[2]^4` cotangent (NumPy default RNG seed
3170, uniform -0.75 to 0.75) kept 20,736 and 331,776 records, respectively.
Uploads and result readbacks fell from 6 to 1 and from 96 to 16. Independent
PySCF `int2e_ip1_cart` slot permutations and atomic scatter matched both arms
within `4.2e-16 Ha/Bohr` (gate `2e-10`). At 512 KiB, both arms retained the same
small-budget streaming; a 128-byte budget rejected and zero weights never
uploaded. Six untraced warm samples per arm had median shell endpoint times
4.74 → 4.47 ms and dense molecular endpoint times 72.40 → 57.89 ms. The shell
timings were noisier, so the reliable improvement there is fewer synchronizations.
The offline workload does not add tests or jobs to default CI.
