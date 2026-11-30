# Decision: Lease the moving-grid XC Jacobian from the Hessian arena

Status: implemented
Date: 2026-11-30

## Problem

The moving-grid Hessian reevaluated the semilocal XC point program whenever
its complete cached Jacobian exceeded a 16 MiB sub-limit, independently of the
grid arena and the remaining device lease. This is a different cache from the
one used by the fixed-geometry induced Fock.

## Decision

Plan the ordinary moving grid and one-electron schedule before considering the
Jacobian. Keep the lighter Becke activity mask ahead of it in the grid layout.
Quote the enlarged grid against both the shared grid limit and the remaining
aligned Hessian arena; charge the exact expansion only after allocation.
If it does not fit or the larger CUDA allocation runs out of device memory,
use the ordinary arena with the same replay policy. Do not mask unrelated
CUDA failures or host ledger allocation failures. The original work limits
and checked point-row fallback still apply.

## Evidence

The 4-He, 8-AO, 92,160-point r²SCAN/DF fixture quotes a 22,855,688-byte
Jacobian. At one byte under the exact grid requirement the original plan is
retained. A separate wide-grid quote preserves the 589,824-byte activity mask
when both optional consumers cannot fit. Three matched RTX 5090 samples
(Slurm 12646) completed all 12 Hessian columns, 24 nuclear grid directions and
144 mixed contractions per request. Median endpoints were 4.046 and 4.035 s;
the fixture establishes admission, not a general speedup. Maximum raw A/B
Hessian error was 2.95e-15 Ha/Bohr²; independent PySCF energy finite differences
agreed with the directional curvature within 4.91e-9 Ha/Bohr². An injected
device OOM on only the expanded arena (Slurm 12645) retained the ordinary
device receipt and exactly reproduced the baseline Hessian. Seven existing
CUDA grid tests passed (Slurm 12647); no case or job was added to CI.
