# Decision: Recheck rejected singleton RHF DF plans against the live metric workspace

Status: implemented
Date: 2026-12-01

## Problem and decision

The source-backed RHF driver does not use the pure-J preparation owner.
Consequently the live metric retry for pure J did not cover RHF: the #3170
300-atom HF/DF input still failed on RTX 5090 during plan construction, before
its first SCF iteration. Slurm 12861 returned OOM with a resolved value
allowance of 13,825,973,192 bytes, below the portable 11,300-auxiliary-AO
metric workspace charge alone.

For a rejected automatic singleton RHF value plan, query the same provider
and use the existing dense resident/streamed planner with that workspace
quote. This keeps the occupied-exchange feasibility and fallback work
checks. Charge source metadata and DIIS as before. Explicit pair-storage
policies, multidimensional fleet buckets and the portable API retain the
original planning path. Neither the resolved value nor force-response cap
changes. Native setup rechecks the workspace bound before acquiring the
workspace with real metric operands, and a refusal stays an OOM.

## Evidence and limits

The offline shape probe used the 11,300-AO device quote of 4,097,824,856
bytes (Slurm 12779/12780), 64 MiB of simulated source metadata and the full
DIIS reservation. For the 2,400-orbital-AO, 500-occupied shape, the original
planner refused the observed cap. The quoted plan fit, retained the
500-orbital factor capability and still refused a byte below its own minimum
executable shape. This is an allocation-planning check, not a measured
device peak or evidence of faster or converged SCF. No new required CI work
is added. The complete original large-system force endpoint remains a
separate qualification gate.
