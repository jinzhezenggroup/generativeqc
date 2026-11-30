# Decision: Size the default Hückel allowance from the molecular topology

Status: implemented
Date: 2026-11-29

## Problem

In #3170, a cold HF calculation on 240 atoms could not use the chosen Hückel
seed because its checked numeric requirement exceeded the generic 256 MiB
guess limit. That cap did not represent a device limit, a whole-endpoint budget
or a limit of the Hückel provider.

## Decision

Resolve an unspecified Hückel cap from the existing checked native peak bound.
Use the same bound for native admission, compact CPU plans and the CUDA/DF host
reservation. Only an explicitly smaller local cap returns `budget_skipped`.
Keep the existing atomic work limits, strict density validation, warm bypass,
target retry and allocation failure contract. A finite whole-endpoint budget
must still fit the target plus the admitted seed and serialized workspace.

Do not substitute a larger fixed cap or make the solver's payload unaccounted.
The lifetime analysis in [the previous Hückel bound decision](2026-10-21-huckel-lifetime-bound.md)
still defines the inventory. This decision supersedes its recommendation to keep
the generic cap for Hückel; the cap remains the default for other providers.
