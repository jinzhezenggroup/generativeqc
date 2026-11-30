# Decision: Admit experimental Integral AD by storage and work

Status: implemented
Date: 2026-11-29

## Problem

The experimental frontend, native stationary owner, external Fock plan and
explicit CUDA backend duplicated a 256-atom/AO admission policy. Direct CPU
storage does not retain a quartic ERI tensor, so the same AO cutoff did not
represent either backend's actual resource envelope.

## Decision

Keep the existing default budgets, but admit shapes based on checked numeric
storage, native index ranges, generation work and primitive work. Do not form
a dense ERI extent in the native streamed owner. Dense CUDA still reserves
the solver and all explicit arrays, and CPU direct still charges ordered
quartic work. This is not a promotion or an endpoint speedup.

## Evidence

The 258-atom/AO regression generates a direct owner only with explicit work
headroom and rejects the dense view before allocation. A separate qualification
of the rebuilt stationary owner used a diagonal 258-AO independent-electron
operator and an analytic zero-ERI callback; its exact native energy was
-258 Ha. This checks admission and publication, not execution of a 258-AO
Gaussian ERI sweep. Small molecular derivative oracles remain in the test suite.
