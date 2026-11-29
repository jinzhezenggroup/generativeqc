# Decision: Admit native saddle work by checked storage

Status: implemented
Date: 2026-11-30

The 300-Cartesian-coordinate ceiling rejected 101-atom systems even when the
caller supplied adequate native, output and host budgets. Raising the ceiling
would make the same failure recur at a different geometry size.

Keep the limits that represent real constraints: an optional caller-selected
coordinate ceiling, the existing 100-attempt policy, and each owner's byte
budget. Size the dense corrector and native harmonic panels with checked
arithmetic. The native ABI rejects overflow before inspecting array contents or
calling the derivatives; the CLI must check admission before allocating its
dense result panels or preparing the electronic model. Python uses a Hessian
lower bound to reject impossible requests before allocating its own output;
the C ABI remains authoritative for the full corrector reservation.

Local qualification on a 101-atom (303-coordinate) analytic quadratic used
12,161,888 corrector bytes and 11,829,120 native harmonic bytes. The harmonic
eigenvalues agreed with the constructed spectrum to 8.22e-15 maximum absolute
error. An explicit 300-coordinate limit, insufficient bytes, and overflow
were refused before derivative work. This demonstrates admission and numerical
parity, not the cost of 303-coordinate electronic Hessian calculations. The
large case stays out of required CI.
