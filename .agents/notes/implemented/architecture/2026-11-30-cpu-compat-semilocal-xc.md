# Decision: Reuse the prepared CPU semilocal geometry pullback

Status: implemented
Date: 2026-11-30

The complete compatibility force previously brought AO jets and point coefficients
through Python even though the prepared CPU force already owned their analytic
pullback. For #2227 the live compatibility snapshot now calls that same native
contraction, with the exact prepared point evaluator, density and moving grid.

The compatibility contract still publishes three separate terms: AO-center
motion, translation of the owner grid point, and the Becke partition tangent.
An AO on the owner atom contributes to both of the first two blocks even though
the terms cancel in a combined gradient. The existing combined endpoint keeps
its per-term cancellation and accumulation order. The split endpoint borrows the
snapshot arrays and uses an AO tile, a scalar energy seed per grid point, and one
native partition sweep. Its planned numeric stage reserves the maximum of the
native or legacy traversal, not both; the native execution checks the same
shape-derived bound before allocating. The native capability covers only the
registered curated pullbacks and the live compiled SCF point program. A missing
entry or unsupported native family keeps the bounded traversal; stale tokens,
short buffers and exhausted leases do not fall back or partially publish.

Qualification: `test_cpu_native_semilocal_compat_gradient.py` compares the three
sources separately against the compatibility traversal, forbids that traversal
on the native path, and checks a fresh, reconverged finite-difference energy for
each method/spin case. It also tests publication at the lease boundary and
after invalidation by SCF replay.
