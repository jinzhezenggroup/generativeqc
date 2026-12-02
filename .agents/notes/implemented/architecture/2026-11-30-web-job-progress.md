# Decision: Report browser calculation stages from the WASM job

Status: implemented
Date: 2026-11-30

A synchronous WASM call occupies the calculation Worker, so a polling timer in
that Worker cannot report progress. The web bridge scopes a lightweight native
receiver to each job and posts messages directly from the actual preparation,
SCF, analytic-force and geometry-evaluation boundaries. Native builds compile
the notification away. Completion and error messages remain authoritative;
the main page ignores messages for stale jobs and owns the elapsed-time clock.

SCF iterations and line-search evaluations are work observations, not estimates
of remaining time. The indicator is deliberately indeterminate, including
during a long first iteration. See `examples/web/browser-smoke.mjs` for live
benzene iteration reporting and the single-point analytic-force transition.
