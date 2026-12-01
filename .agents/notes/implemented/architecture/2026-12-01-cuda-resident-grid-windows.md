# Decision: submit dense resident CUDA geometry windows from native code

Status: implemented
Date: 2026-12-01

The compatibility path already admits finite molecular-grid windows. Submit
each dense FP64 device window to the native stationary runtime instead of
borrowing an AO-feature task through Python for every tile. The compiler still
plans the same tile shapes and drains; the native loop uses the same producer
generation, density proof, geometry operator, and stream. Native function
pointers borrow the existing grid owner rather than linking a second grid
binary into generated stationary kernels. The wrapper holds the grid lock and
does not expose a task view across native calls.

Profiled, indexed, explicit FP32 and nonresident paths keep their existing
execution. A missing entry point declines before submission; a published
window failure propagates and cannot be retried per tile. No scientific work,
capacity cap, or optional indexed-map policy changes.
