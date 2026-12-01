# Decision: Price the two grids of a composite CUDA force independently

Status: implemented
Date: 2026-11-30

The split-grid force used the same four-million-point cutoff for both grid
owners. This couples a semilocal tile stream to the dense VV10 pair domain,
even though the semilocal points never enter that pair sweep.

The combined capacity planner still charges both grids and both geometry
arenas simultaneously; the same complete semilocal tiles must be consumed.
The VV10 owner still queries native capacity and retains the previous worst-case
ordered dense pair domain, including the diagonal. Do not remove that bound
based on memory alone: the resident allocation is not a bound on quadratic
pair work or elapsed time, and optional pair reuse is not guaranteed. When
grids are shared, the pair budget still limits the shared grid. On a geometry
cache hit, report the nonlocal pair domain rather than the semilocal extent.

The existing planner-adoption regression represents 4,000,001 semilocal points
with a count-only stand-in and verifies that the resident split-grid path passes
the complete count into its planner while rejecting that same size on the VV10
grid before acquiring another owner. It adds no production launches to CI.
