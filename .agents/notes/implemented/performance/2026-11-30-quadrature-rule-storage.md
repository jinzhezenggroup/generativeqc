# Decision: Size CUDA quadrature tables by the selected rules

Status: implemented
Date: 2026-11-30

The same Legendre rule builder serves radial and polar axes, but the CUDA
tensor path reserved fixed aggregate angular tables. A pruned grid had to
stay below half the unpruned angular orders even when its entire grid fit
the application's memory budget. Writing each rule before checking its
aggregate capacity also made increasing only the public limits unsafe.

Count the distinct angular shapes and their offsets first, then size the
rule tables from those counts. Keep the fixed band descriptor: the three
possible angular levels have at most five contiguous bands, independent of
axis order. The order-512 Legendre bound and the public `uint32_t` azimuth
field still apply. Coordinates, measures, ownership, and point order are
unchanged. The Treutler/Lebedev owner does not allocate unused tensor rules.

The existing shape-only device quote already covers both grid families:
it allows four raw doubles per molecular point plus a fixed reserve.
For an angular shape `(p, z)`, two radial
inputs and the shared angular arrays need `2 + 5*p + 3*z <= 4*p*z + 4`
doubles. Charge that to the first shell using the shape. The other shells
each need only two input doubles; the radial output bound is unchanged.
With at most three distinct shapes the excess is at most 12 doubles.

The existing CUDA parity executable accepts
`GENERATIVEQC_LARGE_CAPACITY_TESTS=1` to exercise wide polar and azimuth
orders, including aggregate tables beyond the previous allocations. It
checks CPU/CUDA points, atomic measures, partitioned weights, raw response,
peak device lease and cleanup. Default CI does not run the extra grids.
