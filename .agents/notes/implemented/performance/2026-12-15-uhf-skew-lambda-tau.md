# Compute one triangle of the large same-spin Lambda tau pullback

Status: implemented
Date: 2026-12-15

The baseline solver spent 2,889.13 seconds across 214 amplitude VJPs in the same-card
CH₂O₃ focal-force comparison. The earlier singles fold removed lower-rank
contractions. The auxiliary ladder still applies two cubic virtual
contractions to each same-spin occupied pair.

The packed Lambda seed `Y` is skew in its virtual indices. With dressed
factors `M`, the virtual ladder adjoint `Mᵀ Y M` is also skew. For a same-spin
block with at least 128 virtuals, compute the upper triangle in 32-column
panels using FP64 GEMMs. Each panel includes its diagonal block and excludes
rows below the block. The occupied term `Bovᵀ (-t1 Y t1ᵀ) Bov` is also skew.
Accumulate it with the existing GEMM and reconstruct the lower triangle of
their sum before applying the common tau pullback.

The 32-column panel was fastest for six of seven L20 FP64 microbenchmarks
against the dense GEMM, including virtual dimensions 143, 249, 279 and 281.
At 279 and 281 with 128 auxiliary functions per tile, the median speedups
were 2.00× and 1.96× for this contraction alone. A 64-column panel won on
the short four-function tail at 281. The dispatch threshold remains 128
virtuals to avoid launch overhead on unmeasured small shapes.

The panels reduce the number of cubic contraction summands without adding
scratch. The test compares all five amplitude adjoints with the general FP64
pullback, uses unequal virtual dimensions and a partial auxiliary tile, and
checks that the work reduction exceeds the earlier singles fold. The
triangular contraction uses the previously qualified packed Lambda dispatch
and leaves parameter VJPs and smaller virtual blocks on the existing path.
The profiler records one `uhf_lambda_skew_tau` call per optimized spin block.
Complete-endpoint timing and the heavy force gates remain necessary to
qualify the CUDA scheduling and the altered order of FP64 summation.

See [the packed Lambda seed decision](2026-12-14-uhf-packed-lambda.md).
