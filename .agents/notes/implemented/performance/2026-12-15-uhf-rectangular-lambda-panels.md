# FP64 panels for the opposite-spin UHF Lambda contraction

Implemented in a development candidate on 2026-12-15. Full GPU qualification is pending.

## Decision

In the packed amplitude adjoint, each occupied pair accumulates
`bar_tau += Ma^T T_y`. The input has `qblk * va` rows. Split only the
beta virtual columns of the output into groups of 32 when both virtual
dimensions reach 128 and the auxiliary block contains 128 functions.
The final panel may be short. Keep the existing single GEMM for all
other shapes, general adjoints and integral derivatives.

## Numerical and storage constraints

Opposite spins require the full rectangle. A triangular update would lose
independent entries even if the virtual counts were equal. The column-major
view evaluates `T_y^T Ma` with physical leading dimensions vb, va and vb.
Offset only T_y and bar_tau by the first column. Keep beta equal to one
and the full reduction in FP64 for each panel. Check the provider's integer
bounds before narrowing. The arena, total mathematical work and solver
stopping criteria stay unchanged.

## Evidence and limits

An L20 isolated DGEMM comparison favored 32-column panels on the selected
shapes. Short auxiliary tails gave inconsistent benefits, so they retain
the original operation. Eight CPU layout comparisons including nonzero
accumulation and tail guards agreed with dense multiplication to within
5e-15. The native test in test_f12_3530.cpp compares packed and general
amplitude adjoints for 141 by 143 virtuals with 257 auxiliaries and for
131 by 145 with a partial auxiliary block. At the usual Q tile of 128 the
first case accumulates the second full block into nonzero cotangents,
then uses the dense path for one auxiliary. With profiling enabled the
dispatch markers `uhf_lambda_rectangular_tau` and
`uhf_lambda_rectangular_tau_accumulate` distinguish first and later
panel blocks. Their zero durations carry no timing information.
A host compile cannot exercise
the GPU assertions. Check those on hardware and measure the full molecular
gradient on the same device before deployment. Reconsider the threshold
if the library changes its GEMM selection or launch overhead outweighs
the savings on the full job.
