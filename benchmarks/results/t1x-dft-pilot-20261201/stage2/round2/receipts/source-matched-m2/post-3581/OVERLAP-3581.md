# The post-#3581 source-matched comparison

Master moved from `670cc909b` to `2d8e0b596` while the original
untimed qualification was in progress. That qualification returned
42 of 42 pairs within the frozen caps and was archived before any
timing. For the 16 reachable fitted control-levels, the spectral and
erf derivative widths already match B′ on #3583. Each grid used 376
columns once and 512 columns seven times. The 26 exact controls do
not have an admitted fitted erf response. The original B′ comparison
therefore needs no separate timing or PR.

The fresh C′ head is `69798d3c0` and its tree is `89c04203f`. A
clean merge simulation produced that same tree. The binary diff of C′
against its own parent is byte-identical before and after the rebase.
The refreshed M2 and C2 source locks are included. The existing
decision rule and the control inventory are unchanged.

#3581 adds a split factor to the generated FP64 tiled-potential
fallback and changes both compensated XC totals launches in
`src/dft/cuda_xc_kernels.cuh` from one warp to three 256-thread
blocks. The latter is under the strict-FP64 totals guard, irrespective
of the indexed Vxc provider. The H100 diagnostic uses Nsight CUDA
launch dimensions on one fitted and one exact geometry at each level
and on both refreshed builds. The 42-pair qualification separately
covers per-case provider, tile, response, resident AO and DIIS
selection. No endpoint timing is taken on the pre-#3581 build.

Both refreshed builds finished and passed their AOT audits. The
snapshot readbacks record the exact revision, library SHA-256 and
native fingerprint. The qualifier's immediate fetch again returned
`2d8e0b596`. The refreshed 42-pair qualification and the separate
CUDA launch diagnostic run serially on NB3. The CUDA ownership
inventory reports no scientific CUDA delta and two net native
runtime lines across 472 inventoried files.

Nsight confirmed the three-channel, 256-thread compensated totals in
all eight profiled calls. The master also launched the split-K tiled
potential for both routes. C2's exact route used that same split-K
path, and its indexed fitted route launched no split-K potential.
The staged DIIS Gram kernel ran in every profile. These observations
show that #3581 changes the actual control execution on H100. The
[launch census](trace-3581/LAUNCHES.tsv) is untimed evidence.

The refreshed qualification passed all 42 pairs. Both arms kept
resident AO and staged DIIS on each control. Physical Fock counts,
iterations, routes and the frozen oracle checks all passed. The
matched indexed provider served 99 fitted builds per level. The
[B panel table](qualification-analysis/B/B-panel-comparison.tsv)
again matches all 16 reachable rows. [The declaration](declared-timing.json)
keeps the registered controls, repeat rule and decision criteria.

The declaration was verified on origin at 14:19:06Z. The timing
controller began at 14:19:34Z on NB3. The [push receipt](declaration-push.tsv)
and [start file](timing-start.utc) record their ordering. The qz
[core-b retry](qz-stat/RESULTS.md) runs in parallel without a source
change.
