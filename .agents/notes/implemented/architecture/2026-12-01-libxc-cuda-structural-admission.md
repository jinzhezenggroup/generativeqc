# Decision: Separate Libxc CUDA availability from qualification

Status: implemented
Date: 2026-12-01

## Problem

The bulk importer treated absence of an independent two-spin point fixture as
failure to lower a Graph. Separately, the exact range/VV10 recipes introduced
for host execution (including #3270) lacked device point artifacts.

## Decision

Publish successfully lowered bulk graphs independently of pointwise evidence.
Keep the pointwise capability stage and its downstream prerequisites intact.
Derive range/VV10 package membership from represented Libxc recipes with
native operator owners. Generate the CUDA point by reusing the host
variational body and its science digest. The generated CUDA traversal consumes
paired physical spins for RKS and separate physical spins for UKS. Both live
preparation and detached state validation bind the exact electronic recipe.
Compile the full structural catalog in a normal CUDA build rather than requiring
a separate package opt-in. Resolve the AOT and parameter sharing options against
the effective backend after CUDA compiler detection, so a CPU fallback or AOT
opt-out does not inherit active CUDA parameter sharing from the CMake cache.

## Invariants

- An installed CUDA point is mandatory; do not run a host point on a CUDA request.
- A raw point never grants admission to a method missing its SR/LR or VV10 term.
- Preserve published host point codes and domains. Reuse existing CUDA launch
  and resource owners; do not infer derivative capability from a value artifact.
- Unknown Maple operations, ingredients, or operator owners remain structural
  blockers. Qualification summaries must not count execution availability as evidence.

## Evidence

`tests/python/test_libxc_range_cuda.py` checks package and recipe parity for
the generated range/VV10 inventory and provides independent molecular CUDA
checks against PySCF's Libxc and libcint. The bulk importer checks both spin
layouts structurally and preserves exactly the existing fixture-backed claims.

RTX 5090 under Slurm: four LiH energy endpoints (ωB97 RKS, LC-QTP UKS,
ωB97X-V RKS, B97M-V UKS) pass the independent 2e-6 hartree comparison.
Five sampled point programs, including both spin layouts, agree with pinned
Libxc to less than 8e-16 absolute at the tested interior point. The molecular
gate used freshly compiled range, registry, and CUDA KS consumer objects
linked against existing unchanged build objects, not a full release build.

A fresh SM120 CUDA configuration generated and compiled 270 dispatch entries
across all 32 CUDA shards. The range/VV10 entries did not join the stationary
force list. CPU-only and missing-compiler configurations omitted CUDA; explicit
AOT opt-out compiled only the stub registry. With the full catalog linked into
the endpoint test library, `wb97x-rks` and `wb97x-uks` each matched their upstream
registration on the RTX 5090 and agreed with independent Libxc RKS/UKS to
within 1.3e-8 hartree on the sampled LiH systems.
