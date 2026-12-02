# Decision: Stream screened Coulomb shell quartets beyond the WASM packed budget

Status: implemented
Date: 2026-11-30

## Problem

Eightfold packing reduces the coefficient of quartic ERI memory, not its
scaling. For 166 Cartesian orbitals the packed array alone needs 733 MiB,
which cannot fit the 512 MiB WASM heap. Density fitting would introduce an
additional approximation and must not automatically replace an exact job.

## Decision

Keep dense and packed FP64 for small/medium full-range exact jobs. Beyond the
packed budget, retain public-AO shell-pair Schwarz bounds and a geometry-only
screened order. Reuse the generated Cartesian recurrence and the existing
shell-local spherical projector; immediately contract surviving FP64 orbits
into J/K, with a bounded prefix cache to avoid recomputing some blocks each
iteration. The cache allocates only whole live blocks, up to 224 MiB, and an
allocation failure leaves the same traversal uncached. It never mixes either
old geometries or different screening domains. The spherical diagonal must
bound the projected AO integrals, not the unprojected Cartesian components.

Work diagnostics report screened, computed and reused shell quartets under
`cpu_shell_direct_jk`. This is still a quartic worst-case work schedule: close
atoms and diffuse shells may screen poorly, and uncached blocks recur in each
SCF build. Range-separated values, post-HF transformations and derivative-
tensor providers have separate storage owners and are not converted here.

## Evidence

The projection regression checks both AO representations, restricted and
unrestricted J/K with nonsymmetric test densities, and a cache that retains
some but not all surviving blocks. An independent PySCF 2.14.0 energy oracle is
recorded in `examples/web/wasm-direct-smoke.mjs` for the 150-AO endpoint.
Six separated water molecules, B3LYP/6-31G(d,p) grid 3: WASM converged in 14
SCF iterations and 375 s (Node on the development host), using 43.5 MiB of
linear memory after completion. Its energy differed from PySCF by 1.93e-7 Eh.
The full WASM molecular/force/orbital regression also passed.

## Revisit when

Use compact-molecule endpoints and shell-work counters to guide improved
screening, source reuse and recurrence throughput. Do not infer compact-
molecule throughput from well-separated fragments alone.
