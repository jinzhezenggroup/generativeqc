# Skip the residual pullback for an exact UHF energy seed

Implemented on the hoisted CUDA path, 2026-12-15.

## Scope

The initial force derivative asks for both amplitude and Hamiltonian derivatives
of the ordinary UCCSD energy with five zero residual seeds. The core program
owns this energy. The auxiliary corrections and both ladder sectors change
only residuals. Their pullbacks vanish for this seed even with a nonzero
energy weight. The separate F12 energy derivative still runs in the caller.

## Invariants

Use the existing FP64 core programs and actual residual buffers. Scan for
exact zeros only on a parameter request with a nonzero energy seed. Keep
mixed requests, Lambda iterations and the bounded fallback intact. A tolerance
would discard small physical cotangents. Leave the four existing factor
accumulators untouched. Preserve the finite check before accumulation and
never certify a residual cache that the energy calculation did not compute.

## Checks and tradeoffs

The native F12 3530 test isolates this derivative by subtracting two full
pullbacks with identical nonzero residual seeds. It checks cold and warm calls,
preloaded integral accumulators, a non-unit energy weight, a small nonzero
seed in each block and the decrease in contraction work. The core-only path
can defer a cache miss until the next residual call. Measure the full force
calculation before drawing a timing conclusion. Consider a dedicated AOT
energy transpose only if the two core calls remain a material cost.
