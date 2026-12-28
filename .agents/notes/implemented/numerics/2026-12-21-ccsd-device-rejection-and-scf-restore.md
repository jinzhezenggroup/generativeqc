# Preserve rejection and certification across a device fallback

Implemented on 2026-12-21.

## Problem

A kernel detecting a nonfinite intermediate can leave a sticky bit in a long-lived
stream context. Simply clearing that bit allows the solver's catch-all fallback
to discard a failed trial as an unavailable plan. This bypasses rejection counting
and can abandon outstanding FP64 certification.

## Decision

A successful device synchronization followed by a flagged check consumes that bit
before raising DeviceNonfinite. Both spin references route this exception through
the same rejection decision as an explicit NaN. The solver counts the attempted
step, restores the best exact state and clears DIIS before reevaluating in FP64.
A missing plan consumes no trial. Previously accepted provisional steps still
require certification relative to their actual anchor. Other runtime failures
preserve the existing exact fallback.

SCF recovery must pair each restored iterate with its own energy difference and
commutator. A rejected canonicalization must leave the original DIIS error intact.
This can change a hard frame's trajectory. Explicitly check electronic state and
original stability flags in the same-device qualification.

## Invariants and evidence

No change to residual limits, the three-rejection cutoff, or final exact
certification. The native runtime test exercises consecutive flag-and-clear cycles.
The 3530 test exercises the three device exceptions and a missing plan after a
successful provisional step. The 3528 tests cover difficult overlap spectra.
Local policy execution cannot establish convergence or speed on production frames.

The [2026-12-22 refinement](2026-12-22-rhf-diis-occupied-rotation.md) supersedes
only the RHF direction policy for verified rotations of the occupied block.
