# Compact fitted range-separated XC potential

Status: implemented
Date: 2026-12-06

A qualified compact, gradient-dependent, strict-FP64 RKS calculation
can use an 8,192-point automatic SCF tile with a matched force tile
when both full-range and erf exchange owners are fitted. The tile
reserve is 1 GiB plus two four-jet FP64 AO windows. The SCF tile
retreats through the bounded smaller choices if headroom is short
and the force owner applies its own quote and allocation fallback.

The existing 512-AO indexed profile still governs density projection
and other potential consumers. The new exception applies only to
SCF potential assembly with an executed 8,192-point tile, the
prepared active-AO map, an unbatched point binding and the existing
optional FP64 matrix provider quote. The larger point reduction
amortizes preparation and indexed scatter at this small AO width.
The generated provider remains available on a smaller tile or when
the optional library provider declines.

The compact exception requires full-rate FP64 matrix hardware. The
ordinary low-FP64 tile policy keeps its own descent and provider. When
the resident four-jet AO path and compact potential can both apply,
prepare the AO owner first. The potential quote is bounded by the
initial free bytes less the resident charge and by a fresh free-byte
readback. The force tile uses live headroom after both owners prepare.

The [mapped density study](2026-10-05-mapped-xc-density-crossover.md)
measured density contraction at 128–512 points per tile. The present
change concerns the symmetric potential assembly at 8,192 points.
H100 cold energy-and-force pairs on fitted off-block controls showed
mean potential-enabled endpoint savings of 100.823 ms and 270.725 ms
at the two grid levels. Seven and eight of eight controls,
respectively, exceeded repeat spread. The provider engaged on all
16 fitted control-levels with unchanged physical Fock counts and
passed operator-matched energy and force comparisons.

Scope is singleton all-electron spherical CUDA DF, orbitals through d
with 64–124 AOs and auxiliaries through g with 376–761 functions
and fewer than 1,024. Nonlocal correlation and explicit resource,
layout or tile contracts keep the incumbent plan. Exact corrections,
Direct and semilocal density projection also keep their incumbent
providers.

References: #1876, #3522, #3575.
