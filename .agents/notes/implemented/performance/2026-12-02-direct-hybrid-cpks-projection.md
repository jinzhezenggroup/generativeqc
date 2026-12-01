# Decision: Project complete restricted Direct hybrid CPKS operators

Status: implemented
Date: 2026-12-02

## Problem

Direct CPKS could project J and local XC for wide Cartesian semilocal
Hessians, but rejected every hybrid before considering its actual operators.
Small spherical global hybrids could therefore repeat physical induced Fock
work for every Hessian RHS even when the same local and integral data fit.

## Decision

Reuse the canonical full-range J/even-K response rows. Symmetric RKS rotation
densities need only the even part of K. Fuse the signed J/K combination into
the packed-row gather and reuse the existing two tiled half transforms. For a
non-square spherical-to-canonical AO map, transform the MO frame once, not the
quartic table. Charge both retained row planes and the overlapping canonical
values to the existing integral lease. Keep canonical values for physical AO
replay when the public and canonical frames differ.

Complete Direct projection now uses operator composition, a fixed-point XC
transition capability, and bounded row, grid and transformation work instead
of an AO-count floor or `wide_cartesian_grid`. It does not change the fitted,
range-separated, nonlocal, or unrestricted projection contracts. Cholesky
proposal admission uses the existing work-to-RHS and workspace bounds, not an
additional minimum dimension.

When ordinary small column replay fits, skip complete Direct projection if
even its XC tile-update count meets or exceeds the rotation span times nuclear
RHS count. This is a conservative launch-work screen for cheap replay, not a
timing model for other shapes. It does not suppress projection where that cheap
fallback is unavailable. Reserve the Direct factor only with the retained
complete builder; the correctness probe can bypass the screen, not the leases
or physical audit.

Exact directional XC repairs on uncached, nonzero-weight points are charged
as correction points times rotations. For complete Direct projection the
budget accounts for up to four fixed-grid point sweeps per nuclear RHS,
subject to an independent cap of 32 Mi directional point visits. Partial XC
seeding and fitted projection keep the previous repair budget.

## Invariants

- Projected matrices are not a convergence proof: the accepted full physical
  induced Fock residual gates every published density/weighted-density pair.
- Row or scratch refusal must not switch to unbounded unit-column replay.
  Declining an optional factor leaves the immutable resident matrix usable.
- The spherical physical replay does not consume the canonical row cache.

## Evidence

`test_complete_hybrid_direct_cpks_projection` compares complete Cartesian and
spherical d-shell B3LYP Hessians with the physical route and tests them against
independently reconverged libcint/Libxc energy differences. It observes the
projection work and sub-2048 Cholesky seed without pinning internal call counts.
On an RTX 5090 the seven- and eight-AO controls reduced induced Fock actions
from 72 to 12 and agreed with the no-cache Hessians within 7e-16 Hartree/Bohr².
Projection and factor setup still cost more than replay on these tiny controls;
they exercise the path, not a speedup threshold.

## Revisit when

Measured Hessian work and time justify additional complete builders for DF or
range-separated exchange, or bounded windowed J/K row production reduces
the peak integral lease without compromising physical replay.
