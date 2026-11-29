# Decision: Sparse atom incidence for batched Cartesian s/p DF response

Status: implemented
Date: 2026-11-29

## Problem

The batched raw nuclear source rejected shapes with more than 96 atoms because
every source window stored two fixed-size per-atom tables. Sizing both tables to
the total atom count would remove the rejection but multiply host metadata and
planning time by the number of windows, even for windows touching few centers.

## Decision

Retain only the centers present in each window, with one entry per distinct
atom and per-window radial work accounting. Planning uses a reusable per-atom
lookup and, for indexed dispatch, a prefix sum of center incidences. The device
group indices remain atom-major, in original window and source order, so a unit
JVP can still merge adjacent same-closure windows without moving the tape.
An empty indexed span contributes no direction-only or fixed-weight projection;
moving weights still need the full stationary projection.

## Invariants

The dense workspace fallback, radial and closure eligibility, ordered scatter,
output publication, and checked device index and byte limits remain unchanged.
The host schedule scales with the number of atoms plus actual window incidences,
not the product of total atoms and windows.

## Evidence

`tests/python/test_native_df_nuclear_response.py` tags one of two active centers
as atom 97 of 98 in a multi-window source. The regression checks raw and
directional values against independent libcint, confirms that pullback vectors
scatter to the relabeled centers, and compares semantic source work against the
identical two-atom source. This is a capacity and work check, not a claim of
molecular Hessian endpoint speedup.
