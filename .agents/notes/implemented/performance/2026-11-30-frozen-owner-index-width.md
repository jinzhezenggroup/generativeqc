# Decision: Size frozen J/K owner indices by packed capacity

Status: implemented
Date: 2026-11-30

## Problem

The Direct Hessian's source-major frozen J/K sweep stopped encoding compact
owners above 256 atoms. Every atom then gathered group descriptors to test
owner activity, even when the window's projected offsets left spare bits.

## Decision

Reuse the existing 64-bit record. Reserve at least eight bits for each atom
ID and encode the four IDs only if the window's largest projected offset
fits in the remaining bits. Keep the eight-bit vector comparison for
smaller systems. Leave the unencoded group lookup intact for windows whose
IDs and projected offsets cannot share the record.

Widening the record or adding an owner-side lookup table would increase
memory traffic or arena capacity. Packing must preserve the original
projection and reduction order, including omission of a source when all
four centers move together. This is not a change to the scientific work
budget or floating-point reduction.

## Evidence

The optional capacity route of `test_indexed_frozen_jk_matches_dense_replay`
uses four shell-bearing centers with IDs 0, 255, 256, and 511. It checks the
wide encoded dispatch in both retained and replayed windows, bitwise equal
tables and equal semantic work, and agreement with unscreened per-direction
actions to `1e-13` (empty-center columns must be zero). It runs only when
`GENERATIVEQC_LARGE_CAPACITY_TESTS=1` and adds no default test cases or GPU
actions. This is component qualification, not a complete Hessian timing.

This supersedes only the owner-encoding admission described in
`2026-11-27-wide-hessian-grid-fma-and-frozen-owner-encoding.md`.

The [C2 local-fold decision](2026-11-29-hessian-exact-jk-frozen-local-fold.md)
supersedes this encoding for the segmented sweep and retains the sparse-center
capacity fixture.
