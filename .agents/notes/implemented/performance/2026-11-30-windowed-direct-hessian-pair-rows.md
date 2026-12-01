# Decision: Build Direct Hessian Coulomb rows in bounded windows

Status: implemented
Date: 2026-11-30

## Problem

A dense, restricted semilocal Hessian can reuse contiguous FP64 Coulomb pair
rows for the many CPKS right-hand sides. Preparing those rows by first retaining
the whole canonical triangle requires both representations at once. At 260 AOs
this needs 13,821,046,200 bytes, above the 12 GiB resident integral allowance.
The generic per-action `nao^4` work bound also rejects 260 AOs even though the
actual pair action uses only `P²` products, with `P = nao*(nao+1)/2`.

## Decision

The private, unprojected full-range Coulomb owner may produce canonical FP64
values in a window of at most 8 MiB and scatter directly into the final symmetric
rows. Check aligned row bytes, certificate bytes, allocation peak, pair products,
and a finite launch count (including bucket tails) before submitting work. Use
the original route when the two representations fit and generic work is admitted.
If generic work is not admitted, require successful row construction before the
reference Fock audit; never fall back to the disallowed schedule. Otherwise optional
row allocation refusal can still fall back to the admitted Direct route.

## Invariants

Do not reuse this admission for exchange, range separation, projected AOs or
unrestricted response. Do not publish the rows before a finite-value fence. A
certified omitted ERI must have norm product below
`2^min(-70,-54-2*ceil(log2(nao)))`; even for a general signed density its aggregate
contribution to an AO element cannot exceed `2^-54 * max(abs(D))`. The independent
physical residual check and accepted SCF Fock reconstruction remain required.

## Qualification

The windowed libcint comparison is an opt-in mode of the existing resident
response pair probe (`GENERATIVEQC_LARGE_CAPACITY_TESTS=1`). It uses a general
non-symmetric density, a separated atom with certifiable omissions, a non-dividing
window length, and checks that refused byte and work budgets leave the plan intact.
Default CI runs the same three pair cases as before.

On Slurm RTX 5090, all four pair cases passed. A 32 H / 256 AO pure r²SCAN
Hessian completed 96 directions in 230.60 s (2,068 induced Fock actions), with
8,657,174,528 bytes of resident rows, 99,171,754 evaluated source values and
no numerical host fallback. The original two-table route exceeds the lease
on this shape; the same-geometry control did not finish in seven minutes.
