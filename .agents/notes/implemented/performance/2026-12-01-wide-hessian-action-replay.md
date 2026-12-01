# Decision: admit wide Hessian actions with bounded exact replay

Status: implemented
Date: 2026-12-01

## Problem

The wide grid policy admitted dense columns but rejected a matrix-free action
on the same reference. Enabling only the grid retry exposed a second ceiling:
an exact J/K action needed all canonical sources, but the schedule could shed
its retained metadata only when it had a dense-only omission certificate.

## Decision

An explicitly wide action may use the same factored adjoints and moving-grid
work bounds without reserving Cartesian columns or admitting derivative-only
screening. Count the full exact source and projection work before admission.
When the retained canonical schedule exceeds its metadata limit, rebuild and
upload only one exact window at a time. The upload fence protects the rebuilt
metadata, and the action still validates its complete output before publication.

## Evidence

In Slurm 12847 (RTX 5090), a matched legacy CUDA A/B with the action and point
admission deltas applied accepted a 48-atom, 112-AO, 110,592-point Direct r²SCAN
action where the original rejected the grid. It completed in 289.1 s with one
direction, 13 response iterations, 3,294,730,728 exact primitive components and
no numerical host fallback. The same quadrature's central difference of two
complete force endpoints agreed to 1.14e-8 Eh/bohr² (absolute gate 3e-5).
This is an admission/correctness result, not a speed claim or evidence for
unbounded source work or the original H100 size matrix.
