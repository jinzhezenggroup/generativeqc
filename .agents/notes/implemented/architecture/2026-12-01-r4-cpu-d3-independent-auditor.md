# Decision: Native CPU D3 Independent Precision Auditor

Status: implemented
Date: 2026-12-01

## Problem

Candidate replay can retain the native CPU D3 receipt, but native independent
auditor construction rejected every dispersion-bearing KS plan. The public
precision path therefore fell back to rebuilding a D3 auditor through Python.
The shallow native-auditor wrapper also inherited a dispersion receipt that
still referenced the candidate batch consumed at suspension.

## Decision

Admit only strict FP64 CPU Direct LDA/PBE auditors with warm starts, all-electron
systems, and geometry-only D3(BJ) or D3(0) without ATM. The frozen native KS
recipe retains the exact correction parameters and creates the D3 plan inside
the independent one-item auditor batch. Bind the result receipt to that new
batch; do not retain the candidate's consumed handle as an auditor sidecar.

Keep the existing bounded fallback for D3 plans with an explicit non-KS resource
request and for ATM, D4/gCP, ECP, DF, hooks, and other unqualified cases.

## Invariants

- The auditor starts from its own deterministic initial guess and independently
  converges its density; it never imports candidate density or result data.
- Ordinary and fallback-verification roles preserve their distinct solver
  controls and seed identities, and both compute the requested force property.
- The native auditor batch owns its complete D3 execution plan and result data;
  suspension consumes that batch before retaining only its bounded seed
  snapshot. Later auditors are rebuilt from the candidate's frozen value recipe.
- The candidate's D3 receipt remains bound to the candidate replay shell. The
  auditor receives a separate receipt bound to its own batch. The receipt is
  diagnostic transport only: native execution already includes D3 energy and
  force. Treating the receipt as an external correction would add the energy
  twice and spuriously launch a tighter verification solve.

## Evidence

The isolated CPU-only build uses verified `sccache 0.16.0` and completes with
CUDA disabled. `test_precision_batch_native_suspend.py` plus the CPU
`test_production_cpu_matches_independent_simple_dftd3` cases pass (18 passed).
The public D3 force test forbids Python batch preparation and force planning,
checks total energy against a plain native D3 endpoint, and checks force against
finite differences. It expects one strict audit ordinarily and injects a
candidate-only error to test the genuine tighter role. Both roles start cold.
The existing CPU D3 fixtures independently match simple-dftd3 energy and
gradients. A balanced 12-pair complete public audit comparison on the same
CPU binary matches total energy, forces and Fock/audit work against the prior
Python auditor construction. The measured median native/control ratio is
0.88717; this is scoped to the tested PBE-D3(BJ) force endpoint.

## Revisit when

Extend the native admission only after the corresponding correction model and
its resource composition have an explicit native recipe and independent
qualification. In particular, do not infer ATM or explicit resource-plan
capacity from the two-body D3 result path.
