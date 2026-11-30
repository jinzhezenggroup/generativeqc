# Decision: Bind CPU Auto DF-J forces to the resolved native provider

Status: implemented
Date: 2026-11-29

## Problem

CPU `density_fitting="auto"` produced the same ordinary LDA/PBE DF-J
Hamiltonian as explicit CPU but did not admit its prepared native force
consumer. Without a budget, the Python stationary controller filled the gap.

## Decision

Admit the shared native force owner for all-electron FP64 LDA/PBE Auto once
the effective CPU full-range DF-J source is authenticated. Retain the prior
Auto boundaries for other models, ECP, alternative precision and exchange.
The native resource plan and exact limit remain unchanged.

## Evidence

The RKS/UKS public force-budget tests exercise both selector spellings,
reject the Python stationary fallback, compare to the independent PySCF
moving-grid force, and check the exact versus one-byte-short host budget.
