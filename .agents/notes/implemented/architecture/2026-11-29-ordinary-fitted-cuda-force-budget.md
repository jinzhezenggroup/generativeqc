# Decision: Compose native stationary and fitted CUDA force budgets

Status: implemented
Date: 2026-11-29

## Problem

Ordinary fitted CUDA KS force plans skipped the native stationary capacity
query even when a complete force product was linked. A fitted SCF Fock quote
alone is not a quote for the stationary controller retained across replay.

## Decision

For already-admitted ordinary fitted force requests, query the stationary
controller with the fitted descriptor. Compose all per-item receipts with the
fitted Fock inventories through the existing fleet ABI. Keep the established
compatibility envelope if any item lacks a stationary receipt. Do not change
the fitted method, basis, or ECP gates, force equations, or shared CPU-host-pool
admission. A force-free fitted request does not quote a stationary controller.

## Evidence

- A metadata regression exercises the native fleet composer with linked and
  partially unavailable per-item receipts. The linked case failed before the
  fix; the compatibility case passed both before and after.
- Slurm job `2161`, node4 RTX 5090, passed six cold/warm/displaced PBE, PBE0 and
  B3LYP RKS/UKS fitted force cases and both planning controls. The exact
  minimum device quote passed; one byte below was infeasible. No staged
  Python force executed. The independent PySCF 2.14.0 / Libxc 7.0.0 moving-grid
  and auxiliary-response gates were `2e-8 Eh` and `3e-7 Eh/Bohr`.
- The NVIDIA 12.9 sm_120 test library reused the byte-identical native runtime
  inputs of `45f8a1426`, relinked with the matching generated registry and
  ordinary stationary archive. The tested planner and test file were verified
  by SHA-256 on the allocated node.

## Revisit when

Extend this only after the remaining fitted contexts have independent native
force qualification and a complete stationary and provider capacity receipt.
