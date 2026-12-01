# Decision: Use one variational host point for CAM/QTP energy and forces

Status: implemented
Date: 2026-11-29

## Problem

Compile-time method metadata could describe B88/ITYH range hybrids but did not
provide a complete native host endpoint. The semilocal point, exact-exchange
owners and response must represent the same energy even for pure long-range
exchange (LC-QTP) and the negative semilocal coefficient in RCAM-B3LYP.

## Decision

Lower each exact compiler-owned recipe into one spin-Cartesian point. The
energy, density and gradient partials all come from one differentiated DAG,
including its small-density and zero-gradient coordinate continuation. The
paired full-range and erf operators carry coefficients SR and LR−SR,
respectively; SR=0 has no full-range K owner. Native final-state publication
authenticates that decomposition and the point domain before force work. D4
uses its existing independent correction contract, not the semilocal point.

The host catalog belongs to the method layer because selection uses complete
KS plans, including their exact exchange decomposition. XC differentiation
only receives the selected semilocal functional and point code, so it neither
resolves methods nor moves the scalar C emitter into the method layer.
The generated host-range point table and named route rows are unchanged.
Automatic bulk Libxc identities still bind the conservative XC source inventory,
so moving the catalog invalidates those proof identities despite preserving the
generated point mathematics. Do not retain stale identities to avoid that churn.

Do not substitute a PBE or global hybrid point, accept arbitrary signed
primitive weights, or use numerical differentiation to supply a missing force.
Future nonlocal and second-order compositions need separate qualification.

## Evidence

`tests/python/test_cpu_ityh_range_forces.py` covers nine exact recipes in both
spin layouts against independently self-consistent PySCF/Libxc/libcint energy
and gradients. It also checks reconverged central differences and isolates
the CAM-B3LYP D4 correction in both energy and analytic force. All 18 cases
passed with the packaged CPU shell derivatives and FP64 exact Fock owners.
