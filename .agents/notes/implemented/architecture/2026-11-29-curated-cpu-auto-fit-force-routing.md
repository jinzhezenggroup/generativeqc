# Decision: Reuse the prepared CPU force owner after automatic fitting

Status: implemented
Date: 2026-11-29

Auto selects a Fock plan, not a scientific force implementation. Ordinary
uncorrected, all-electron FP64 named KS can reuse the explicit CPU fitted
force owner when the actual CPU FP64 full-range J/K terms and the existing
stationary model/spin/profile checks match. No derivative equations or fit
choices change. Custom programs, generated split hybrids, new ECP and
correction compositions, and new host-lease domains are not admitted here.

The native-only ragged force tests compare accepted state, energies and
forces against independent moving-grid, auxiliary-response PySCF results at
both initial and moved geometries. See #2227 (R1/R6).
