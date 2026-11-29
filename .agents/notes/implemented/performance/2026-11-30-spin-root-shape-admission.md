# Decision: Admit spin-root qualification by work and storage

Status: implemented
Date: 2026-11-30

The installed spin-root controller already bounds the complete spectrum
and nonlinear actions and accounts for live numeric storage. The additional
32-AO and 128-rotation defaults rejected complete, affordable spectra. Make
those dimensions optional caller limits; retain the fixed default action and
numeric budgets, full-spectrum checks, and all scientific gates.

Larger roots also reach geometry continuation. Admit the two spin projections
sequentially with the native shape capacity query, after accounting for live
references, the cross overlap, and detached staging. A missing query or an
insufficient remainder is a refusal, not an unbounded or Python-science retry.
Retained numeric buffers are still charged when entering root recovery.

On the 46-AO He dimer at 5.6 Bohr in aug-cc-pVTZ, all 176 real rotations
completed in 352 response actions. An independent PySCF 2.14.0 UHF root and
orbital-Hessian construction agreed to 8.88e-15 Eh in energy and 1.26e-13 Eh in
the spectrum. Geometry continuation to 5.63 Bohr used two native projections
and agreed with the fresh root. The wide replay remains outside required CI.
