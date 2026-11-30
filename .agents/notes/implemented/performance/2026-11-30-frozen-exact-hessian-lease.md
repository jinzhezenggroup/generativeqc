# Decision: admit frozen exact Hessian columns by their device lease

Status: implemented
Date: 2026-11-30

## Problem and decision

Wide CUDA Hessians capped the frozen exact J/K column table at 128 MiB and
ignored an explicit lower limit, including zero. A 72-atom, 288-AO restricted
Hessian needs 143,700,480 bytes for this table, independently of the
canonical source's window, primitive, and contraction limits. When the
ordinary canonical plan refuses, the authenticated screened dense-only plan
needs the table to publish the correct Cartesian columns.

On wide grids, check the complete table against the device lease and any
explicit native cap. Keep ordinary grid defaults. Preserve the existing
early allocation and batching priorities for tables historically admitted.
Larger optional tables use only slack after the other providers are funded;
they do not change the directional integral schedule used to prepare that
provider. Only when the independent canonical-source bound prevents the
ordinary schedule may the screened dense-only route reserve the table first.
Do not relax its certification, work, or angular limits, or admit it on an
owner that also promises arbitrary-direction HVPs.

## Evidence

The existing mandatory-budget and screened-ownership test passed. A manual
72-atom / 288-AO variant of that compiled owner checked explicit and aggregate
allowances one byte short and exactly sufficient, explicit zero, injected
optional allocation failure, and release after all successful and rejected
transactions. The exact source double also forced the canonical refusal:
only the admitted dense-only table could enable the screened retry. No case
was added to default CI.

On an RTX 5090 (Slurm 12624), the fresh FP64 Direct r²SCAN preparation for
50 He atoms and 23 H₂ molecules (96 atoms, 246 Cartesian AOs, 82,944 points)
retained 140,092,416 bytes in the candidate and authenticated 55,794,885
omitted source groups. With identical resource and work policies, the old
owner refused preparation at the canonical source group bound. This was a
matched incremental preparation-only control, not an end-to-end speed test.
For one water molecule (12625), both arms produced identical complete raw
Hessians; the directional curvature agreed with the independent PySCF
reconverged-energy stencil to 4.46e-8 Ha/Bohr² (8e-7 acceptance limit).
