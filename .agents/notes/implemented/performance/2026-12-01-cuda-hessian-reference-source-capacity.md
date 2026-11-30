# Decision: Admit cold Direct r²SCAN Hessian reference ERIs by capacity

Status: implemented
Date: 2026-12-01

The 256 Cartesian-AO cutoff did not measure the volume of screened exact ERIs.
It prevented the cold reference owner from even quoting reusable values.
Keep the restricted s/p, cold/reuse, precision, interaction, first-use
profitability, complete source census, and unpromised device-budget gates.
Retire the cache at the end of reference SCF, before allocating derivative or
response work. An insufficient source allowance still selects streaming exact
integrals; no fitting or change of compute backend is authorized.

On RTX 5090 (Slurm 12812), a 266-AO STO-3G water geometry accepted 49,318,791
FP64 values and matched the streaming reference within 4.1e-12 Eh, with both
converging in 14 iterations. A one-byte source ceiling refused the cache and
matched the streaming energy. The ledger reported 67,614,689 live bytes
after SCF in all three cases. This verifies the explicit residency request and
retirement, not selection under every automatic policy, a complete Hessian
speedup, or the larger grid workspace required by the HVP endpoint.
