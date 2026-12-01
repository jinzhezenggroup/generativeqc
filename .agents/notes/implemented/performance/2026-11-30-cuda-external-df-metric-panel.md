# Decision: Admit complete external DF metric panels by device allowance

Status: implemented
Date: 2026-11-30

The automatic external-weight DF gradient bridge paged all weights at 65,536
elements. A metric with at least 257 auxiliary AOs could never reach the
existing complete-shell derivative path without an explicit tile override,
even if its entire cotangent fit in the caller's device allowance.

For automatic parallel execution with admitted metric-shell metadata, try one
complete metric buffer within the remaining device allowance. Reuse it for
both channels without widening the three-center launch schedule. If a wider
device allocation is refused, use the old streaming buffer; do not mask host
bookkeeping failure or other CUDA errors. An explicit tile ceiling, the serial
schedule, incompatible shell metadata, and the host-backed HF compatibility
adapter retain their existing behavior.

An offline RTX 5090 test (Slurm 12736, driver 580.95.05) used two He atoms at
`(0, 0, 0)` and `(0.63, 0.24, 2.8)` Bohr, one contracted orbital s shell per
atom and 30 contracted spherical d shells per atom (300 auxiliary AOs). Both
cotangents used nonsymmetric uniform weights from NumPy seed 3365. The
automatic path replaces two launches over 90,000 ordered metric AO elements
with one launch over 3,600 ordered shell pairs; the 1,200 three-center values,
744,596 uploaded bytes including metadata, and one terminal fence are unchanged.
Peak accounted device storage was 539,332 → 735,044 bytes under an 8 MiB budget.
Twelve untraced warm endpoint samples per arm had medians 12.82 → 3.44 ms.
Independent PySCF derivatives agreed within `6.9e-13 Ha/Bohr` (gate `2e-9`).
An explicit 16,384-element ceiling, a 520,000-byte allowance, and an injected
device OOM on the wide buffer each retained streaming and passed the same
oracle. Seven existing CUDA derivative regressions passed. No default CI work
is added by this qualification.
