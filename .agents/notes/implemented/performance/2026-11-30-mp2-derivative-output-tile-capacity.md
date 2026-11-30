# Decision: Budget CUDA post-HF ERI derivative output tiles by bytes

Status: implemented
Date: 2026-11-30

## Problem
The per-shell CUDA derivative producer flushes when it fills either the
primitive input or the output tiles. With lightly contracted quartets, it
reaches the fixed 256-tile limit while most of the input buffer is still empty.

## Decision
Use the existing one-eighth share of the stage for output tiles, including
host scatter indices and both result buffers. Keep at least seven eighths of
the available numeric space for primitive records, the stage's 8 MiB ceiling,
and the small-budget single-shell fallback. Do not increase the stage's lease
or choose a new fixed tile count based on a particular basis.

## Evidence
With conventional FP64 CUDA MP2 on an RTX 5090 (Slurm 12704), five H2 molecules
with two uncontracted s shells per atom processed the same 22,155 primitive
records, reducing consumer calls from 87 to 6. The contracted STO-3G water
trimer kept 145 calls for the same 2,368,764 records. Both endpoints stayed
within 8 MiB and agreed with explicit-basis PySCF to within 3e-9 Ha and
2e-7 Ha/Bohr. Five paired untraced medians were 0.860/0.836 s and
1.979/2.006 s, respectively; the latter times varied across runs. The
existing CUDA MP2 native suite passed; no CI coverage or load was added.

## Revisit when
With #3359's separate removal of the primitive-record cutoff, the two arrays
compete for the same stage budget. In the trimer composition check (Slurm
12705), output sizing increased consumer calls from 119 to 135, still below
the original 145; untraced medians were 1.978/1.988 s with no consistent
paired timing change. Revisit the split if qualified endpoints show a
repeatable effect from changes in the realized mix of records and tiles.
