# Decision: Budget conventional CUDA MP2 derivative records by bytes

Status: implemented
Date: 2026-11-30

## Problem
The conventional CUDA ERI derivative producer flushed at 16,384 primitive
records even when its reserved stage had room for more. A flush crosses the
host/device boundary and reduces the resulting tile gradients on the host.

## Decision
Use the stage's remaining capacity after the fixed and output-tile storage,
charging each record for both the host buffer and the GPU upload buffer. The
consumer still pages uploads when device capacity is smaller. Keep the 8 MiB
stage limit, independent output-tile policy, and single-shell path when the
stage cannot support batching. Increasing the stage limit or dispatching by
atom count would neither address the cutoff nor reflect the number of records.

## Evidence
On an RTX 5090 (Slurm 12703), an asymmetric STO-3G water trimer's conventional
FP64 CUDA MP2 energy and force endpoint processed 2,368,764 primitive records
in both arms. Consumer calls dropped from 145 to 119; planned numeric storage
rose from 6,878,256 to 8,388,336 bytes within the 8 MiB limit. Energy was
unchanged and the largest force difference was 6.6e-15 Ha/Bohr. Against PySCF
with matching explicit basis coefficients, both passed the 3e-9 Ha energy and
2e-7 Ha/Bohr force gates. Three untraced endpoint pairs had medians of 1.949 s
and 1.929 s; this small single-system sample is not a general speed claim.
The existing CUDA MP2 native suite passed without adding any CI work.

## Revisit when
If traces show dominant output-tile flushes or device paging, qualify those
separately using full energy and force endpoints and unchanged primitive counts.
