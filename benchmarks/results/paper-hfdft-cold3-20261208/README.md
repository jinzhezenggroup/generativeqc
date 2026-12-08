# ChemSci HF/DFT water-cluster timings on H100 and RTX 5090

Both cards ran the frozen GenerativeQC source
[506212338](https://github.com/jinzhezenggroup/generativeqc/commit/5062123380a6ac96b69aa4990183b7bef0a7f279)
against stock GPU4PySCF 1.9.0, with each pair sharing one physical GPU on its
platform. The [protocol](PROTOCOL.md) defines the frozen inputs, timing boundary
and numerical checks. The [RTX process-limit addendum](RTX5090-TIMEOUT.md)
records the correction made before that card's formal campaign.

| GPU and allocation | Formal processes | E+F endpoints | Cold wins | Warm wins | Independent qualification |
| --- | ---: | ---: | ---: | ---: | ---: |
| qz H100, gqc-chemsci-water-h100-1208 | 384 | 1,536 | 63/64 | 62/64 | 348/384 |
| USTC RTX 5090, Slurm 25580 | 384 | 1,536 | 64/64 | 64/64 | 348/384 |

Each cell is a descriptive three-process median comparison. Among the
58 workloads whose six formal processes passed the independent checks,
the H100 had 57 cold and 56 warm wins, and the RTX 5090 had 58 cold and 58 warm
wins. The 96-atom H100 Direct HF GPU4PySCF/GenerativeQC ratios were 0.966
(cold) and 0.994 (warm). The 96-atom H100 Direct r²SCAN-3c warm ratio was
0.964. The smallest winning RTX 5090 ratios were 1.052 (cold, 96-atom DF
r²SCAN-3c) and 1.090 (warm, 96-atom DF PBE).

Pairing every repeat and call phase, the largest between-program deviations
on either GPU were 1.56 × 10⁻⁹ Eh per atom and 3.86 × 10⁻⁶ Eh/bohr per
Cartesian force component. Against the tighter, denser-grid exact-integral
references, both engines exceeded the frozen criterion in four DF-HF
workloads and the 3-atom Direct and DF M06-2X workloads, matching the previous
cohort's qualification pattern. The raw receipts and per-device summaries
retain all six workloads and all timing losses.

The H100 platform returned success. The USTC live-allocation receipt and
completed collector survived Slurm's terminal job-record retention window.
Each cohort links the build, loaded library, compiler cache, baseline
packages, one physical device and the complete formal acquisition.

## Offline reproduction

Run from the repository root with Python, NumPy, defusedxml,
array-api-compat, and typing-extensions available.

```bash
PYTHONPATH=.:python python benchmarks/results/paper-hfdft-cold3-20261208/replay.py
```

The verifier checks the publication hashes and original process identities,
reruns independent energy and complete force-vector qualification,
and reconstructs the timing ratios and per-device summary. Both device
directories contain the exact acquisition configuration, build flags and
source and library hashes in provenance.json. Reacquisition uses the frozen
source, original benchmark driver and a local path-adjusted copy of that
configuration with the pinned input archive. Device probes and prewarm
processes are distinct from the formal timings.
