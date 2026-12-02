# Decision: Reuse the FP64 GGA panel for uncached PBE-family WASM SCF

Status: implemented
Date: 2026-11-30

PBE0 uses the scaled generated PBE evaluator through the legacy restricted
tail entry point. Its uncached path still accumulated the XC potential one
AO pair at a time at every grid point, bypassing the GGA panel used by other
functionals. On a Cartesian 6-31G(d,p) benzene endpoint, preparation took
about 11 s and 14 SCF Fock evaluations took about 119 s. The site manifest's
decoded WASM hash matched the reproduced baseline.

Admit the same bounded FP64 GGA panel for uncached, non-retaining WASM PBE
tail calls. Reuse the generated functional and its original exchange and
correlation scales. Leave the strict interior domain, retained feature and AO
cache routes, analytic derivative implementation, and native defaults alone.
The shared panel keeps its existing scalar path when the LP64 provider or
workspace is unavailable and near cancellation in the projected density.

On the same host with Node + Emscripten WASM, neutral planar benzene (120
Cartesian AOs, grid level 3, energy only) took 132.78 s before and 57.24 s
after. Both runs used 12 SCF iterations, 14 Fock builds, 143,556 grid points
and 254 MiB WASM heap. The new trace accounts for all 2,009,784 XC grid-point
visits in the potential panel, spending 39.83 s in total XC evaluation (not
solely in GEMM). The energy changed by 1.4e-13 Eh and is within 1.2e-7 Eh of
PySCF 2.14.0. These timings exclude download and Worker startup and do not
promise the same elapsed time on every browser or device.

The energy-plus-analytic-forces endpoint on the new build took 163.01 s.
All 36 force components agreed with the PySCF grid-response reference within
`5.1e-9 Eh/bohr`. This change does not accelerate the post-SCF force owner.

Reproduce with `node examples/web/wasm-direct-smoke.mjs <site> benzene`.
