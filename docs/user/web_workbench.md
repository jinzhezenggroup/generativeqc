# Browser WebAssembly workbench

GenerativeQC includes a static browser workbench under `examples/web/` that
runs the native C++ CPU calculation engine directly inside a WebAssembly
(WASM) Web Worker. All chemistry executes locally in your browser in FP64 with
no backend server or Python runtime.

## Capabilities

- **Client-side native execution**: compiles the native CPU calculation owners
  with Emscripten into single-threaded and optional pthreads multithreaded WASM
  builds. When served with cross-origin isolation headers (`COOP`/`COEP`) and
  `SharedArrayBuffer`, the Worker activates pthreads automatically and falls
  back seamlessly to single-threaded WASM if threaded startup is unavailable.
- **Molecular input and 3D editing**: import SMILES (`.smi`, via same-origin
  OpenChemLib + xTBloom 3D conformer generation), XYZ, or single-field Cube
  files; add, drag, replace, or delete atoms, measure distances, undo edits,
  and export XYZ or `.log` reports.
- **Methods and basis sets**: exports the native CPU method catalog (HF,
  admitted KS-DFT functionals, closed-shell DF-CCSD(T), and GFN2-xTB) with
  automatic RHF/UHF or RKS/UKS selection from spin multiplicity. Includes the
  bundled native bases, offline Basis Set Exchange (BSE) presets for H–Ar
  (`6-31G`, `6-31G(d)`, `6-31G(d,p)`, `cc-pVDZ`, `cc-pVTZ`, `aug-cc-pVDZ`,
  `def2-TZVPP`), and custom BSE JSON 0.1 import (including scalar ECPs).
- **Properties and visualization**:
  - Single-point energies, optional analytic forces, geometry optimization, and
    opt-in finite-difference harmonic vibrational frequencies / thermochemistry
    with interactive mode playback.
  - Canonical HF/KS orbital energies, HOMO/LUMO summaries, on-demand orbital
    grid sampling (shells through f), and Cube export.
  - Hardware-accelerated WebGL2 3D rendering of atoms, inferred bonds, force
    vectors, and signed translucent Marching-Tetrahedra isosurfaces, with
    automatic fallback and manual toggle to a 2D Canvas viewer.
  - Bilingual Chinese (`zh-CN`) and English (`en`) interface.

## Resource and capability boundaries

- **CPU-only WASM subset**: CUDA-only methods and methods without native CPU
  execution graphs are listed as unavailable in the UI rather than emulated.
- **Memory budget**: the WASM linear memory maximum is 512 MiB in the
  single-threaded build and 1 GiB in the `GENERATIVEQC_WEB_THREADS=ON` build
  (the extra threaded ceiling provides allocator and worker headroom; the
  input job-size check in `examples/web/engine.mjs` stays at 512 MiB in both
  builds). Full-range exact CPU Fock builds through f automatically step from
  dense ERIs (64 MiB limit) to symmetry-packed FP64 storage (320 MiB) and
  shell-direct Schwarz-screened J/K (with optional local OPFS spill up to
  512 MiB and recomputation fallback).
- **HTTP origin required**: open the site via an HTTP/HTTPS origin (such as
  `http://127.0.0.1:8765/`), not `file://`, because Web Workers and WASM
  streaming require a standard origin.

## Build, serve, and verify

See [`examples/web/README.md`](../../examples/web/README.md) for the complete
Emscripten build commands (`GENERATIVEQC_BUILD_WEB=ON`,
`GENERATIVEQC_WEB_THREADS=ON`), local `dev-server.py` usage, Cloudflare Pages
sharded packaging, and Node/Playwright smoke tests.
