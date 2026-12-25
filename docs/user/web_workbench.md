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
  admitted KS-DFT functionals, ROHF/ROKS restricted open-shell, broken-symmetry
  singlet UHF/UKS with exact $\langle S^2 \rangle$ spin contamination reporting,
  MP2/UMP2, RCCSD/UCCSD through $g$ ($L \le 4$) shells with optional RI/DF,
  closed-shell DF-CCSD(T), complete-active-space CASSCF($n_e, n_o$) with active
  natural orbital occupations (NOON) and 3D natural orbital visualization, and
  GFN2-xTB). Includes the bundled native bases, offline Basis Set Exchange (BSE)
  presets (`6-31G`, `6-31G(d)`, `6-31+G(d)`, `6-31G(d,p)`, `6-311++G(d,p)`,
  `cc-pVDZ`, `cc-pVTZ`, `aug-cc-pVDZ`, `aug-cc-pVTZ`, `aug-cc-pVQZ`,
  `def2-SVP`, `def2-TZVP`, `def2-TZVPP`), and custom BSE JSON 0.1 import
  (including scalar ECPs).
- **Transparent accuracy presets & two-stage pre-optimization**: choose
  **Low** (`GFN2-xTB`), **Medium** (`r²SCAN-3c` for H–Ar with automatic
  `PBE-D3(BJ)/def2-SVP + RI-J` fallback for `Z > 18`), **High**
  (`B3LYP-D3(BJ)/def2-TZVP + RI-JK`, with automatic `def2-TZVPD` / diffuse
  guidance for anions), **XHigh** (`ωB97M-V/def2-TZVPP + RI-JK`), or
  **Custom**. Presets visibly update the underlying method, basis, grid, RI/DF,
  and optimization controls (never hiding them), emit non-blocking domain and
  browser-size advisories, and enable optional two-stage **GFN2-xTB → DFT**
  pre-optimization (with automatic fallback to direct Stage 2 if xTB is
  unsupported for a system).
- **Smart default RI/DF with lightweight auxiliary bases**: for SCF methods
  (DFT and HF) on non-minimal bases (`def2-SVP`, `def2-TZVP`, `cc-pVDZ`,
  `6-31G(d)`, etc.), the workbench automatically enables density fitting
  (RI/DF) and pairs pure semilocal functionals with `def2-universal-JFIT`
  (~35 KiB, H–Ar) and hybrid DFT/HF with `def2-universal-JKFIT` (~62 KiB,
  H–Ar), falling back to Z=1–86 `-RIFIT` sets for heavy-atom custom BSE jobs
  and correlation fitting (`DF-CCSD(T)`). Minimal bases (`STO-3G`, `3-21G`)
  remain on exact Direct 4-center integrals by default, and any manual toggle
  of the RI/DF checkbox is respected across subsequent method/basis changes.
- **Persistent calculation history sidebar**: every completed calculation
  (single-point, optimization, vibrations, electronic properties) is saved
  automatically to browser IndexedDB (`generativeqc-history-v1`, keeping the
  latest 100 entries with bulky 3D volumetric grids stripped). Click **History**
  in the top bar to open the collapsible sidebar (or full-height drawer on
  mobile), search by title, formula, method, or basis, rename or delete entries,
  export all history as JSON, or click any record to restore its 3D geometry,
  settings, energies, charts, IR spectrum, charges/bond orders, and job log.
- **Installable offline-ready PWA & automatic updates**: ships a standard web
  app manifest (`manifest.webmanifest`), bundled app icons, and a
  build-stamped Service Worker (`sw.js`, registered with `updateViaCache: "none"`)
  that uses network-first revalidation for entry HTML/manifests, coordinates
  with SHA-256-verified WASM shards (`generativeqc-wasm-v1`), prunes superseded
  shell/WASM caches automatically on activation, and preserves `COOP`/`COEP`
  headers so installed desktop PWAs retain multithreaded WASM-MT offline. Idle
  tabs upgrade cleanly without reload loops, active calculations are never
  interrupted (showing a non-blocking update banner instead), and the top-bar
  Engine modal provides one-click **Install**, **Download / Update Offline
  Pack**, **Check for Updates**, and **Clear Offline Cache** controls.
- **Top-bar engine switcher & zero-config native compute server (`generativeqc-serve`)**:
  the workbench defaults to 100% client-side Browser WASM (zero server cost,
  zero uploads). For larger molecules or NVIDIA CUDA GPU acceleration, install
  GenerativeQC and launch the packaged native server:

  ```bash
  # CPU-only
  pip install generativeqc

  # NVIDIA GPU (Linux, Ampere sm_80+; auto-fetches a verified single-arch CUDA
  # backend from the fastest GitHub Release mirror on first CUDA run)
  pip install "generativeqc[cuda]"

  generativeqc-serve --open
  ```

  See the [installation guide](installation.md#prebuilt-packages) for prebuilt
  multi-architecture GitHub Release CUDA wheels and offline `generativeqc-cuda`
  cluster setup.

  `generativeqc-serve` binds to `127.0.0.1` by default (`--port 8787`,
  `--device auto|cpu|cuda`), auto-generates a random Bearer token (or accepts
  `--token` / `--no-auth`), enables default CORS + Chrome/Edge Private Network
  Access (`Access-Control-Allow-Private-Network: true`) for
  `https://qcweb.jinzhezeng.group`, GitHub Pages, and loopback origins, and
  prints a one-click URL (`https://qcweb.jinzhezeng.group/#backend=...&token=...`)
  whose hash is stripped immediately on connect via `history.replaceState`.
  You can also click the top-right engine pill and use **Detect Local Engine**
  or enter a custom server URL and token manually.
- **Properties and visualization**:
  - Single-point energies, optional analytic forces, unconstrained and
    internal-coordinate-constrained geometry optimization (supporting both rigid
    and relaxed 1D bond/angle/dihedral PES scans), transition-state optimization
    (P-RFO) with IRC, and opt-in finite-difference harmonic vibrational
    frequencies / IR / Raman / thermochemistry (including monatomic translational
    and TS imaginary-mode-excluded thermochemistry) with interactive mode
    playback.
  - Canonical HF/KS/ROHF/ROKS and CASSCF natural orbitals, HOMO/LUMO summaries,
    exact AO-overlap Mulliken MO composition (total, per-element, per-atom-shell,
    and per-basis-shell breakdown) with TDOS/PDOS curves, RHF/RKS/UHF/UKS
    wavefunction stability analysis, LR-TDDFT excited states / UV-Vis / NTOs,
    on-demand orbital grid sampling, Molden export, and Cube export.
  - Hardware-accelerated WebGL2 3D rendering of atoms, inferred bonds, force
    vectors, and signed translucent Marching-Tetrahedra isosurfaces, with
    automatic fallback and manual toggle to a 2D Canvas viewer.
  - **Publication-grade 3D rendering & figure export**: switch between
    **Ball & Stick**, **Stick**, and **Space-Filling CPK** (van der Waals radii)
    representations and **Theme**, **White**, or **Transparent** backgrounds in
    both WebGL2 and 2D modes; pin live 3D bond-length, angle, and dihedral
    annotations directly on the molecule; and export 2× HiDPI publication PNGs
    preserving the selected background (including true alpha transparency) and
    pinned annotations.
  - **Optimization & multi-frame `.xyz` trajectory player**: geometry
    optimizations (WASM DFT/xTB, MLIP, and `generativeqc-serve`) and imported
    multi-frame `.xyz` files open an interactive trajectory bar with play/pause,
    frame stepping, scrubbing, `0.5×` / `1×` / `2×` speed control, relative
    energy (`ΔE`, kcal/mol) readout, one-click **Use Frame**, and multi-frame
    `.xyz` export.
  - Bilingual Chinese (`zh-CN`) and English (`en`) interface.
- **Lazy-loaded external-weight MLIPs (DPA4-OMol / OMol25 & HARP DPA3-EFH)**:
  - The workbench lists OMol25-trained DPA4 large atomistic models
    (`DPA4-Nano`, `DPA4-Mini`, `DPA4-Neo`; H–Og, charge/spin conditioned) and the
    GenerativeQC **Original Method** Hessian-aware reactive potential **HARP**
    (`harp`; DPA3-EFH, 18.3M parameters, displayed under **Original Methods**
    alongside `GQC-Rxn-3c`, fine-tuned on neutral singlet H/C/N/O transition-state
    and reaction geometries at $\omega\text{B97X/6-31G(d)}$ from HORM Transition1x,
    desktop WebGPU recommended),
    compiled through GenerativeQC's Array API → TensorIR + reverse-mode AD →
    dynamic-extent WASM32 SIMD / WASM-MT / WebGPU WGSL pipeline (`generativeqc.mlip`).
  - Zero external network requests occur on page load: selecting an MLIP model
    reveals mirror controls (**Auto (Fastest Mirror)** by default — racing tiny
    `manifest.json` probes across **Hugging Face (`huggingface.co`)**,
    **ModelScope (`modelscope.cn`, `jzzeng/DPA4-OMol-WASM`)**, and **HF Mirror
    (`hf-mirror.com`)** backed by `jinzhezenggroup/DPA4-OMol-WASM`, aborting
    slower probes immediately and falling back on mid-transfer errors — plus
    manual mirror overrides, **Custom URL**, and 100% offline **Import Local
    Bundle**), fetches the compiled
    operator `.wasm` and external `weights.bin` shards only on demand, verifies
    every file with SHA-256, and persists verified artifacts in the browser
    Cache API (`generativeqc-mlip-v1`, content-addressed across mirrors).
  - Supports single-point energy, compiler-derived conservative analytic forces
    ($F = -\partial E/\partial R$), IC-RFO / L-BFGS geometry optimization,
    P-RFO transition-state optimization (with Bofill quasi-Newton Hessian updates
    and exact final analytic Hessian verification), CI-NEB / IRC reaction-path
    workflows (including the built-in `HCN ↔ HNC`, `CH₃NC ↔ CH₃CN`, and
    `H₂CO ↔ H₂ + CO` neutral singlet H/C/N/O presets), AI Copilot tool-driven TS
    search (`run_reaction_path` with `method: "harp"` and `refine_ts: true`), and
    harmonic vibrational frequencies & thermochemistry directly in the Web Worker. Bundles exported with
    `--hessian` additionally ship a compiler-derived forward-over-reverse
    analytic Hessian-vector product (HVP) module (`H·v = -∂F/∂R · v`) that
    reuses the exact same `weights.bin` shards with zero weight duplication,
    assembling exact $3N \times 3N$ Hessians in $3(N-1)$ HVP evaluations via
    translational invariance and failing closed to symmetry-reduced central
    finite differences on very large molecules.
  - Export any compatible DPA4 checkpoint to a self-contained web bundle ready for
    Hugging Face Hub, ModelScope, or offline local import with:

    ```bash
    python tools/export_mlip_wasm.py \
      --checkpoint /path/to/DPA4-Nano.pt \
      --out-dir ./dpa4-nano-omol25 \
      --model-id dpa4-nano-omol25 \
      --weight-dtype float32 \
      --compile-wasm
    ```

    Pass `--weight-dtype float16` to halve the downloaded `weights.bin` payload
    (and add `--threads --webgpu --hessian` to emit WASM-MT, WebGPU WGSL, and
    shared-weight analytic HVP backends).
    For DPA3 / HARP checkpoints (`.dp` or `.jax`), pass `--architecture dpa3`:

    ```bash
    python tools/export_mlip_wasm.py \
      --checkpoint /path/to/harp.jax \
      --architecture dpa3 \
      --out-dir ./harp \
      --model-id harp \
      --display-name "HARP (DPA3-EFH)" \
      --weight-dtype float16 \
      --compile-wasm --threads --webgpu --hessian
    ```
    (dequantized to FP32 at load time inside WASM linear memory). Checkpoints are
    loaded with PyTorch restricted deserialization (`weights_only=True`) by
    default; legacy pickle checkpoints from a trusted source require passing
    `--trust-checkpoint` explicitly.
- **BYOK AI Copilot & Structured Workbench Tools (`window.gqcAgent` / WebMCP)**:
  - Click **AI Copilot** (`AI 助手`) in the top bar to open the collapsible
    right-hand assistant drawer powered by any user-configured OpenAI-compatible
    API (Bring Your Own Key — presets for DeepSeek, ModelScope, SiliconFlow,
    Zhipu, DashScope, OpenRouter, OpenAI, Gemini, Groq, local Ollama without an
    API key, or any custom HTTPS/localhost endpoint). API keys stay strictly in
    the user's browser (`localStorage` or tab-only `sessionStorage`) and connect
    directly from the browser with zero server relay.
  - Rather than scraping the DOM, the Copilot interacts with the workbench
    through 10 structured JSON-Schema tools (`get_workbench_state`,
    `set_molecule`, `measure_geometry`, `list_available_methods`,
    `configure_calculation`, `run_calculation`, `visualize_result`,
    `highlight_atoms`, `compare_history`, `export_report`) with live workbench
    snapshot injection, per-turn tool-step caps, and configurable confirmation
    gates (`smart` auto-runs fast surrogate/small calculations while confirming
    heavy post-HF/large DFT jobs).
  - The same tool registry is exposed to external browser agents via
    `window.gqcAgent` and automatically registered with
    `navigator.modelContext` (WebMCP) when supported by the browser.

## Resource and capability boundaries

- **CPU-only WASM subset**: CUDA-only methods and methods without native CPU
  execution graphs are listed as unavailable in the UI rather than emulated.
- **Memory budget**: the WASM linear memory maximum is 1 GiB in the
  single-threaded build and 2 GiB in the `GENERATIVEQC_WEB_THREADS=ON` build
  (the extra threaded ceiling provides allocator and worker headroom; the
  input job-size check in `examples/web/engine.mjs` stays at 512 MiB in both
  builds). Full-range exact CPU Fock builds through $g$ ($L \le 4$)
  automatically step from dense ERIs (64 MiB limit) to eightfold
  symmetry-packed FP64 storage (320 MiB, shared with post-HF MO integral
  providers) and shell-direct Schwarz-screened J/K (with optional local OPFS
  spill up to 512 MiB and recomputation fallback).
- **HTTP origin required**: open the site via an HTTP/HTTPS origin (such as
  `http://127.0.0.1:8765/`), not `file://`, because Web Workers and WASM
  streaming require a standard origin.

## Build, serve, and verify

See [`examples/web/README.md`](../../examples/web/README.md) for the complete
Emscripten build commands (`GENERATIVEQC_BUILD_WEB=ON`,
`GENERATIVEQC_WEB_THREADS=ON`), local `dev-server.py` usage, Cloudflare Pages
sharded packaging, and Node/Playwright smoke tests.
