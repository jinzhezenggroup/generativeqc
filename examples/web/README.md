# Browser workbench demo

The static site runs GenerativeQC's native CPU calculation owners inside a WASM
Worker. When served with COOP/COEP cross-origin isolation headers (included in
`_headers` and `dev-server.py`) and a multithreaded build (`GENERATIVEQC_WEB_THREADS=ON`),
the Worker automatically activates Emscripten pthreads with `SharedArrayBuffer`
(and falls back seamlessly to single-threaded WASM otherwise). No chemistry
runs on the static file server, and all page resources are same-origin. Do not
open `index.html` using `file://`; Workers and WASM need an HTTP origin
(localhost for local testing).

## Build and run

Use an activated Emscripten SDK (tested with 4.0.21), CMake, Ninja, and the normal
host Python code-generation environment. Python is not used in the browser.
The web-only target fetches a SHA-256-pinned Eigen archive and the xTBloom LP64
adapter. Offline builds can supply verified local files through the CMake cache
variables `GENERATIVEQC_WEB_EIGEN_ARCHIVE`, `GENERATIVEQC_WEB_XTBLOOM_SHIM`, and
`GENERATIVEQC_WEB_OPEN_CHEMLIB_ARCHIVE`. The pinned OpenChemLib distribution and
its license are packaged as same-origin static assets and loaded only on SMILES import.

```sh
# Single-threaded fallback build:
emcmake cmake -S . -B build-web -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGENERATIVEQC_BUILD_WEB=ON -DGENERATIVEQC_BUILD_CLI=OFF \
  -DGENERATIVEQC_BUILD_TESTS=OFF -DGENERATIVEQC_ENABLE_CUDA=OFF \
  -DGENERATIVEQC_ENABLE_HOST_KS_RESPONSE=OFF -DGENERATIVEQC_ENABLE_HOST_HESSIAN_AOT_LEAVES=OFF \
  -DGENERATIVEQC_CPU_LINALG_PROVIDER=scalar
cmake --build build-web --target generativeqc_web generativeqc_web_size

# Optional multithreaded pthreads build (uses SharedArrayBuffer under COOP/COEP):
emcmake cmake -S . -B build-web-mt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGENERATIVEQC_BUILD_WEB=ON -DGENERATIVEQC_WEB_THREADS=ON -DGENERATIVEQC_BUILD_CLI=OFF \
  -DGENERATIVEQC_BUILD_TESTS=OFF -DGENERATIVEQC_ENABLE_CUDA=OFF \
  -DGENERATIVEQC_ENABLE_HOST_KS_RESPONSE=OFF -DGENERATIVEQC_ENABLE_HOST_HESSIAN_AOT_LEAVES=OFF \
  -DGENERATIVEQC_CPU_LINALG_PROVIDER=scalar
cmake --build build-web-mt --target generativeqc_web generativeqc_web_size

# Serve locally with COOP/COEP headers for multithreaded WASM:
python examples/web/dev-server.py build-web/examples/web/site
```

Open `http://127.0.0.1:8765/`. Paste a SMILES such as `CCO` or open a `.smi`,
XYZ, or single-field Cube file. A separate Worker uses OpenChemLib and the
xTBloom conformer workflow (explicit hydrogen, seeded search, MMFF94 when
available). Ionic formal charge is preserved. Disconnected fragments and
radicals should be imported as XYZ with explicitly chosen geometry and spin.
The startup status distinguishes page-load, download, and initialization
failures. Use **重试** if the Worker cannot start; this keeps the current geometry.
Use the view toolbar to place atoms by click or drag from an existing atom,
replace or delete atoms, measure a distance, undo edits, and export XYZ.
Displayed bonds are inferred from distances, not editable bond orders.
The default Move tool drags one atom in a plane parallel to the screen; drag
empty space to rotate before moving along a different direction. Add previews
positions and approximate bond lengths before committing on release.

The WASM binary exports the native method and bundled basis catalogs. The UI
selects restricted versus unrestricted variants from multiplicity, shows CPU
availability, and uses the required method basis for bound composites such as
r²SCAN-3c. The DFT grid defaults to the native level 3; changing it is explicit.
The selector only lists methods runnable by the current WASM/spin combination;
the expandable unavailable list distinguishes CUDA-only and absent native
execution graphs. There is no separate per-functional browser test gate.

The three native built-ins are complemented by offline Basis Set Exchange
presets for H–Ar: 6-31G, 6-31G(d), 6-31G(d,p), cc-pVDZ, cc-pVTZ, aug-cc-pVDZ and def2-TZVPP.
Choose **导入 BSE 基组 JSON** for additional bases or element coverage. The input
format is BSE complete JSON 0.1 (not Gaussian `.gbs` text). Select an explicit
AO representation if a mixed source requires one. General contraction rows
and scalar ECPs are passed intact to the native basis-template owner, which
still validates method, shells, ECP and memory constraints. Bundled BSE source
versions, retrieval identities and license are stored in `basis-data/`.
Single points default to energy and available orbital analysis without forces.
Check **额外计算解析力（单点）** to request forces; optimization always computes
them. This does not change the functional, basis, grid or convergence controls.
The completion status and log include WASM job time separately from page/Worker
startup. Compare the same method, grid, basis and force setting across devices.
On Windows Edge, check whether enhanced security is active for the site if the
same WASM job is unexpectedly slower than in another browser on that computer.
There is no 16-atom limit. Native per-method basis/spin/property checks, the
512 MiB job-size budget (`examples/web/engine.mjs`), and the WASM linear-memory
maximum (512 MiB single-threaded, 1 GiB with `GENERATIVEQC_WEB_THREADS=ON`)
still apply; unsupported inputs are errors.
For full-range exact CPU Fock builds through f that do not retain dense ERI
derivatives, the WASM engine automatically uses symmetry-packed FP64 values
when the dense Cartesian tensor would exceed 64 MiB. The packed values have a
320 MiB budget. Beyond it, eligible jobs use shell-direct J/K with a geometry-
only Schwarz cutoff of `1e-12` (per AO integral) and at most 224 MiB for reusable
values. Uncached blocks are evaluated and contracted immediately; no dense or
complete packed tensor is required. This does not change the functional, basis
or FP64 precision, and is not density fitting. Larger compact systems can take
much longer; range-separated, post-HF and derivative-tensor paths retain their
own memory limits.

For eligible closed-shell GGA and hybrid-GGA jobs, the WASM engine batches
the semilocal XC potential and density contractions into FP64 matrix products.
Only the current grid tile is retained; grid points and weights are unchanged.
If the optional workspace or matrix provider is unavailable, the scalar
quadrature still runs.

After a successful HF or KS-DFT run, **分子轨道** lists the canonical energies
(Hartree and eV), integer occupations, and HOMO/LUMO for each spin channel.
Click an orbital to sample that column on a bounded, Bohr-coordinate grid with
the calculation's normalized AO basis, without rerunning SCF. **下载轨道 Cube**
exports one orbital and the final geometry. Grid sampling supports shells
through f; relative orbital signs are meaningful within a plot, but an overall
sign is arbitrary. MP2/CC natural orbitals and GFN2-xTB orbitals are not exposed.

QC energy, forces, optimization and orbital grid values stay in WASM FP64.
Closed-shell DF-CCSD(T) uses an exact RHF reference and a user-selected RIFIT
auxiliary basis for correlation. The selected basis is recorded in the job log.
Single points compute only energy by default; the force checkbox requests an
analytic gradient. Geometry optimization always requires analytic forces.
The 3D viewer renders atoms, bonds, force vectors, and signed Cube / orbital
isosurfaces (blue positive, red negative) using hardware-accelerated WebGL2 with
a translucent Marching-Tetrahedra mesh, and automatically falls back to a 2D
Canvas point-cloud viewer (or lets the user toggle `WebGL2` / `2D` directly).
**示例轨道** shows an analytic hydrogen 2p_z example, not an SCF result.

The downloadable `.log` records the job input, terminal status, elapsed time,
and available native analysis: KS history and energy terms, post-HF diagnostics,
optimizer evaluations, canonical orbital energies and occupations, final geometry
and forces. Line-search trials are not accepted optimization steps. The log is
not a Gaussian output file and does not contain population analysis.

**振动分析** is off by default. Where analytic forces are available, enable it
and enter a positive temperature (default 298.15 K). A single point analyzes
the input geometry; **优化结构** analyzes the final optimized geometry. The
Worker computes a central difference of analytic forces at ±0.005 Bohr for
each Cartesian coordinate, with 6 displaced force evaluations per atom and
one central force evaluation (none for monatomic systems). Frequencies are
unscaled, mass-weighted and rigid-projected (linear: 3N−5; nonlinear: 3N−6).
Imaginary modes are marked with `i` and remain playable. The central maximum atomic force norm must not
exceed 3 × 10⁻⁴ Eₕ/Bohr (the optimizer's default threshold), regardless of
whether the job ran an optimization. Otherwise, the workbench labels the
spectrum as projected curvature and withholds harmonic thermochemistry.
Isotope substitutions and IR/Raman intensities are not implemented; the default
masses are CIAAW abridged atomic weights.

Pick a mode in **振动频率与热力学** and press **播放**. The wavenumber is reported
in cm⁻¹; the preview uses a fixed, slowed-down playback period and an adjustable
amplitude. It does not change the editor geometry or its export. The temperature
affects the harmonic vibrational contributions (ZPE, U, Helmholtz energy, S,
and Cv), not the frequencies. No translation, rotation, or electronic terms are
included. A soft (≤1 cm⁻¹) or imaginary mode precludes the full harmonic
thermochemistry but does not hide the spectrum. The log retains the results
and the raw finite-difference Hessian asymmetry.

During a run, the status line shows the current stage, elapsed wall time and,
for HF/DFT, completed SCF iterations. Geometry optimization displays the current
geometry evaluation, including line-search trials. The activity bar does not
predict percentage or remaining time; Stop terminates the calculation Worker.

For screened-direct single points, the Worker can spill full-range FP64
integrals beyond the resident cache to local OPFS. The spool has a 512 MiB cap
and uses one 1 MiB application buffer. Failure or unavailable storage falls
back to recomputation; this is not an increase to the WASM heap or a general
solution for dense tensors. The file is cleared after the job or on the next
acquisition if the Worker is terminated.

## Package and deploy

The raw development site serves the `.wasm` directly. For Pages, package it
into a new directory; gzip shards are limited to 16 MiB each. Their paths
identify the gzip payload, and the browser checks each shard against the
revalidated manifest before feeding it to the WASM compiler. Transfer progress
uses the compressed byte count, not an estimate based on the decoded size.

```sh
python examples/web/package-pages.py build-web/examples/web/site dist \
  --threaded-site build-web-mt/examples/web/site
wrangler pages deploy dist --project-name generativeqc --branch master
```

The Web workbench Pages workflow builds and runs Node + Chromium smoke tests on
pull requests, published releases, manual dispatch, and `master` pushes affecting
`examples/web/`, web bridge headers, `CMakeLists.txt`, or the workflow itself.
It always uploads a `generativeqc-pages` artifact. Production deployment on
`master` and releases runs automatically whenever both `CLOUDFLARE_ACCOUNT_ID`
and `CLOUDFLARE_API_TOKEN` repository secrets are configured (set repository
variable `CLOUDFLARE_PAGES_DEPLOY=false` to pause production deploys without
removing secrets, or `true` to make missing secrets fail the job). A manual
dispatch on a non-master branch only builds and verifies an artifact. The manual
CLI path does not require these GitHub settings.

## Verification

```sh
node examples/web/wasm-smoke.mjs
# Larger screened-direct energy regression (150 Cartesian AOs):
node examples/web/wasm-direct-smoke.mjs
# Compact, slower screened-direct energy benchmark (166 Cartesian AOs):
node examples/web/wasm-direct-smoke.mjs build-web/examples/web/site compact
# With the site being served and Playwright installed, exercise real OPFS:
GQC_WEB_URL=http://127.0.0.1:8765/ node examples/web/wasm-direct-smoke.mjs build-web/examples/web/site compact
# Repeat with GQC_WEB_ERI_SCRATCH=off for the same-engine control.
node examples/web/eri-scratch-smoke.mjs
node examples/web/vibration-smoke.mjs
# To also test in-browser play/stop, set GQC_WEB_URL to the served build.
# With Playwright and Chromium installed, and the site being served:
node examples/web/browser-smoke.mjs
```

The browser smoke test can also use an absolute `PLAYWRIGHT_MODULE` and
`CHROMIUM_PATH`. Set `GQC_WEB_SCREENSHOT` to capture its converged water calculation.
Set `GQC_WEB_PACKAGE=1` to test a served Pages package, including shard corruption
and retry. Set `GQC_WEB_FULL_NATIVE_CATALOG=1` for a build that includes the
separately reviewed native functional and analytic-force expansions.
