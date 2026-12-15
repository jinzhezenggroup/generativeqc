# Third-party notices

## Bundled Gaussian basis catalog

The data in `data/basis_pack.json`, also compiled into the
native library and command-line executable, is derived from MolSSI Basis Set
Exchange.
The source pack records its upstream version. See the
[generated Gaussian basis catalog](docs/reference/basis_catalog.md) for the
full list and element coverage. Its BSD-3-Clause license is retained in
`LICENSES/bse-data-BSD-3-Clause.txt` and installed with every native SDK/CLI
build under
`share/generativeqc/licenses/` (or the configured CMake data directory).

## Native CLI metadata and archive dependencies

The native executable uses JSON for Modern C++ (nlohmann-json) headers under
the MIT license, retained in `LICENSES/nlohmann-json-MIT.txt` and installed
with native CLI notices. Python wheel builds declare a pinned header-only
build dependency; installed runtime commands do not import that package.

OpenSSL Crypto supplies SHA-256 and libarchive supplies checked ZIP I/O.
Native SDK builds link the platform's development/runtime packages. Wheel
repair may retain these shared libraries and their transitive dependencies;
redistributors must retain the license notices of the exact packages bundled,
including the version-specific OpenSSL license and libarchive notices.

## Implib.so

GenerativeQC vendors the Implib.so generator/templates under `cmake/3rdparty/implib/`
for provider-free CUDA wheel linking. Upstream: https://github.com/yugr/Implib.so.
The vendored files are MIT-licensed, Copyright (c) 2017-2023 Yury Gribov; see
`LICENSES/implib-MIT.txt`. The source snapshot and digests are recorded in
`cmake/3rdparty/implib_manifest.json`.

The generated trampoline objects are compiled into `libgenerativeqc.so` and lazily
resolve CUDA runtime, cuBLAS, and cuSOLVER provider SONAMEs at execution time.
The NVIDIA provider shared libraries themselves are not redistributed in the
GenerativeQC wheel.

## Scientific regeneration source snapshots

The source registry in `upstream/manifest.json` pins the exact upstream files used
for scientific provenance and deterministic regeneration. Only source bytes
needed directly by normal compiler/catalog development are checked in under
`upstream/<provider>/<revision>/`: the admitted Libxc closure and the
DFT-D4/simple-DFTD3 parameter catalogs. Larger or qualification-only upstream
implementation sources (DFT-D4 reference files, EEQ support sources,
simple-DFTD3 gCP sources, and the GPU4PySCF Rys table) remain hash-pinned
remote file sets and are materialized explicitly for maintainer regeneration.
Their SPDX identities remain recorded in the registry and retained license files.

## Native GFN2 runtime provenance

`src/xtb/native/` contains GenerativeQC adaptations of the pinned xTBloom GFN2
runtime. Its original GPL-3.0-or-later license, scoped CUDA/MKL permission and
third-party notices remain in that directory. See
`src/xtb/native/CUDA_SOURCE_PROVENANCE.json` for the CPU/CUDA source revisions
and adapted CUDA source hashes. Native identity and compiler replacements do
not remove the attribution or change the licenses of retained source/data.
The shared prepared provider-handle lifecycle in
`src/solver/cuda/symmetric_eigen_handles.cpp` and workspace preparation in
`src/solver/cuda/symmetric_eigen_workspace.cpp` also consolidate lifecycle and
workspace-sizing code from that adaptation. The original GPL-3.0-or-later and scoped additional
permission remain applicable to the xTBloom portions; this ownership cutover
does not relicense them.
The shared CPU ABI, provider loader/primitive bindings in `src/tensor/cpu/`
and prepared spectral work/submission in `src/solver/cpu/symmetric_eigen.hpp`
likewise retain the original attribution and scoped additional permission for
portions consolidated from the embedded runtime.

The CPU Johnson-Broyden plan, binding, state and transaction owner in
`src/solver/cpu/johnson_broyden.hpp` and
`src/solver/cpu/johnson_broyden.cpp` retains the same xTBloom attribution and
scoped CUDA/MKL linking permission. The frozen migration reference under
`tests/native/fixtures/johnson_prechange_3b97c234/` retains that attribution as
test-only code. This ownership extraction does not change the applicable
license terms or the scope of the linking permission.

## xTBloom D3 qualification baseline

The repository-only D3 tools under `tools/generativeqc_d3/native/` adapt GPL-3.0-or-later
code from xTBloom commit `2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`.
The exact pinned GFN1/D3 source identities and remote URLs are registered in
`upstream/manifest.json`; normal builds consume the deterministic compact
`data/parameters/d3_production.bin` product instead of a checked-in xTBloom
source tree. Implementation source hashes and the derived covalent-radii
identity are recorded in `manifests/xtbloom-d3.json`. The original CUDA/MKL additional permission and
relevant LGPL/Apache license texts are retained under `LICENSES/`.
The D3 tables derive from simple-dftd3 v1.4.0 (LGPL-3.0-or-later); the extracted
covalent radii retain the source's LGPL-3.0-or-later AND Apache-2.0 provenance.
No xTBloom/simple-dftd3 binary or runtime dependency is added. The pinned data
needed by compiler/runtime provenance are packaged as GenerativeQC wheel assets.

## xTBloom / DFT-D4 molecular qualification baseline

`src/dft/dispersion/d4_reference.hpp` and `tools/parameters/generate_d4.py`
are adapted from xTBloom commit `2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`
(`src/model/gfn2/d4.cpp`, `src/backends/cuda/gfn2_d4.cu`, and the parameter
exporter), under GPL-3.0-or-later. The original narrowly scoped CUDA/MKL
additional permission is retained verbatim in
`LICENSES/xtbloom-CUDA_MKL_LINKING_EXCEPTION.txt`; it is not a blanket
relicensing of GenerativeQC or third-party data. Source hashes and scope are recorded
in `src/dft/dispersion/xtbloom_manifest.json`.

The generated GFN2-D4 reference data in `src/dft/dispersion/d4_data.hpp`
is derived from DFT-D4 commit `6e1f59c3f39d919a2dbef0601d2576727c8b30e8`,
under LGPL-3.0-or-later. See `d4_manifest.json` and `d4.NOTICE` in the same
directory, plus `LICENSES/dftd4-COPYING.txt` and
`LICENSES/dftd4-COPYING.LESSER.txt`. The retained mctc-lib constant/provenance
record has its Apache-2.0 notice in `LICENSES/mctc-lib-LICENSE.txt`.

This DFT-D4 qualification migration itself imports no xTB Hamiltonian or SCC
runtime; independent upstream tools are used to generate its test fixtures.

## Pinned dispersion parameter catalogs

The repository-only snapshots under `upstream/simple-dftd3/` and
`upstream/dftd4/` retain the upstream damping-parameter tables used to
generate GenerativeQC's static method catalog. The simple-dftd3 snapshot is pinned to commit
`41d5a07b98ce15e97bec7a1815869725f6c7b0c2`; the DFT-D4 snapshot is pinned
to commit `82fbaf41724ab9a3c0a38ddc978ad0c38c4659b4`. Both are
LGPL-3.0-or-later data/code distributions; the corresponding license texts
already retained under `LICENSES/` apply. Exact source paths, revisions and
SHA-256 digests are recorded in
`tools/parameters/dispersion_parameter_sources.json`.

These snapshots are development-time generation inputs only. Production
GenerativeQC does not import, execute, or dynamically read simple-dftd3 or DFT-D4;
the generated Python/C++ parameter constants remain runtime-self-contained.
For D3, the generated catalog intentionally projects the upstream BJ pair
parameters to GenerativeQC's currently validated two-body model with `s9=0`;
upstream ATM availability is not claimed as a production D3 capability.

## r2SCAN-3c basis and gCP qualification data

The canonical H-Ar def2-mTZVPP snapshot shipped under
`python/generativeqc/data/r2scan3c/` is generated offline from MolSSI Basis Set
Exchange commit `4adaf1372c7101620ca1a9f3130be9ae97fb8f30`. The exact source
export, content identity, and supported-element domain are recorded in
`manifests/r2scan3c/manifest.json`; the BSE BSD-3-Clause text is retained as
`LICENSES/bse-data-BSD-3-Clause.txt`.

The repository-only gCP qualification data and CPU/native reference providers
are derived from the documented equations and parameter tables in simple-dftd3
commit `41d5a07b98ce15e97bec7a1815869725f6c7b0c2`, licensed
LGPL-3.0-or-later. Exact source hashes are recorded in the same manifest and
the upstream GPL/LGPL license texts are retained in
`LICENSES/simple-dftd3-COPYING.txt` and
`LICENSES/simple-dftd3-COPYING.LESSER.txt`. No simple-dftd3 binary or runtime
dependency is added. The embedded MB16-43/06 qualification geometry is from
mstore commit `a9070de01ad67e0539edc87c29ab048a60381a74` under Apache-2.0;
see `LICENSES/mstore-Apache-2.0.txt`.

## xTBloom GFN2-xTB runtime bootstrap

GenerativeQC retains a reviewed source snapshot of xTBloom commit
`5a67cc59ace94c8296e873503b2ae1298e7c2861` (introduced in issue #560) under
`src/xtb/native/` for the production GFN2-xTB SCC/runtime boundary:
intrinsic-basis integrals, H0, ES2/ES3/AES2, generalized eigensolution,
occupations, Mulliken/multipole state, SCC mixing, repulsion, self-consistent
D4, spin terms, total energy, and analytic nuclear forces. GenerativeQC compiles the required common/GFN2/CPU-runtime sources from that
snapshot into `libgenerativeqc`. Native non-wheel CUDA builds additionally use the
GFN2-only CUDA cohort from xTBloom commit
`3c21f50195389b093941eb5ed6f1143b8802f96e`, selected from the repository
state immediately before production GFN1 CUDA execution was integrated. The
cohort reuses GenerativeQC's canonical packed D4 tables and carries the narrow
correctness backport from xTBloom #487 that passes CUDA kernel descriptors by
value rather than launcher-stack reference.
`src/xtb/native/CUDA_SOURCE_PROVENANCE.json` records the exact source
set and per-file upstream/vendored hashes. No GFN1 runtime is compiled or
admitted, and CUDA wheel admission remains separate from native SDK builds. The former broad
xTBloom subproject is not restored, and an installed xTBloom library or
executable is not a runtime dependency. Its GPL-3.0-or-later terms, additional
CUDA/MKL permission, full third-party notices, and retained license texts ship
with the source/wheel legal material.

Linux wheels use xTBloom's reviewed private `scipy-openblas32==0.3.34.0.0`
LP64 LAPACKE/CBLAS provider boundary. A tiny sibling shim gives auditwheel one
content-qualified dependency edge; repair vendors and collision-renames the
OpenBLAS cohort into the GenerativeQC wheel. `scipy-openblas32` is a build input only,
not an end-user Python runtime dependency.

Compiler-generated GFN2 scientific modules (coordination and repulsion, S/D/Q
primitives, electronic pair Hamiltonian, ES2/ES3/AES2, H0, and spin terms,
originally planned under #504/#505) are integrated into the production CPU and
CUDA GFN2 paths, while the GenerativeQC-owned SCC/runtime boundary in
`src/xtb/native/` remains (see `docs/developer/xtb_native_ownership.md`).

## GPU4PySCF-aligned MD Coulomb engine

The compact MD radial lowering in
`python/generativeqc_compiler/integral/md_j_engine_cuda.py` and its generated
CUDA header adapts the Apache-2.0 GPU4PySCF MD engine, Copyright 2021-2025
The PySCF Developers. All Rights Reserved. The pinned source is
`pyscf/gpu4pyscf@9af748a71ca8f4881c604332c2f0cc1632e033ac`; source paths and
hashes are in the `gpu4pyscf-md-j` entry of `upstream/manifest.json`.

The modification notice in both generator and emitted header identifies the
compact dependency-ordered lowering, retained GenerativeQC Boys implementation,
and explicit density/symmetry compatibility adapter. Native scheduling follows
the upstream decontracted pair/Hermite/hierarchy dataflow while retaining
GenerativeQC's exact public-AO screening and bounded native ownership. No
GPU4PySCF or PySCF runtime dependency is introduced into production.

The complete Apache-2.0 license is retained in
`LICENSES/gpu4pyscf-Apache-2.0.txt`, distributed in wheels and native SDK/CLI
installs. The pinned upstream tree has no NOTICE file; this attribution is
GenerativeQC's notice, not an invented upstream NOTICE. The overall project
continues to be distributed under GPL-3.0-or-later.

## Treutler/Lebedev/NWChem quadrature tables

`python/generativeqc_compiler/dft/data/treutler-lebedev.json` retains numeric
Lebedev symmetry-orbit coefficients, Treutler element factors, Bragg radii and
radial/angular level tables extracted from PySCF 2.14.0. The input file SHA-256s
and upstream version accompany the tables; `tools/import_pyscf_grid_tables.py`
is the explicit maintenance importer. Production uses local tables and native
or generated arithmetic, without a PySCF/GPU4PySCF runtime dependency.

PySCF: Copyright 2014–2024 The PySCF Developers. Apache License 2.0;
see [license](LICENSES/pyscf-Apache-2.0.txt) and
[upstream notice](LICENSES/pyscf-NOTICE.txt). The numerical coefficients have
been reorganized into symmetry orbits and independently expanded by this
project; upstream implementation source is not executed in production.

The Lebedev data originate with Dmitri Laikov, translated by Christoph van
Wuellen and subsequently by Gerald Knizia, as credited in PySCF's
`dft/LebedevGrid.py`. The original distribution was made publicly available
with Laikov's permission. Please cite V. I. Lebedev and D. N. Laikov,
“A quadrature formula for the sphere of the 131st algebraic order of accuracy,”
*Doklady Mathematics* **59**(3), 477–481 (1999), when using these grids.
Treutler radial quadrature: O. Treutler and R. Ahlrichs,
*Journal of Chemical Physics* **102**, 346–354 (1995).

## Psi4 Slater-geminal fit coefficients

The six Gaussian exponents and coefficients that fit the Slater-type F12
geminal in `src/integrals/f12_geminal.hpp` and the test fixture
`tests/reference_data/f12/psi4_geminal_coefficients.json` are the values of
`MintsHelper::f12_cgtg` in Psi4 1.11 (https://github.com/psi4/psi4),
Copyright (c) 2007–2026 The Psi4 Developers. Psi4 is licensed under the GNU
Lesser General Public License, version 3; its license texts are retained in
`LICENSES/psi4-COPYING.LESSER.txt` and `LICENSES/psi4-COPYING.txt` and
included in wheel and native archive distributions. The twelve numbers are
used unchanged; at run time the exponents are multiplied by the square of the
Slater exponent and, for the second normalization convention, the coefficients
are divided by it.

## Test-embedded Basis Set Exchange excerpts (F12 contracted fixtures)

`tests/reference_data/f12/libint_contracted_full_shells.json` embeds small
basis-function contraction excerpts from `cc-pVDZ-F12` and `aug-cc-pVTZ-RI`
(H, O) from the MolSSI Basis Set Exchange under BSD-3-Clause; the license is
retained in `LICENSES/bse-data-BSD-3-Clause.txt`.

## Bundled heavy-element ECP basis packs

`python/generativeqc/data/ecp/{def2-svp,def2-tzvp,lanl2dz}.json` and
`python/generativeqc/data/ecp/manifest.json` are derived offline from the
MolSSI Basis Set Exchange (v0.11, BSD-3-Clause) via
`tools/import_bse_ecp_pack.py`; the license text is retained in
`LICENSES/bse-data-BSD-3-Clause.txt`.

## Pinned `simple-dftd3` / `mctc-gcp` geometric counterpoise profiles

`tools/parameters/gcp_profiles.json` and the corresponding entries in
`python/generativeqc_compiler/method/method_parameters.json` are derived
offline from `dftd3/simple-dftd3` commit
`41d5a07b98ce15e97bec7a1815869725f6c7b0c2` (LGPL-3.0-or-later) via
`tools/parameters/import_mctc_gcp_profiles.py`, registered in
`upstream/manifest.json`.

## Pinned `tblite` xTB and implicit-solvent parameter snapshots

`tools/parameters/tblite_parameters.json` and the bundled continuum-solvent
and atomic cavity-radius registry in
`python/generativeqc/data/solvation/solvents.json` are derived offline from
`tblite/tblite` commit `9cc26b019710cc188ed341e3da27e39e788b4ac0`
(LGPL-3.0-or-later) via `tools/parameters/import_tblite_parameters.py` and
`tools/parameters/import_solvation_parameters.py`. No `tblite` runtime library
is linked or imported.

## NIST CODATA 2022 constants and NIST/IUPAC atomic weights & isotopes

- `python/generativeqc/data/constants_codata_2022.json` and
  `include/generativeqc/constants.hpp` are derived from the official NIST
  CODATA 2022 fundamental physical constants table (`allascii.txt`, U.S.
  Government Public Domain).
- `python/generativeqc/data/isotopes_nist.json` and `src/molecule/isotopes.hpp`
  combine NIST SRD144 nuclide masses via `MolSSI/QCElemental` commit
  `90fda8fa100444da90b47c316a600130af3f1dc4` (BSD-3-Clause / NIST Public Domain)
  with IUPAC CIAAW standard atomic weights via `PySCF` v2.14.0
  (`pyscf/data/elements.py`, Apache-2.0, `LICENSES/pyscf-Apache-2.0.txt`).
