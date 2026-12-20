# Building GenerativeQC

This page collects source-build, CUDA toolchain, generated-AOT, and native SDK
details. For ordinary Python use, start with the [installation guide](../user/installation.md).

## Requirements

Source builds require CMake 3.24+, a C++20 compiler, and Python 3.10+ because
repository code generation currently runs at build time. CUDA builds additionally
require the supported CUDA toolchain; the current production configuration uses
CUDA 12.9.

An installed native SDK/runtime does not require Python. Ordinary built-in
calculations are AOT-first. Explicit runtime JIT/autotuning requires the
documented NVCC/PTXAS developer toolchain.

## Python build from source

`scikit-build-core` drives CMake and bundles the native library into the
installed package:

```bash
python -m pip install .
```

Force a CPU-only Python build with:

```bash
GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install .
```

For a CUDA build, set `CUDACXX` to the desired NVCC and select the target
architecture, for example `GENERATIVEQC_CUDA_ARCHITECTURES=89` for Ada. Targets
without a tuned or explicitly compatible shell profile automatically use the
portable CUDA implementation. `CMAKE_ARGS="-DGENERATIVEQC_AOT_PROFILE=portable"`
forces that implementation even when a tuned profile is available.

The source-tree Python interface finds `build/libgenerativeqc.so`
automatically. An installed wheel loads its bundled library first;
`GENERATIVEQC_LIBRARY` remains the explicit override for a different
development or benchmark build.

Library discovery follows that precedence lazily on every load; an existing
explicit override avoids scanning lower-priority wheel and build locations.
Linux CUDA provider discovery skips directory scans only when every curated
SONAME group has a retained successful handle. Missing or unloadable groups
are retried on later calls. Native ABI binding, CUDA device facts and local
profile selection are still evaluated per load.

Linux CUDA wheels keep NVIDIA user-space provider DSOs outside
`libgenerativeqc.so`, but declare the reviewed CUDA 12 `nvidia-*` packages as
runtime dependencies because NVCC registration runs when the CUDA-bearing native
library is loaded. The NVIDIA kernel driver remains system-owned. See the
[CUDA wheel decision note](../../.agents/notes/implemented/architecture/2026-09-18-provider-free-cuda-wheels.md)
for the retained provider boundary and fallback rationale.

To build a Linux CUDA wheel with the native DFT Hessian and HVP, enable the
same linked inventory used by the [native CLI](../user/native_cli.md#compiler-ad-dft-hessian-and-hvp):

```bash
GENERATIVEQC_CUDA_ARCHITECTURES=120 python -m pip wheel --no-deps \
  --config-settings=cmake.define.GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON .
```

When `GENERATIVEQC_HESSIAN_AOT_INVENTORY` is empty, `GENERATIVEQC_HESSIAN_AOT_PROFILE`
selects between the default `full` closure (`max-angular=3`,
`max-auxiliary-angular=4`) and the opt-in `slim` closure (`max-angular=2`,
`max-auxiliary-angular=3`, factorized full + `erf` DF, covering `s/p/d` basis
sets such as `def2-SVP` with ~3.5x fewer translation units). Combine
`GENERATIVEQC_HESSIAN_AOT_PROFILE=slim` with
`GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS=ON` for compact single-architecture
Hessian AOT builds:

```bash
GENERATIVEQC_CUDA_ARCHITECTURES=120 \
GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON \
GENERATIVEQC_HESSIAN_AOT_PROFILE=slim \
GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS=ON \
python -m pip wheel --no-deps .
```

Choose the architecture for the execution device. The option is off by
default. Both the wheel library and the installed CLI resolve CUDA providers
at runtime; the build does not link the provider DSOs. Run the installed
Python `Calculator` and CLI from outside the source tree to qualify a wheel,
without setting `GENERATIVEQC_LIBRARY` to a development build. For the native
CLI, the CUDA runtime libraries must be visible to the dynamic loader (for
example through `LD_LIBRARY_PATH` when installed outside system paths).

## Native CMake builds

For native development and benchmark builds, configure CMake directly:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
```

For CPU-only development:

```bash
cmake -S . -B build -G Ninja -DGENERATIVEQC_ENABLE_CUDA=OFF
cmake --build build -j10
```

## CUDA build profiles

`cuda-dev-fast`, `cuda-release`, and `cuda-release-cli` never pin a CUDA GPU
architecture. Select the target at configuration time. The development preset
uses portable kernels and compile-oriented NVCC settings; release builds use
production optimization and `auto` AOT selection (qualified tuned kernels when
available, portable fallback otherwise). The development and library-release
presets leave CUDA compile parallelism to the build tool. For example, build for an Ada GPU with:

```bash
cmake --preset cuda-dev-fast -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build --preset cuda-dev-fast
```

The fast development preset skips the automatic Libxc CUDA catalog and its
generated force bindings. To work on the catalog in a development build, add
`-DGENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON` at configuration time.
Use `cuda-release` with the same target option for performance measurements.
`cuda-release-cli` inherits `cuda-release`, enables the monolithic standalone
CLI (`GENERATIVEQC_MONOLITHIC_CLI=ON`, `GENERATIVEQC_BUILD_CLI=ON`,
`GENERATIVEQC_BUILD_TESTS=OFF`), enables host precompiled headers
(`GENERATIVEQC_ENABLE_CXX_PCH=ON`), pins `GENERATIVEQC_COMPILER_CACHE=ccache`,
and sets bounded compile job pools (`GENERATIVEQC_CUDA_COMPILE_JOBS=3`,
`GENERATIVEQC_AOT_COMPILE_JOBS=2`). CI passes
`-DGENERATIVEQC_ENABLE_CXX_PCH=OFF` on top of `cuda-release-cli` so repeated
builds achieve strict `ccache` hits without PCH invalidation. For
reproducibility, a compatible device may opt into its measured profile with
`-DGENERATIVEQC_AOT_PROFILE=sm_120`; this is an architecture-specific
optimization argument, not a separate build preset.

CUDA CLI installation writes `share/generativeqc/native-cli-build.json` from
the resolved CMake compiler version and architecture list. `tools/package_native_cli.py`
requires this file: archive names use the recorded CUDA major/minor version and
every requested architecture, including `-real`/`-virtual` suffixes. Packaged
`build-metadata.json` retains the full compiler version and the ordered
`cuda_architectures` list in CMake notation. Packaging never probes a GPU or
substitutes the CI machine's target. Missing/unresolved build metadata, a
package/build version mismatch, or a non-NVIDIA/non-Linux-x86_64 build is an error.
This records build intent, not numerical or performance qualification on each GPU.

By default, `GENERATIVEQC_CUDA_COMPILE_JOBS` is empty, so native CUDA and
generated AOT compilation follow the build tool's normal parallelism (for
example, `ninja -jN`). Set it only when a memory-constrained host needs a
separate CUDA compiler cap. When that native limit is set, generated AOT work
shares it by default. Set `GENERATIVEQC_AOT_COMPILE_JOBS` only when an
independent AOT cap is desired; explicit limits should match the build host's
available memory.

The fast preset uses bounded NVCC split compilation for native and generated AOT
kernels. The release preset keeps split compilation disabled by default.

Linux NVIDIA builds default to `GENERATIVEQC_PRUNE_CUDA_ARCHIVES=ON`.
The private Direct, GFN2 and native stationary archives first complete their own
device links. The Python stationary-force bundle uses the same device-closed
archive ownership before linking `libgenerativeqc_stationary_force.so`. It links
the shared s/p and s/p/d primitive inventories once each. Individual profile
and domain manifests bind the shared binary hash to distinct force entry points.
`nvprune` then creates separate host-link copies without the resolved relocatable
device inputs, preserving all requested executable cubins, PTX and registration
wrappers. Original archives remain available for device linking and incremental
builds. This changes packaging, not mathematical kernels or architecture coverage.
Set the option to `OFF` to retain the complete archives in final binaries.
Other backends, or toolkits without `nvprune`, retain the original archives.

Linux x86-64 provider-free CUDA wheels place device-image sections after host
code and data using `cmake/cuda_wheel_payload.ld`. This keeps host PC-relative,
GOT and TLS references within the small code model's range even when the image
matrix exceeds 2 GiB. Small registration wrappers remain near host data; all
executable images, PTX and retained relocatable images remain present. The script
applies only to the final host link, with no compression or device-link change.
Configuration requires a linker with `INSERT` script support (GNU ld or lld).

CUDA builds compile the entire structurally representable automatic Libxc XC
catalog by default. In development builds, set
`GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=OFF` to omit it or provide a nonempty
`GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` list to build a subset. Existing
CMake caches retain any prior AOT choice. The distributable `cuda-release-cli`
preset explicitly enables AOT and leaves the selection empty (full catalog).
Release CI compares the dispatch cases against the live structural registry;
a partial release bundle fails the build. Build contents do not confer
scientific qualification or imply support for all derivatives.
The default `GENERATIVEQC_STATIONARY_AOT_PROFILES=auto` includes the matching
RKS/UKS analytic-force bindings for the automatic point catalog, including
range-separated and VV10 recipes. An explicit stationary profile subset can
leave a linked point usable for energy without admitting forces.


`GENERATIVEQC_ENABLE_CXX_PCH=ON` is an opt-in clean-build experiment that
precompiles only stable standard-library headers for host C++ sources; CUDA
translation units remain outside that PCH. Keep it off with the default compiler
cache workflow unless the cache has been explicitly configured for PCH support.

## CUDA architecture and AOT profiles

NVIDIA builds can opt into `GENERATIVEQC_COMPRESS_CUDA_FATBINS=ON` (default `OFF`). The legacy
fatbinary compressor stores cubin/PTX images compactly during compilation and
device linking, including optional AOT libraries. It preserves the architecture
inventory and executable code. Set the option to `OFF` to restore the toolchain's
storage defaults. This reduces installed size, not mathematical compilation
work; image decompression contributes to first-load latency, so enable it only
after qualifying cold as well as warm endpoints for the intended workload. The newer
`--compress-mode=size` format is not selected, since it requires drivers from
CUDA 12.4 or later independently of CUDA minor-version compatibility.

CUDA 12.9 can build portable generic binaries for `80`, `86`, `89`, `90`, and
`100`. Only `sm_120` currently has a measured generated-shell profile. The
`auto` mode selects an exact or explicitly compatible profile first, then the
portable CUDA implementation, including generated value-only Rys J/K coverage.
The fallback retains portable, untuned metadata; see the
[shell-codegen profile contract](shell_codegen.md) for coverage and fallbacks.
Explicit incompatible profile requests and invalid or ambiguous manifests
remain errors.

`auto` is build-time selection, not runtime autotuning. The advanced
`GENERATIVEQC_AOT_PROFILES` list accepts explicit per-target entries, for example
`-DGENERATIVEQC_AOT_PROFILES="sm_80=portable;sm_90=portable;sm_120=auto"`.
Each target override supersedes the global `GENERATIVEQC_AOT_PROFILE` value;
duplicate overrides (including a legacy `sm_120` entry combined with
`sm_120=...`) and overrides without a compile target are errors. Legacy exact
`sm_XX` entries still select that target's profile; a bare named/portable entry
still requires one compile target. Both primary and derivative generators use
the same normalized override contract. Image suffixes such as `120-real` and
`120-virtual` control NVCC images independently of these profile choices.

The generated `production_shell_kernels/generativeqc_aot_build_policy.json`
records each target's requested/resolved profile and request origin, supplied
CUDA images, compiled consumer/route masks, default preference masks, and
packaging and native force execution policies (sidecar schema version 2).
No recorded image means the caller did not supply image
provenance; the generator does not infer an executable image from a profile.
Compiled masks precede environment, actual-device resource, precision and
workload admission. A profile name is neither mathematical capability nor a
scientific/performance qualification receipt.

Custom schema-v2 manifests independently declare `packaging.fock_variants`,
`packaging.derivative_shells`, `prefer_rys_task_fock`, scoped class preferences
and `force_policy`; see the [production policy contract](shell_codegen.md).
No policy is inferred from `kind`, `tuned` or `portable`. The repository manifest
explicitly retains the existing target choices. A family may be compiled without
being preferred, and a portable profile may explicitly opt into a family and its
preference for a qualified experiment. These controls do not qualify a new target
or promote a global default. Force-portable affects these shell bundles, not
every architecture-specialized CUDA subsystem.

The shared native direct-integral archive disables ptxas optimizer constants to
keep its device-linked recurrence graph within the compiler constant-bank limit.
This is scoped to that archive; independently compiled CUDA kernels retain their
normal compilation policy.

A distributable fat binary automatically uses portable kernels for untuned
targets and the measured profile for `sm_120`:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc \
  -DGENERATIVEQC_CUDA_ARCHITECTURES="80;90;120"
```

Use `-DGENERATIVEQC_ENABLE_AOT_SHELLS=OFF` to omit generated shell bundles
entirely, including derivative-shell packages explicitly enabled by a custom
manifest. This global disable overrides per-profile packaging policy;
portable profile metadata alone does not mean that its registry is empty.
Use `-DGENERATIVEQC_AOT_PROFILE=portable` to explicitly select the
generic CUDA path for every target, including measured architectures.

Profile identity is not generated-shell coverage. The existing
`generativeqc_cuda_tuning_device` probe (Python: `profiles.probe_device`)
reports the actual device SM, `official_profile`, `tuned`, `portable`,
`compatible`, and `registry_status` separately:

- `matched`: an exact device-SM kernel set exists, including a forced-portable
  set on SM120. Its generated inventory may still be empty or restricted.
- `no_matching_kernel_set`: shell AOT is present but no compiled set matches
  the visible device SM. `generic_cuda` selects the bounded native fallback;
  executable PTX or SASS alone does not supply an application registry match.
- `aot_disabled`: shell bundles were omitted at build time; generated masks
  are zero and the bounded native fallback remains available.

The probe's `enabled_force_shell_class_mask`, `enabled_fock_shell_class_mask`,
and `enabled_mixed_fock_shell_class_mask` are the selected registry's exact
class masks after the corresponding `GENERATIVEQC_AOT_*_SHELL_CLASSES`
environment filters. A matched registry with zero enabled coverage is distinct
from an unmatched or disabled registry. These masks do not replace additional
consumer-specific resource, precision or workload admission checks, nor do
they establish numerical or performance qualification. Rebuild native clients
against the current full tuning descriptor when updating this pre-release API.

The same probe exposes enabled Rys-value, K-block, Rys-task, shared-Rys x/y and
weighted-Z route masks separately from `preferred_streaming_fock_shell_class_mask`
and `preferred_rys_task_fock_shell_class_mask`. Preferences are intersected with
enabled primary coverage. `available_shared_rys_xy_streaming_fock_shell_class_mask`
also applies that companion's actual-device resource check; other consumer
admission conditions still apply. These are diagnostic snapshots, not cached
admission decisions or new hardware compatibility requirements for local profiles.

Derivative shell registries follow the same target/profile mapping, including
custom manifests. Portable targets and builds with shell AOT disabled retain
the bounded native derivative route. They do not inherit `sm_120` package
metadata or schedules.

## Compiler cache, generated shards, and compile units

For calculation-time module triggers and the distinction between packaged AOT,
Python artifacts and compiler caches, see the
[runtime compilation inventory](../maintainer/runtime_compilation.md).

Builds automatically prefer `sccache` and fall back to `ccache` when either
is on `PATH`. Runtime JIT compilation uses the same precedence on artifact
cache misses and refuses to start an uncached compiler process. `sccache` is a
base Python dependency so a normal `pip install generativeqc`
provides the preferred launcher on supported wheel platforms; a system `ccache`
remains the fallback. An already valid JIT artifact can replay without either
launcher because no compilation is performed.

Runtime sccache requires version 0.16.0 or later and uses a private foreground
server for each finite compiler invocation. Server startup, compilation and
cleanup share the invocation deadline; its compiler children are terminated
without stopping other invocations or the user's shared sccache server. These
private workers lease separate persistent JIT cache slots under
`$XDG_CACHE_HOME/generativeqc/sccache-jit` (default `~/.cache` for the cache home).
`GENERATIVEQC_JIT_SCCACHE_ROOT` can relocate this exclusively owned pool; keep it
outside the shared sccache cache tree. Sequential calls reuse the lowest free
slot, while concurrent calls receive independent stores. Disk-cache environment
options such as `SCCACHE_CACHE_SIZE` apply per slot; the shared configuration
file's `[cache.disk]` policy is not inherited by this separate JIT disk pool.
Configured remote cache backends remain available. Distributed sccache compilation
is refused because remote compiler processes cannot be owned by the local timeout.
An older or unusable sccache executable falls back to verified ccache.

Override native CMake builds with `-DGENERATIVEQC_COMPILER_CACHE=off` or an
explicit executable. That CMake-only escape hatch does not weaken the runtime
JIT requirement.

Generated CUDA is split into eight stable shards by default. Tune this with
`-DGENERATIVEQC_AOT_SHARDS=N` when local compile parallelism or memory is
limited. Stable virtual slots preserve the historical 1/2/4/8-shard assignment
while allowing larger counts such as 12 or 16 to use additional compile buckets.
The base shard map is versioned and based on measured shell-class compile cost,
so manifest insertion/removal does not move unrelated classes. Identical
generated bytes retain their timestamps and compiler-cache keys.

Development builds may set `-DGENERATIVEQC_AOT_UNIT_MODE=class` to expose one
object target per manifest shell class; release presets retain
`stable-shards`.

## Device linking and split compilation

NVIDIA builds device-link a small native direct-integral archive so its launch
owners share retained numerical functions. The angular-force owner retains
whole-program compilation to preserve its launch-bound register ceilings.
Generated kernels and unrelated SCF/DF owners keep independent compilation.

Set `-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=OFF` to compare standalone direct
modules. CuMetal and non-NVIDIA compilers use that standalone path
automatically. Whole-library separable compilation remains optional through
`-DGENERATIVEQC_CUDA_SEPARABLE_COMPILATION=ON`. The requested
`120-real`/`120-virtual` suffix is retained for NVCC while profile directories
continue to use the canonical `sm_120` identity.
Requesting both suffixes retains both SASS and PTX in that target; list order
does not select which image survives. An unsuffixed numeric architecture already
requests both kinds.

Separate stationary AOT build directories can share generated scientific sources
by setting `-DGENERATIVEQC_STATIONARY_AOT_SOURCE_CACHE=/absolute/cache/path` to the
same directory. The default is empty (no persistent AOT source cache). This uses
the [bounded semantic source cache](stationary_cuda_diagnostic.md), separately
from sccache/ccache and from architecture-specific build objects. It covers the
shared s/p primitives, s/p/d shards, legacy wrappers and native scientific
wrappers. It does not cache native binding metadata or installed manifests.
Cache hits retain generator/asset dependency checks and source integrity checks;
corruption fails the build. CMake tracks the full recipe dependency closure even
when a hit avoids importing a lowering module. CUDA wheel CI enables this
source-only cache with an exact science-input key, independently from the
NVCC object cache. The primary CUDA compile gate and native CLI build also
share checked semantic sources across their separate build directories;
their compiler flags, binary identities and required checks remain separate.
Missing source entries lower normally, while corrupt or incomplete entries
fail integrity validation. An uncached, build-local reference independently re-lowers
both primitive domains once for all installed AOT manifest validations; each
manifest still checks its wrapper and primitive source identity, final ELF
SHA-256 and target architecture. A source-cache hit never substitutes for this
independent verification.

Within one multiarch build, Stationary and DF shell sources are already generated
once and compiled for the requested architectures. Direct-shell profiles may
resolve different schedules per target, including a Fock companion selected
during force lowering, so their target-dependent source generation remains
separate. Cross-target reuse requires identical resolved lowering inputs.

For an offline census of Stationary geometry contracts and DF shell mathematics,
run `python tools/audit_aot_reuse.py --output /tmp/aot-reuse.json`. This reports
source/math equivalences and layout differences; it does not qualify shared
kernel dispatch or imply a runtime speedup.

For compile-only CUDA experiments,
`-DGENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS=N` enables NVCC split compilation of
the native direct kernel owners, while
`-DGENERATIVEQC_AOT_SPLIT_COMPILE_THREADS=N` does the same for generated AOT
owners. Both default to `1` because split compilation can change optimizer
resource choices; use the normal settings for performance and release binaries.

## CI feedback and full qualification

Pull requests and merge groups run the routine scientific and native test tiers
without Python coverage tracing or GCC coverage instrumentation. Scheduled and
manually dispatched CI runs retain full coverage collection and the exhaustive
`ci_nightly` oracle tier. Local pytest does not exclude that marker unless
explicitly requested. The native method-catalog comparison keeps representative
LDA/GGA/meta-GGA, hybrid, range-separated/nonlocal, spin, corrected-method and
backend-refusal checks routine; its complete catalog comparison and the complete
DF shell-unit regeneration/determinism replay run in full qualification.

Every Python shard preserves its JUnit timing report as a `pytest-timing-*`
artifact, including failed test steps when a report exists. Use these reports
to choose further reductions rather than raising timeouts or dropping numerical
acceptance gates. The resource-only CUDA jobs omit unrelated native test, CLI
and stationary-force targets during configuration; the full native library and
CLI compile gates still build their required production consumers.

## Prebuilt CUDA wheel coverage

The wheel workflow selects the architecture set by event and PR diff. Ordinary
wheel-scoped pull requests build `120` (SM120 only) with the same installed-wheel
smoke, payload, and linkage checks. PRs changing the wheel workflow, CUDA
architecture/toolchain/linker integration, NVIDIA host ABI or packaging build
scripts automatically require the full matrix before merging; missing PR diff
evidence fails the job. The base `CMakeLists.txt` and matrix selector are also
covered by the PR trigger. Master pushes, scheduled checks, and explicit
workflow dispatches always build the full matrix. Source changes outside the
wheel-specific PR paths continue to use the other CI workflows; maintainers
can dispatch a full wheel check explicitly when needed.

Only a successful full-matrix `master` push may publish a trusted compiler
snapshot. A single-architecture PR build cannot qualify or publish that
snapshot. The published release wheel must come from an accepted full-matrix
master/release build, not an ordinary PR artifact.

The full wheel matrix selects `80;90-real;120-real`: native images for `sm_80`, `sm_90`
and `sm_120`, plus `compute_80` PTX. The unsuffixed CMake target `80`
emits both native and virtual code; the other targets emit native code only.
Portable shell profiles remain available with the measured `sm_120` profile.
Every AOT manifest retains its own actual compiled code-object inventory;
profile-specific libraries are not required to contain the entire wheel matrix.
Independent source, binary-integrity, smoke and CUDA-linkage gates remain required.

NVIDIA can use a compatible cubin on the same compute-capability major version
with an equal or higher minor version (for example, `sm_80` on 8.6/8.9).
Other newer architectures may JIT the generic `compute_80` PTX when no compatible
native image is available, subject to the installed driver's PTX support and
compatible CUDA libraries. JIT adds first-use latency and does not establish
native-target performance parity or scientific qualification. This is forward,
not backward, compatibility: **SM 70/75 are not covered by this wheel**.
See [NVIDIA's compatibility rules](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)
and [CMake's real/virtual target semantics](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

The reduced matrix is a packaging/cost policy, not a claim of qualified execution
on every newer GPU. Existing archives explicitly named `sm120` remain
architecture-specific. Source builds can select a different deployment target.

## Install a native SDK/runtime

Install a configured native build into a relocatable prefix:

```bash
cmake --install build --prefix /opt/generativeqc
/opt/generativeqc/bin/generativeqc methods
/opt/generativeqc/bin/generativeqc run molecule.xyz --method gfn2-xtb --forces
```

The native executable links the installed `libgenerativeqc` through a
relocatable install RPATH and supports both basis-free methods (such as
GFN2-xTB) and Gaussian-basis HF/DFT calculations, including `run`, `hessian`,
and `hvp`; see the [native CLI guide](../user/native_cli.md).
