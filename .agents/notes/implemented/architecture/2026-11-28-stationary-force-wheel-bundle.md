# Decision: Device-link the packaged stationary-force inventory once

Status: implemented
Date: 2026-11-28

## Problem

The full-matrix qualification wheel built from `3b02ed28d` was 2,564,628,743
bytes. Its 32 standalone stationary-force libraries accounted for 1,099,994,886
compressed bytes. Each profile shared primitive **sources and objects** within
its angular domain, but the final device link embedded another copy of the
primitive inventory in every library. `cuobjdump` confirmed the repetition in
the executable SASS, not just in relocatable inputs.

## Decision

Publish one Python stationary-force DSO with one device link. Include each
primitive inventory once. Keep profile/domain wrappers in separate translation
units, with distinct host/device symbol namespaces and a v4 record for each
exact selection. The s/p/d dispatch adapters are profile-local; the numbered
primitive shards are shared. The runtime maps the logical wrapper ABI to the
namespace only after exact profile, architecture, precision, and binary
admission. The JIT and native SCF/force/Hessian owners remain separate.

Install the sealed DSO as a file with the final RPATH rather than as a target
subject to install-time `--strip` or RPATH editing. In the older wheel,
scikit-build's install strip changed these sealed binaries without changing the
manifest; a native-only force smoke test could miss that mismatch. Check shared
library count, byte identity, and the profile/domain exports after wheel repair.
Cache the shared digest within each process keyed by file identity and change
timestamps so switching profiles does not reread a large DSO, without accepting
an in-place edit or replacement as a hit.

## Rejected alternatives

- Stripping or recompressing the per-profile DSOs leaves the expensive repeated
  linked device code in the wheel. A smaller architecture or method set would
  instead change deployment or scientific coverage.
- Keeping per-profile host DSOs with a separately loaded device primitive DSO
  would require a cross-module device interface; a single device closure keeps
  the existing CUDA calls and precision contract.
- Replacing the 32 wrappers with a runtime functional switch changes the
  generated specialization/code path. This change deduplicates linked inputs,
  not mathematical programs or launch policy.

## Invariants

Both angular domains remain available for each selected profile, with the same
FP64/no-FMA compilation policy and the same architecture list. Independent
primitive hashes still gate the emitted sources. A missing or corrupt declared
artifact fails closed; it does not switch to JIT. Do not infer device numerical
or performance qualification from the ELF or its compressed size.

## Reproduction

Configure the release wheel architecture set `80;90-real;120-real` with both
M06-2X and MN15 enabled. Build `generativeqc_stationary_force_manifest` and install
with `cmake --install <build> --strip --component stationary-force`. Use
`tools/audit_stationary_aot_package.py` with `--compare-directory` and
`--require-native-cubin` for each native target. Inspect the installed DSO using
`cuobjdump --list-elf` and `cuobjdump --all-fatbin --list-ptx`, and use its ZIP
member size to isolate the footprint change from unrelated wheel payload.

## Qualification

On the `a406e6cca` worktree with this change, CUDA 12.9.1 built all 32 records
into one provider-free DSO. `--strip` installation preserved the binary
identity. The package audit passed on all three native targets; `cuobjdump`
found `sm_80`, `sm_90`, and `sm_120` cubins plus `compute_80` PTX. Comparing
dynamic symbols with the 32 baseline DSOs verified 1,408 namespaced force ABI
exports. The bundle occupies 191,247,616 raw bytes and 140,524,780 DEFLATE bytes,
a reduction of 959,470,106 compressed bytes versus the baseline force payload.
Keeping other members fixed gives a wheel estimate of 1,605,158,637 bytes;
this is not a fresh manylinux wheel build. No allowed Slurm GPU was available
for force numerical or runtime performance qualification.
