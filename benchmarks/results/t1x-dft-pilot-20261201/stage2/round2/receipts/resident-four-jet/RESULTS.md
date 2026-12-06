# Addendum 10 checkpoint

## Sizing and kernel profile

The frozen relative reducer reproduces D9's L5 x of 14.3039%. A uniform
hypothetical 5.1660–5.1758 ms improvement on the fitted cold paired medians
reaches the 14.62994% model margin. The target for a new item is at least
30 ms of resolved mean L5 fitted saving. Bins 2 and 3 have the greatest
sensitivity. [Sizing calculation](SIZING.md)

The two D9 L5 profiles have 14 and 11 Fock builds. Raw four-jet AO evaluation
uses 6.985 and 7.250 ms per profiled mid-SCF XC build, 11.908% and 12.144% of
its kernel busy time. Vxc assembly uses 36.83 and 37.17 ms. The force's
combined geometry and Becke-response kernel uses 70.26 and 70.34 ms across
the full L5 grid. Profile walls include trace synchronization.
[Kernel profile](PROFILE.md)

## R1 diagnostic

The original resident-AO gate excludes any exchange and range correction
(`src/dft/cuda_ks.cpp:2696–2702` at D9). The fitted pure-GGA scope in
#3414 reflects the qualified workload. Here, RKS uses FP64, fitted J and
full-range K, four AO jets with one contraction-work jet, and semilocal
correlation. The candidate retains every original numerical and resource
guard. The original 524,288-point minimum also excludes all L3 controls and
five of the eight fitted L5 controls.
[#3414](https://github.com/jinzhezenggroup/generativeqc/pull/3414)

The default-off switch `GENERATIVEQC_DIAG_KS_DF_RESIDENT_AO=1` changes
only that exchange eligibility for a fitted full-range exchange owner with
an independent fitted or live exact-replayed erf owner. It tries the optional
allocation before the first XC submission, after exact source admission.
The existing force reservation and runtime margin remain available. The
original 6 GiB ceiling, one-eighth free device memory check, allocation
fallback and capture prohibition stay in the resident AO allocator. Route,
prepared-state identity and stationary force are evaluated by the same
owners. [Diagnostic source patch](../../prototype-resident-four-jet/r1-resident-four-jet.patch)

The full diagnostic revision is `3a203a7b8c3c5ea68fe4bfc32dd1ad1898a006cd`.
Library SHA-256 is
`ad092365e1f868947b6da3f60c02dc0136a4ee9e44b12387a7d74838e35452cd` and native
identity is `8ac8da391d15ccd79a204d9debfa1b01e3f94969dce5fead105ea5d30ce57ca5`.
The H100 container-local overlay build exited 0. Its sccache receipt shows
0 requests before and 184 after, with 334 reported cache hits across C/C++,
CUDA and CUDA subphases, plus 3 misses. Snapshot readback matched revision,
library and native identity.
[Build](build-receipt/build.json) · [Identity](build-receipt/snapshot-native-readback.json) ·
[Cache before](build-receipt/cache-before.log) · [Cache after](build-receipt/cache-after.log)

The rerun of the traced qualification on the same binary and settings
completed all 42 control-and-level comparisons. Every L5 call that passes
the grid-size guard still has just one point tile and zero batch-arena bytes.
The automatic point binding supplies no qualified batch launcher. The
resident owner returns before allocating, including on the four eligible
L5 exact-replayed corrections. The largest hypothetical selected AO panel
of those seven L5 calls is 2,309,759,360 bytes, within the original 6 GiB
ceiling. Device residency remained zero on every physical SCF build.
[D9 census](profile/d9-resident-census.json) ·
[R1 control table](qualification/CONTROLS.md) · [R1 summary](qualification/summary.json)

| Grid | Caps passed | Compact rows, fitted / exact | R1 bytes, all builds | Max R1 vs oracle ΔE / ΔF | Max sampled peak, off / on (MiB) |
| --- | ---: | ---: | ---: | --- | ---: |
| L3 | 21 / 21 | 0 / 0 | 0 | 6.245642e-9 Eh / 5.102475e-6 Eh/Bohr | 15,377 / 15,377 |
| L5 | 21 / 21 | 3 / 4 | 0 | 6.245187e-9 Eh / 5.065184e-6 Eh/Bohr | 15,403 / 15,403 |

The frozen oracle caps are 4e-8 Eh and 5e-5 Eh/Bohr. DF role and owner
selection, SCF and force tiles, iteration counts, the 278 physical Fock
builds per level, J/K actions and convergence checks matched. Energies and
SCF histories were bit-equal on all 42 pairs. The largest on/off force
differences were 1.101341e-13 and 1.234568e-13 Eh/Bohr at L3 and L5.
For individual pairs the sampled whole-device peak varied by up to 102 MiB
and 56 MiB, with zero residency allocated and unchanged maxima.
[R1 summary](qualification/summary.json) ·
[R1 per-build evidence](qualification/qualification.json.gz)

The initial engagement driver stopped on
`ValueError: L3-00: the DF/XC planner changed outside R1` after sending its
three calls for that control. The planner comparison included
`ao_selection.discovery_seconds`, which was 0.035516149 s and 0.043813727 s.
Both recovered records selected the same route, resources and work.
The corrected driver compares all planner fields except that elapsed time,
with the same binary, controls and switches. The first archive command also
reported `find: invalid expression; expected to find a ')' but didn't see
one. Perhaps you need an extra predicate after '('` and
`line 43: -name: command not found` due to a line continuation error.
The first pair was recovered from the notebook and the new archive verifies
the command ledger before hashing. [First pass](qualification-first-pass/controller.log) ·
[Recovered raw SHA](qualification-first-pass/recovered-prefix.sha256) ·
[Successful raw SHA](qualification/raw.sha256)

The original R1 trace's `available_bytes` was the no-ledger sentinel.
That value expresses the absence of a logical cap. The physical
one-eighth check still runs inside the resident owner. Before reusing
the prototype, the follow-up checks live `cudaMemGetInfo` against
the logical availability and reserves the pending force owner from
the smaller value. The first-build receipt is a no-allocation check.
[Headroom correction](../../prototype-resident-four-jet/r1-live-headroom.patch)

## Compact fitted Vxc diagnostic

The supplementary candidate keeps the existing indexed FP64 GEMM and
scatter implementation. Its default-off request is limited to the
restricted, gradient-dependent compact CUDA path with fitted full-range
and erf exchange owners, spherical through-d orbitals and 64–124 AOs.
It uses the existing strict-FP64 device selection and one-tile active AO
map, within the optional 128 MiB allowance. Nonlocal, exact erf correction,
lower precision, Direct, explicit caller capacity and any unqualified
provider continue with the original selection. The potential is assembled
from the same AO jet panels and point coefficients. The point, force and
convergence owners retain their original work.
[Source patch](../../prototype-resident-four-jet/compact-fitted-vxc.patch)

The first Vxc build exited at
`FAILED: [code=254] CMakeFiles/generativeqc.dir/generated/generated_grid_policy.cu.o`
with `cicc terminated (signal: 11)`. The retry keeps the CUDA recipe and
uses the child compiler's unlimited stack, the live R1 headroom correction
and scalar initializers in the generated policy.
[Failure log](compact-vxc-build-first-pass/failure.txt)

The retry built and loaded `6c00bde761cf14f519f2eb69e0e5446a3057810c`.
Library SHA-256 is
`9d8c88e134526c1d3a4f770e4b461d899f25d1cc46c5aa0fa2ae507961e89d91` and
native identity is `282efa2f62f78eda9fdc086c4f8c0d73f001b4761de354eaace95040f47ee7f3`.
Compiler stack was 8,192 KiB before and unlimited for the build. The runtime
qualification starts in a separate notebook process. The post-build sccache
receipt shows 197 requests, 361 reported hits and 25 misses across compiler
phases. [Build](compact-vxc-build/build.json) ·
[Native readback](compact-vxc-build/snapshot-native-readback.json) ·
[Stack](compact-vxc-build/compact-vxc-compiler-stack.txt) ·
[Cache before](compact-vxc-build/cache-before.log) ·
[Cache after](compact-vxc-build/cache-after.log)

The completed qualification used the new provider on every physical build
of all eight fitted controls at each level, with the 13 exact controls
retaining their existing provider. Route, tiles, convergence, J/K actions
and physical Fock counts were unchanged, with 278 physical builds per level.
All 42 checks passed the operator-matched oracle caps. The traces support
declaring the arm. They contribute no endpoint timing credit.
[Qualification](compact-vxc-engagement/summary.json)

| Grid | Fitted cases with traced Vxc savings | Mean Vxc GPU elapsed reduction (ms) | Max on/off ΔE (Eh) | Max on/off ΔF (Eh/Bohr) | Max candidate ΔE / ΔF against oracle |
| --- | ---: | ---: | ---: | ---: | --- |
| L3 | 8 / 8 | 96.119 | 2.274e-13 | 8.257e-11 | 6.245358e-9 Eh / 5.102475e-6 Eh/Bohr |
| L5 | 8 / 8 | 275.265 | 1.705e-13 | 4.073e-11 | 6.245273e-9 Eh / 5.065184e-6 Eh/Bohr |

The largest fitted provider-plus-output quote was 100,782,368 bytes,
within 128 MiB. Whole-device fitted maxima were 2,383/2,451 MiB at L3
and 2,503/2,567 MiB at L5, off/on. The largest individual sampled
peak differences were 134/164 MiB at L3/L5. Those are whole-device
samples from separate cold processes. For every control the observed peak,
the recorded D9 reserve and the optional Vxc budget together fit the
device. The minimum remaining room after the D9 reserve was
58,742,145,024 bytes across all controls and 72,201,666,560 bytes
across fitted controls. R1's seven newly instrumented L5 calls registered
actual free space between 78,920,220,672 and 82,858,672,128 bytes, with
zero residency at either level.
[Capacity](compact-vxc-engagement/capacity-summary.json) ·
[Physical headroom](compact-vxc-engagement/physical-headroom.json)
