# Use 1024-point CUDA SCF tiles below 512 AOs for qualified nonlocal owners

Status: implemented

Date: 2026-12-02

## Why small owners used 256

Native descriptor parsing gives an omitted tile the 256-point starting shape
(`src/methods/dft_method_preparation.cpp:823`, `:839–843`). The former SCF
policy only enlarged nonlocal owners at 512 AOs and 524288 XC points. The
November 2 A100 fitted pilots measured explicit 256/512/1024 under a fixed
force tile of 1024. The WB97M-V 512-point pilot improved cold/warm by
2.12%/0.59%. The 1024-point pilot improved cold time by 1.33% and regressed
warm time by 0.15% (`.agents/notes/proposed/2026-11-02-automatic-ks-scf-tiles.md:19–30`,
`:46–64`). The November 3 and 4 Direct decisions carried over the separate
nonlocal capability and resource gate. The November 17 H100 water-96 work
extended that gate to Direct at 1024 and measured 2.6 s cold and 0.2 s warm
reductions (`.agents/notes/implemented/performance/2026-11-03-a100-direct-automatic-tiles.md:7–14`,
`.agents/notes/implemented/performance/2026-11-04-portable-direct-ks-tiles.md:21–35`,
`.agents/notes/implemented/performance/2026-11-17-h100-wb97mv-cold-anchor-and-tiles.md:21–26`).
The retained decisions contain no isolated small-owner tile sweep that favored
256. Water-12 in the November 17 note was a cold seed-stage comparison (`:40–43`).

## Transition1x diagnostics

The H100 80 GB HBM3 campaign used build `9d0b83c23`, with the XC/tile code
shared by worktree base `7d324f748`. The binary SHA256 is
`478662bdb80be85de00db41ab7a859b69970d9922cb7a4163a7a5b7ebcb60e19`.
The inputs were FP64 WB97M-V RKS, spherical 6-31G(d), 88–122 AOs, 8–19 atoms,
Standard stopping, Hückel guesses, Treutler L3 or L5 for XC and L3 for VV10.
The DF arm used CUDA fitting with def2-universal-JKFIT. Each molecule and
endpoint ran in its own one-CPU-thread process. The receipts (`diag10`, `diag11`) are kept with
the Transition1x pilot outside this repository; issue #3461 and its comments
summarize them.

In `diag10/gqc-{df,direct}-L5.trace.jsonl.xz`, C6H12O (122 AOs, 583326 XC
points) spent about 1.4 ms (DF) or 15 ms (Direct) on J/K and roughly 201–214 ms
in semilocal XC per provisional Fock. `xc_ao` launched 2279 times per Fock,
about 16.9 µs GPU per launch and 147 ms total host time in those scopes.
`xc_compact_potential` took about 106 ms GPU over 66 calls, compact density
20.6 ms, other `xc_potential` 12.5 ms, and `xc_points` 9.7 ms. Point batches
held 32 tiles and logged 64.66 million point-AO visits, or approximately 111 of
122 AOs per point. Target Focks added median GPU intervals of 89 ms for
`semilocal_density_features`, 106 ms for `nonlocal_ao_potential`, and 62 ms
for `nonlocal_pair_features`. CUDA event, host wall, and nested intervals
overlap. Clean timing is recorded separately below.

`diag11/l{3,5}-{auto,t1024,t2048}/*/summary.json` and `records.jsonl` retain
the following per-molecule medians in seconds over three production structures
after warm-up. Within each cell the order is C2H2N4, C4H6O2, C5H10O2, C6H12O.
The two explicit arms inherited the SCF tile for forces.

| XC grid and endpoint | Auto 256 | Explicit 1024 | Explicit 2048 |
| --- | --- | --- | --- |
| L5 DF energy | 2.36 / 2.94 / 4.31 / 4.96 | 1.38 / 1.68 / 2.40 / 2.77 | 1.24 / 1.61 / 2.31 / 2.61 |
| L5 Direct energy | 2.63 / 3.25 / 4.77 / 5.42 | 1.65 / 2.01 / 2.90 / 3.24 | 1.52 / 1.95 / 2.77 / 3.09 |
| L5 DF energy + forces | 2.74 / 3.45 / 5.05 / 5.75 | 1.71 / 2.11 / 3.05 / 3.48 | 1.57 / 2.05 / 2.93 / 3.32 |
| L5 Direct energy + forces | 3.43 / 4.32 / 6.70 / 7.17 | 2.23 / 3.04 / 4.79 / 5.06 | 2.23 / 2.96 / 4.64 / 4.87 |
| L3 DF energy | 0.98 / 1.39 / 2.11 / 2.35 | 0.66 / 0.87 / 1.38 / 1.56 | 0.65 / 0.86 / 1.33 / 1.51 |
| L3 Direct energy | 1.21 / 1.68 / 2.52 / 3.12 | 0.86 / 1.18 / 1.88 / 2.31 | 0.85 / 1.18 / 1.81 / 2.28 |
| L3 DF energy + forces | 1.22 / 1.71 / 2.54 / 2.87 | 0.88 / 1.17 / 1.82 / 2.05 | 0.89 / 1.18 / 1.83 / 2.01 |
| L3 Direct energy + forces | 1.86 / 2.59 / 4.20 / 4.55 | 1.48 / 2.04 / 3.56 / 3.69 | 1.46 / 2.02 / 3.49 / 3.66 |

Among same-iteration pairs versus automatic, maximum absolute differences
were 4.55e-13 Eh, 7.06e-11 Eh/Bohr (DF), and 3.06e-9 Eh/Bohr (Direct).
L3 Direct C4H6O2 `rxn4050:13` converged in 20 instead of 21 iterations
with both explicit tiles. Its maximum differences were 1.86e-10 Eh and
1.62e-5 Eh/Bohr, within the supplied Standard gates. The row is retained at
`diag11/l3-{auto,t1024,t2048}/C4H6O2__rxn4050--gqc-direct/records.jsonl:4`.
The maximum after-structure device memory was 19616 MiB in all arms. The
sampled `nvidia-smi` peaks for L5 Direct C6H12O were 20487, 20573 and 20601 MiB
respectively (`diag11/l5-{auto,t1024,t2048}/C6H12O__rxn5941--gqc-direct/summary.json:544`).

## Decision and resource boundary

Use 1024 SCF points below 512 AOs for unconstrained, device-fused FP64 RKS
with gradient-dependent nonlocal XC and no application precision budget. Use
the current capability predicate (compute major ≥8 and positive FP32:FP64
ratio ≤2) and the existing 1 GiB free-memory check. Numeric capacity promises,
active ledgers and reference-memory budgets keep their quoted shape. The large
branch retains 512 fitted / 1024 Direct with its existing gates. Owners with
512 AOs or more and fewer than 524288 points still use 256, keeping the new
per-tile AO extent bounded. Explicit SCF requests and CPU keep their existing
path. A failed automatic enlarged allocation releases partial construction and
retries once at 256 (`src/dft/ks_tile_policy.hpp:38–55`,
`src/runtime/cuda_fp64_matrix_policy.hpp:12–16`, `src/methods/dft_method.cpp:800–893`).

The SCF width controls AO/XC buffers, including feature collection and AO
pullback on a distinct VV10 grid. At 511 AOs, counting only tile-dependent
dense FP64 storage for restricted meta-GGA plus a separate GGA transport,
the two layouts require about 13.0 MiB at 256, 52.1 MiB at 1024 and 104.2 MiB
at 2048 when both grids can fill their tiles. Static grid/matrix bytes and
optional storage are separate. The smaller-owner optional point-batch budget
is 32 MiB times the wider jet count and remains clipped to available capacity
with a single-tile fallback. Wider tiles can change local-AO unions and the
number of tiles that fit in one batch (`src/dft/cuda_xc.cpp:157–195`,
`src/dft/cuda_ks.cpp:316–330`, `:1892–1900`, `:2451–2463`, `:2574–2609`).

The CUDA VV10 provider quotes linear workspace at preparation before SCF tile
selection. The resident SCF layout receives the resolved SCF tile as metadata,
but allocates by point count and schedules resident pair rows from the grid and
pair kernel. The public VV10 budget still applies. The November 30 pair-tile
scratch decision concerns fixed and moving response grids with separate work
and storage charges (`src/methods/dft_method.cpp:781`, `:3468–3481`,
`src/dft/nonlocal_correlation/vv10_runtime.cpp:27–61`,
`src/dft/nonlocal_correlation/vv10_capacity.hpp:24–46`,
`src/dft/nonlocal_correlation/vv10_runtime_cuda.cu:808–830`, `:893–912`,
`.agents/notes/implemented/performance/2026-11-30-vv10-pair-tile-scratch.md:7–16`).

Automatic small-owner force batching stays at 256 and uses the same
stationary capacity and nonlocal admission. Explicit SCF continues to supply
the inherited force tile when the force tile is omitted. Explicit force bounds
take priority (`src/methods/dft_method.cpp:800–804`, `:856–869`, `:2674–2698`,
`src/scf/types.hpp:186–192`).

## Alternatives considered

- **Keep 256.** The historical fallback predates the small-owner sweep. It
  produced 2279 AO scopes per L5 Fock in the measured C6H12O workload.
  At 1024 the equivalent point traversal has 570 tiles before any additional
  dispatch or fallback effects.
- **Use 2048.** It usually modestly improved on 1024 at L5 and made mixed gains
  at L3. It doubles the tile-dependent dense scratch and the maximum points per
  AO map, and the measured E+F arms also changed the force tile. Keep 1024 as
  the smaller tested step until matched automatic endpoints quantify that tradeoff.
- **Choose by grid point count or extend to ≥512 AOs below the old grid gate.**
  L3 already benefits on these molecules. AO width bounds per-tile storage and
  can amplify mapped AO and contraction work, while point count alone describes
  the traversal length. The extra storage and mapped-AO regime of wide-AO
  owners remain to be qualified.

## Matched automatic H100 qualification

Both builds used the same image, toolchain and build script on the H100 80 GB
HBM3, with the tile left automatic in both:

- Base A: `7d324f748`, library SHA256 `ee6548fb…0d4e758`.
- Candidate C: this change on `7d324f748`, library SHA256 `0a6e7e5b…9d33c0`.

The workload was the Transition1x setup above. Four streams each ran a warm-up
and three production structures. At each XC level the arms ran in the order
A B C C B A, where B was the rejected candidate noted at the end. Every cell
therefore has six production structures per arm. All 192 stream runs passed
their gates.

Median seconds per structure, candidate/base ratio; molecules in the order
C2H2N4, C4H6O2, C5H10O2, C6H12O:

| XC grid and endpoint | Base A | Candidate C | C / A |
| --- | --- | --- | --- |
| L5 DF energy | 2.36 / 2.95 / 4.32 / 4.94 | 1.38 / 1.69 / 2.42 / 2.78 | 0.59 / 0.57 / 0.56 / 0.56 |
| L5 Direct energy | 2.62 / 3.27 / 4.76 / 5.44 | 1.65 / 2.06 / 2.91 / 3.26 | 0.63 / 0.63 / 0.61 / 0.60 |
| L5 DF energy + forces | 2.75 / 3.46 / 5.07 / 5.76 | 1.78 / 2.19 / 3.17 / 3.58 | 0.65 / 0.63 / 0.63 / 0.62 |
| L5 Direct energy + forces | 3.45 / 4.35 / 6.69 / 7.19 | 2.41 / 3.10 / 4.88 / 5.15 | 0.70 / 0.71 / 0.73 / 0.72 |
| L3 DF energy | 0.97 / 1.40 / 2.08 / 2.36 | 0.66 / 0.88 / 1.39 / 1.58 | 0.68 / 0.63 / 0.67 / 0.67 |
| L3 Direct energy | 1.22 / 1.69 / 2.49 / 3.12 | 0.87 / 1.22 / 1.89 / 2.33 | 0.71 / 0.72 / 0.76 / 0.75 |
| L3 DF energy + forces | 1.23 / 1.73 / 2.55 / 2.89 | 0.91 / 1.21 / 1.84 / 2.11 | 0.74 / 0.70 / 0.72 / 0.73 |
| L3 Direct energy + forces | 1.87 / 2.60 / 4.21 / 4.57 | 1.53 / 2.10 / 3.59 / 3.78 | 0.82 / 0.81 / 0.85 / 0.83 |

Iteration counts, provisional nonlocal Focks and target nonlocal Focks were
identical for every structure in every cell. Against A on the same structure,
the largest differences were:

| Arm | Energy (Eh) | Forces (Eh/Bohr) |
| --- | --- | --- |
| DF | ≤4e-13 | ≤6e-11 |
| Direct | ≤3e-13 | ≤2e-9 |

The Direct force bound matches the run-to-run variation the same campaign saw
at L3 for a build whose L3 path was unchanged. The sampled `nvidia-smi` peak
per cell changed by −12 to +70 MiB. The largest cell was L5 Direct C6H12O at
20487 → 20557 MiB.

Work attribution comes from separate traced runs (`GENERATIVEQC_DF_TRACE`, not
timings) on C6H12O with 122 AOs. Each trace has a warm-up and three structures.
Both builds ran 65 provisional and 12 target Focks at L5, and 59 and 16 at L3.
Values are per-Fock medians:

| Trace (C6H12O) | XC host completion | `xc_ao` launches | Point batches | Point-AO visits |
| --- | --- | --- | --- | --- |
| L5 provisional, A → C | 201.0 → 89.2 ms | 2279 → 570 | 32 → 16 | 64.43M → 65.49M |
| L5 target, A → C | 456.1 → 278.5 ms | 3125 → 782 | 32 → 16 | 64.54M → 65.59M |
| L3 provisional, A → C (DF) | 72.6 → 33.9 ms | 846 → 212 | 32 → 16 | 23.99M → 24.59M |
| L3 target, A → C (DF) | 202.1 → 148.4 ms | 846 → 212 | 32 → 16 | 24.03M → 24.63M |

Wider tiles add about 1.6% point-AO visits, from larger local AO unions. In
exchange they remove three quarters of the AO launches. At L5,
`xc_compact_potential` GPU time also fell from 106 to 49 ms per Fock. The DF
and Direct traces agree to within 1 ms.

The H100 tests below ran on the candidate build and passed:

- `test_small_nonlocal_automatic_tile_matches_explicit_256[direct|df]`. It
  asserts the resolved 1024/256 tiles, energy within 1e-10 Eh and forces
  within 1e-8 Eh/Bohr.
- `test_default_and_explicit_strict_complete_physical_endpoints[0.0|0.02]`.
- The host policy probes in `tests/python/test_ks_tile_policy.py`.

The matched campaign did not run explicit `tile_points=1024,
force_tile_points=256` or candidate explicit-256 controls. The automatic
endpoints above, the explicit-tile diagnostics and the parity test cover the
same comparison.

Revisit 2048 with SCF-only timing and near-boundary AO maps. Reconsider the
AO boundary if larger, more spatially sparse endpoints pass the numerical and
resource gates.

The same campaign measured and rejected restoring the default-grid cold
proposals at XC Treutler 5 / VV10 Treutler 3. See
`../../rejected/2026-12-02-wb97mv-split-grid-standard-cold-proposals.md`.
