# Source-matched compact DF comparison

**A, C and B all met their declared criteria.** A also cleared the
exact-route regression check. ACB supplies the whole-stack projection.
It clears the primary relative-x margin at both levels. The
calibrations agree on the three projection criteria.

## Complete endpoint timing

The 42 control-levels produced 444 plain cold energy-and-force calls.
The first engine interval began at 03:29:15.696Z after the declaration
push, and the last ended at 04:00:17.972Z. The raw readback confirmed
the declared rotations, the adaptive stopping rule and empty switch
sets. It retains the energy and complete force array of every call.
Positive savings are incumbent seconds minus candidate seconds within
the same round. The spread column averages each case's paired range.
[Per-case table](analysis/PAIRS.tsv), [timing and projection JSON](analysis/increment-summary.json),
[repeat readback](analysis/measurement-readback.json), [plain raw records](timing/paired-records.jsonl.gz)

| Increment | L3 mean saving (ms) | L3 mean spread (ms) | L3 above spread | L5 mean saving (ms) | L5 mean spread (ms) | L5 above spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A vs M, fitted | 217.967 | 24.212 | 8/8 | 215.347 | 48.936 | 8/8 |
| A vs M, exact | 94.404 | 47.606 | 12/13 | 85.004 | 33.970 | 12/13 |
| AC vs A, fitted | 107.905 | 23.556 | 8/8 | 294.715 | 34.486 | 8/8 |
| ACB vs AC, fitted | 38.362 | 31.402 | 5/8 | 38.449 | 20.472 | 6/8 |
| ACB vs M, fitted | 365.217 | 27.515 | 8/8 | 549.744 | 33.842 | 8/8 |
| AC vs M, fitted | 326.620 | 29.701 | 8/8 | 512.266 | 36.698 | 8/8 |

A passed on the fitted controls and the exact-route regression check
at both levels. C resolved at both levels.
B met the 5-of-8 rule at both levels and qualifies as the default after
A and C. All decisions use the source-matched comparisons on M and the
declared PR trees.

### Plain numerical agreement

All pairwise and independent oracle checks held under the frozen caps.
The oracle column gives the maximum over both arms in the comparison.
Energies are in Eh and force components in Eh/Bohr.
[Unrounded pairwise and per-arm oracle maxima](analysis/increment-summary.json)

| Comparison | Level | Maximum plain ΔE | Maximum plain ΔF | Maximum oracle ΔE | Maximum oracle ΔF |
| --- | --- | ---: | ---: | ---: | ---: |
| ACB vs M, fitted | L3 | 7.577228e-11 | 8.170609e-11 | 6.245415e-9 | 4.660777e-6 |
| ACB vs M, fitted | L5 | 7.617018e-11 | 6.478484e-11 | 6.244591e-9 | 4.796858e-6 |
| AC vs M, fitted | L3 | 7.577228e-11 | 8.171197e-11 | 6.245415e-9 | 4.660777e-6 |
| AC vs M, fitted | L5 | 7.617018e-11 | 6.479017e-11 | 6.244591e-9 | 4.796858e-6 |
| A vs M, exact | L3 | 5.684342e-13 | 2.064215e-11 | 1.617764e-10 | 5.102476e-6 |
| A vs M, exact | L5 | 7.389644e-13 | 2.273204e-11 | 1.626290e-10 | 5.065185e-6 |

### Internal projection

The ACB–M fitted pairs and A–M exact pairs enter the registered model.
The relative model passes x ≥ 14.156% at L3 and
x ≥ 14.630% at L5. At each level, both calibrations pass the
tune lower bound, the tune point margin and the development lower bound.
The conditional stream check was therefore unnecessary. Absolute is a
sensitivity calculation. [Full calibrated results](analysis/increment-summary.json)

| Grid | Calibration | Tune point | Tune 95% lower | Development point | Development 95% interval | x |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| L3 | Relative | 1.616677421 | 1.543136094 | 1.552741639 | [1.528470251, 1.576736570] | 28.575776% |
| L5 | Relative | 1.667264835 | 1.622509148 | 1.618687196 | [1.602046948, 1.635302695] | 32.196480% |
| L3 | Absolute | 2.010040246 | 1.918605167 | 1.907451851 | [1.863583225, 1.951688804] | 42.682183% |
| L5 | Absolute | 1.909304882 | 1.858051926 | 1.843202887 | [1.815223217, 1.871106782] | 40.680847% |

## Merge and gate handoff

Merge A, then C, then B. C′ rebases onto merged A, and B′ onto merged C.
Diff the final master against `3e8dc193c` over the union of touched
paths. An empty diff transfers the qualification. A difference requires
the 42-control-level qualification on the final build before the gate.
PRs remain unopened and the entry gate awaits review.
[Paths for the final identity diff](final-merge-paths.txt),
[A draft](../packed-retained-modes/pr-drafts/storage-nprime.md),
[C draft](../packed-retained-modes/pr-drafts/compact-fitted-xc.md),
[B draft](../packed-retained-modes/pr-drafts/f4-spectral-tile.md)

## Build identity and declaration

Fresh master M is `a0db0526f`, fetched at 00:22:51Z. A is its storage
branch. AC is the actual C′ tree on A, and ACB is the actual B′ tree on
C′. The qualification refs point to those same PR heads. The final
declaration was pushed as `a7427b6c8` at 02:12:02Z. The original
declaration was superseded before timing after two formatting hunks in
the new copy-out adapter. M kept its source tree and was built once.
[Declaration](declared-timing.json), [push receipt](declaration-push.tsv),
[parent-arm diffs and remote heads](CPU-PREPARATION.md)

| Arm | Revision | Library SHA-256 prefix | Native identity prefix | Build receipt |
| --- | --- | --- | --- | --- |
| M | `a0db0526f` | `58380ee8bcfe` | `2eb5606d3ce8` | [M](build-M/snapshot-native-readback.json) |
| A | `0207d7211` | `9d99a7d7b152` | `9ef276c9233e` | [A](build-A/snapshot-native-readback.json) |
| AC | `112707e0f` | `e69055fcc192` | `10351597853f` | [AC](build-AC/snapshot-native-readback.json) |
| ACB | `3e8dc193c` | `9793cddac3fd` | `06d95635862d` | [ACB](build-ACB/snapshot-native-readback.json) |

Each build directory contains the complete source lock, cache statistics
before and after, and stationary AOT audit. All four audits passed and
reported four package artifacts and one native artifact each. Qz
pre-commit passed on every final PR tree. The targeted host suites
passed 5 tests on A, 105 on AC, and 108 on ACB. [Host receipts](host-final/)

## Qualification and worker

AC and ACB each passed 42 control-levels under the frozen limits of
4e-8 Eh and 5e-5 Eh/Bohr. Both preserved the archived rank, route,
convergence, iterations, and physical Fock counts. These checks used
separate traced calls. The maxima below cover both arms.
[Per-control evidence](qualification/qualification.json.gz),
[derived summary](qualification-summary.json)

| Grid | Route | Controls per arm | Maximum oracle ΔE (Eh) | Maximum oracle ΔF (Eh/Bohr) |
| --- | --- | ---: | ---: | ---: |
| L3 | Fitted | 8 | 6.239731e-9 | 4.660771e-6 |
| L3 | Exact erf | 13 | 1.617764e-10 | 5.102475e-6 |
| L5 | Fitted | 8 | 6.238992e-9 | 4.796854e-6 |
| L5 | Exact erf | 13 | 1.626290e-10 | 5.065184e-6 |

At both levels, AC used the incumbent 64-column erf force panel on all
eight fitted controls. ACB used 512 columns on seven and 376 on one.
Both arms used matching 8,192-point SCF and force tiles, with indexed
Vxc on all 99 physical fitted Fock builds per grid. Exact corrections
kept the 4,096-point SCF tile and the 1,024-point force tile, with all
179 exact erf actions replayed per grid and arm. The trace recorded the
point launcher and a null batch launcher.

The registered worker `75930d71…` ran four counted tune configurations
per level on each of AC and ACB. Each stream used one first call and
three subsequent calls in the same process. The untraced records
published the shared-gate flag on all 16 calls and physical Fock counts
of 11, 14, 13, and 11 in every arm-level group. AC reported B's
engagement as false and its B-only width as unavailable. The separate
trace resolved the incumbent width. ACB published the width on all its
worker calls. [Worker records and readback](worker/)

The report counter readback observed both packed owners and all three
XC selections on four of four records per grid in each arm. For B,
AC shows four inside-envelope declines per grid, and ACB shows four
engagements. There were zero outside-envelope calls and zero tile
descents in each worker group. The CPU fixture separately demonstrates
the outside-envelope category. The shared flag enters with A, and
counts use the native host value.
[AC counters](worker/AC-counts.json), [ACB counters](worker/ACB-counts.json),
[host fixture](worker-counter-fixture-qz.json)

The ctypes selection decoder runs inside timed `singlepoint`. The
native getter copies 160 bytes of host state without device
synchronization. The qz CPU probe observed 5.276 µs median, 8.880 µs
p99, and a 46.012 µs maximum for warm calls through ctypes and dictionary
decoding. A appends the already-resolved shared-gate flag as the
twentieth field. The measured endpoint includes this readback.
[Source references and probe](CPU-PREPARATION.md)

## Windows

All seven windows ran on the restarted notebook at qb-prod-gpu526 and
exited zero. The notebook's platform uptime was 2 h 03 min 43 s at
04:06:01Z. At that check the remaining work window was 14 h 55 min 45 s,
ending at 19:01:46Z. The previous instance paused at 01:00:26Z and
completed the image save at 01:48:10Z.
[Restart and cutoff](restart-window.json), [checkpoint status](checkpoint-notebook.json)

| Stage | Start UTC | End UTC | H100 card-hours |
| --- | --- | --- | ---: |
| Build M | 02:04:17 | 02:48:16 | 0.733056 |
| Build A | 02:48:58 | 03:06:43 | 0.295833 |
| Build AC | 03:06:44 | 03:10:15 | 0.058611 |
| Build ACB | 03:10:15 | 03:13:14 | 0.049722 |
| Qualification | 03:13:14 | 03:27:25 | 0.236389 |
| Worker | 03:27:25 | 03:27:56 | 0.008611 |
| Timing | 03:29:09 | 04:00:18 | 0.519167 |
| **Addendum total** | | | **1.901389** |

The round-2 tagged ledger totals 15.771944 card-hours across 62
recorded windows. These totals sum the labeled build and GPU windows
separately from notebook uptime. [Ledger readback](analysis/card-hours.json)

The first CPU reduction opened the compressed timing archive as text and
raised `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x8b in
position 1: invalid start byte`. The reader now accepts both plain and
gzip JSONL. Qz analyzed the same checksummed archive after the fix.
