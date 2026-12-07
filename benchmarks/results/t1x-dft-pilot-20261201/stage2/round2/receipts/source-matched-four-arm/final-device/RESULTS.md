# Final-tree qualification for Claude

The untimed device stages passed on the source-matched snapshots of
master `a0db0526f` and the full A, C′ and B′ stack `3e8dc193c`. Both
loaded library hashes and native identities matched the timing receipts.
All 16 worker records published both route and selection. The evidence
requires no source-branch readback fix or rebuild.
[Master identity](native-M.json), [combined identity](native-ACB.json)

## Direct

Both builds kept the 4,096-point SCF tile, the 1,024-point force tile,
the incumbent XC provider and geometry-only erf recomputation. A, B
and C all stayed outside the Direct route. The native completion flag
counted one geometry-only Rys action per physical build on every
control, with zero replay actions. The executed count matches both the
master trace and the earlier qualification.
[Per-control values and selections](direct/direct-direct.json)

| Tune frame | L3 geometry-only Rys actions | L5 geometry-only Rys actions | Native completion at both levels |
| --- | ---: | ---: | --- |
| 1941 | 12 | 12 | true |
| 9 | 14 | 14 | true |

The frozen caps at both levels were 5e-9 Eh and 5e-5 Eh/Bohr. All
operator-matched GPU4PySCF Direct comparisons passed.

| Contrast, maximum across the four controls | Energy (Eh) | Force component (Eh/Bohr) |
| --- | ---: | ---: |
| Master vs independent oracle | 1.502939994679764e-10 | 4.728340998905178e-6 |
| Combined vs independent oracle | 1.5023715604911558e-10 | 4.728341000681535e-6 |
| Combined vs master | 2.2737367544323206e-13 | 1.8474111129762605e-13 |

## Synthetic negatives

The global hybrid, nonlocal correlation, pure-GGA fitted J,
outside-envelope shape, explicit layout and caller DF budget cases
each kept master’s selection. The six cases also matched the archived
synthetic trace selections. Every native shared-envelope flag was
false and all A, B and C engagement flags were false. These six inputs
were excluded by the workload conditions before a resource decline.
[Synthetic results](negatives/negatives.json)

## Ordinary worker records

The registered worker `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`
ran untraced with the frozen tune gates. At each level Direct used the
same four counted controls as the source-matched worker check. DF used
four counted configurations from the same tune stream with frame 1941
third. The frozen route sidecars cover 275 tune production IDs per
level and identify only one exact-refusal configuration at each level.
The DF stream therefore covered three fitted calls and one exact
return at each grid. Frame 1941 returned after refusal with 12 exact
erf actions and all 12 replayed. Neither worker cohort overlaps the
measure or extension manifests.
[Membership and route sidecar hashes](worker/membership.json)

| Worker arm | Grid | Records | Missing stage counts | Missing physical Fock count | Diagnostic errors | Unavailable native selection | Missing range-exchange route |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | L3 | 4 | 0 | 0 | 0 | 0 | 0 |
| DF | L3 | 4 | 0 | 0 | 0 | 0 | 0 |
| Direct | L5 | 4 | 0 | 0 | 0 | 0 | 0 |
| DF | L5 | 4 | 0 | 0 | 0 | 0 | 0 |
| **Total** | | **16** | **0** | **0** | **0** | **0** | **0** |

Both the gate and this check call the same diagnostic counting and
acceptance functions. The gate driver change extracts the existing
analysis logic into callable functions. The expected inputs, runtime
worker, estimator and acceptance rules retain their registered settings.
The CPU readback reproduced all device counts and rejected missing
selection and work fields on both arms.
[Device gate diagnostic readback](worker/gate-diagnostics.json),
[qz replay and failure fixtures](gate-diagnostics-qz.txt)

## Windows and CPU suites

The first Direct launcher stopped before issuing an endpoint call with
`FileNotFoundError: [Errno 2] No such file or directory: '/tmp/gqc-add15-launch.NZwgpZ/work/drivers/devset-v1.json'`.
The corrected bundle staged the pinned control manifests and ran the
Direct stage alone. Its trace and oracle checks exited zero. The
synthetic negatives and the untraced worker also exited zero.
[Original traceback](direct-initial/controller.txt), [successful Direct run](direct/controller.txt)

| Stage | Start UTC | End UTC | H100 card-hours |
| --- | --- | --- | ---: |
| First Direct launcher, preflight only | 04:21:20Z | 04:21:20Z | 0 |
| Synthetic negatives | 04:21:21Z | 04:21:55Z | 0.009444 |
| Untraced worker | 04:21:55Z | 04:22:54Z | 0.016389 |
| Direct | 04:23:18Z | 04:25:28Z | 0.036111 |
| **Addendum 15 total** | | | **0.061944** |

The round-2-tagged ledger now totals 15.833889 H100 card-hours over 66
windows. The last platform readback at 04:26:02Z reported 8,623 seconds
of uptime on `qb-prod-gpu526`. The notebook was left running and idle
after the Direct stage. [Window readback](windows-summary.json),
[notebook checkpoint](notebook-checkpoint.json)

Pre-commit, the CPU builds and the full affected-area qz suites passed
on all final heads. A passed 138 tests, C′ passed 151 and B′ passed
152. Each suite skipped 48 CUDA-device cases.
[Full qz receipts](../../pr-tests/final/RESULTS.md)

The self-contained [A](../../packed-retained-modes/pr-drafts/storage-nprime.md),
[C′](../../packed-retained-modes/pr-drafts/compact-fitted-xc.md) and
[B′](../../packed-retained-modes/pr-drafts/f4-spectral-tile.md) drafts
are ready for the paper session. Merge order remains A → C′ → B′.
This checkpoint stops before PR opening and the entry gate.
