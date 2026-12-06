# Addendum 9 checkpoint

**Branch B remains at Claude’s checkpoint.** The declared
N′ + F4 + compact SCF and force XC arm passed all three projected DF criteria
at L3 and L5. The L5 relative fitted saving was 14.30388117% against
14.62994278%, a deficit of 0.32606161 percentage points.
The L3 relative saving was 17.51337684% against 14.15639297%.
Absolute L5 x was 19.08929740% in the sensitivity calculation. Both
calibrations agreed on the three criteria, so the conditional tune-stream
A/B did not trigger. The relative margin controls the checkpoint.
The conditional PR-draft step was ineligible.
[Deciding tables](decision/DECISION.md) · [Projection JSON](decision/projection.json)

The preregistered comparison verified 163 cold E+F pairs on all 42
control-and-grid combinations. The mean fitted paired saving against
Automatic was 245.917 ms at L3 and 276.808 ms at L5. The exact-route
means were 100.020 ms and 94.882 ms. Every paired endpoint met the
frozen caps and gates and preserved route, convergence, iterations and
physical Fock counts. The prior envelope inventory gives zero uncovered
stream-cost weight on 275 tune and 3,600 development configurations.
[Per-control medians](decision/PAIRS.tsv) · [Verified journal](decision/paired-readback.json)

## Planner and XC engagement

The Addendum 8 stack executed SCF 4,096 and force 1,024 on all 42
control-level calls. On revision `fcf4366d5`, N′ matched the forced
both+F4 arm on every owner storage enum, retained rank, packed
generation count, metric response, early refusal and force route.
The 26 exact control-level calls materialized only the full-range
fitted owner, then took exact erf replay and the native force correction.
Both fitted owners materialized packed values on all 16 admitted calls.
The qz host tests exercised the shape and capacity exclusions.
[Archived tile data](archive-evidence.json) · [Qualification](qualification/qualification.json) · [Host tests](host-policy-qz.txt)

On the declared stack trace, both tiles executed at 8,192 on all
16 admitted fitted calls. Exact-LR controls continued with
4,096-point SCF and 1,024-point force tiles. Both new tile switches
passed their separate tests, then the combined test. Planner comparisons
preserved the owner mapping, force providers, numerical rank,
response/refusal, F4 panels and AO-selection setting. The maximum fitted
sampled occupancies were 2,502,950,912 bytes at L3 and 2,624,585,728 bytes at
L5. The corresponding exact-route maxima were 16,123,953,152 and
16,151,216,128 bytes. The group owner quote reached 2,322,626,966 bytes,
with the headroom and observed free bytes recorded separately from
device occupancy.
[Per-control planner diagnostics](qualification/engagement.json.gz) · [Group quotes](qualification/group-quotes.json)

The diagnostic planner admits only the complete restricted singleton
CUDA FP64 owner pair, spherical through orbital d and auxiliary g,
with 64–124 AOs and 376–761 auxiliaries. The code explicitly requires
fewer than 1,024 auxiliaries. Global-hybrid-only and RHF RI-JK references,
nonlocal models, explicit layout or capacity and refused quotes keep
their incumbent selection. The automatic rank test calls the incumbent
eigensolver and retains modes above `1e-10 × λmax`. The Automatic
Cholesky trial starts at 1,024 auxiliaries. The existing packed-single
finite-difference regression and the matched fitted oracle evidence
cover the force statement. The other-cohort trace plan was dropped as
specified by Addendum 8a. The final printed-condition counters from
7a remain part of the final-measurement protocol.
[Source and scope](../../prototype-packed-planner-xc/DESIGN.md) · [Prior numerical receipts](../both-packed-stack/STORAGE-SCOPE.md)

## F5 acceptance

The corrected F5 rule was fixed after observing same-setting force
roundoff in Addendum 8 and before any Addendum 9 timed pairs. For DF
it uses the maximum among plain same-control, same-grid both+F4
off repeats. Energies and SCF histories remained bit-equal for each
switch on all 42 calls. F5(a), F5(b), F5(c)-core and F5(c)-integrals
exceeded that control-specific force floor on 5, 6, 4 and 7 calls,
respectively. The Direct off repetitions also showed history roundoff.
All three shared Direct switches failed on every one of the four
control-level calls when compared to the same-control energy, force
and per-field SCF history floors. These outcomes exclude F5 from the
declared arm and from the timed increment.
[DF per-control forces](qualification/F5-CONTROLS.md) · [Direct per-control values](qualification/direct-qualification.json)

## Attribution and dense F4

The joint XC tile increment on N′ + F4 saved a fitted mean of
19.163 ms at L3 and 19.839 ms at L5. The latter is below the 30 ms
design target, and 0 of 8 fitted L5 cases exceeded their repeat
spread. The accepted numerical results support the combined tile
comparison. The measured endpoint evidence leaves little precision
for the magnitude of the small increment.
[Tile attribution](tile-increment/ATTRIBUTION.md)

The separate Automatic+F4 arm kept both owners dense and enlarged the
erf spectral tile on all 16 traced calls. Its paired fitted means
were 27.212 ms at L3 and 38.357 ms at L5, with 3 of 8 and 2 of 8
above spread. The trace and timing receipts give dense evidence
for reviewing F4 independently.
[Dense F4 attribution](dense-f4/ATTRIBUTION.md)

## Provenance and windows

The CUDA build and native readback passed. The declared source
was `fcf4366d5d6158c71deea0a0ca53bd6bb5bf8d05` on the Addendum 8
diagnostic stack. Engagement and timing used the same library and
registered worker. The initial Direct off repeats used the original
stack library, followed by an off-repeat check on the diagnostic build. The alternate dense driver recorded capacity-selected tiles
in the trace. It kept the same commands and timed settings for its
comparison.
[Build](build-receipt/build.json) · [Source identity](build-receipt/snapshot-native-readback.json) · [Declaration](declared-arm.json)

Addendum 9 used 2.863611 H100 card-hours, bringing Round 2 to
10.979444. At 19:12:58Z the notebook was RUNNING on qb-prod-gpu100
with 5 h 39 min 19 s to the reclaim deadline.
[Itemized card-hours and remaining window](CARD-HOURS.md)
