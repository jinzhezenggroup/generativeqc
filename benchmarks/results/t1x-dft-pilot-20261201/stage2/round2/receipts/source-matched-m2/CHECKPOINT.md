# Addendum 18 upstream overlap

The first fresh fetch returned `60b7dbeab`. C′ resolved both XC conflicts,
keeps the low-FP64 tile descent, gates the paired compact rule on the
full-rate FP64 target, and leaves explicit tiles unchanged. It prepares
resident AO first for the unbatched compact provider, with the potential
quote taken from the remaining live budget. Force tiling still checks
live headroom after preparation. Host cases exercise exact and
one-byte-short joint quotes, the unchanged low-FP64 tile descent,
and the adapter's hardware refusal at 8,192 points.

The next fetch returned `670cc909b` after #3583 landed. C′ rebased
cleanly onto it. The bot had independently resolved the two textual
XC conflicts at `0caa0d145`. The local tree preserves that resolution,
with additional changes for the hardware guard, joint quote and tests.
The remote PR is temporarily draft to keep the bot-updated head from
entering the queue with the previous timing evidence.

B′ rebased cleanly on the first C′ tree. A read-only merge simulation
against `670cc909b` now conflicts in `src/scf/cuda/df_gradient_bridge.cu`.
The conflict is semantic. Upstream's occupied spectral response uses
`min(512, panel_capacity)` for every admitted caller. B applies that
cap to the qualified compact packed owner and uses `64` elsewhere.
The panel increment is already present on the fitted controls, and
keeping B's incumbent branch would change the merged selector for
other reached owners. Upstream also batches the response contractions.
C′ timing and B′ qualification require a revised declaration.

On NB3, only the first baseline build was launched. No qualification
or timed endpoint ran, and neither production ref was pushed by this
session. The registered worker and controls are unchanged. The current
source, matching branch heads and exact merge error are in
[the readback](master-and-heads.json).

For the next qualification, the existing `cuda_diis_work` progress
records provide observed Gram work and AO/history size. The route label
still uses the old 512-AO split. The operative staged-kernel condition
is `nbf >= 32 && history_capacity >= 2` in
`src/scf/cuda/scf_diis_kernels.cu`. Report both the raw label and the
actual path it denotes at the pinned source.

## Addendum 18a continuation

The coordinator registered the C′-alone decision at `edd8af46f`. B′
stays parked while we compare its proposed widths with #3583 on the
same controls. The remote C′ update was a merge by `njzjz-bot` with
parents `88e71e218` and `60b7dbeab`. Replaying that remote branch on
`670cc909b` reproduces the exact content of both conflict-resolution
files. The additional local paths contain only the approved scope,
quote, test and rationale updates. A qz formatter changed whitespace
in two C++ files. The current local head is `1fff85d6a`.

The final head passed the 104 focused qz host checks. Its full qz
workflow replay is running. The NB3 build chain is staged to advance
the first baseline to the refreshed master and then apply C′. The
qualification inputs record these identities and the registered
controls. They do not authorize a timed endpoint. The timing entry
requires the qualified control records and the SHA of a pushed
pre-timing declaration. [Preparation](C-only-preparation.json)

## Final qualification head

The first full qz replay passed core-b and core-c. Core-a's
`test_prepared_density_preserves_local_ao_component_precision` host
probe lacked the executed tile, batch launcher and free-memory query
interfaces used by the joint XC quote. The [compiler replay](C2-core-a-compile-before.txt)
reproduced all three missing interfaces. Test-only `79ceb8fc4` supplies
the host facts and makes a joint memory query fail if the ordinary
density path attempts one. [The focused rerun](C2-focus-after.txt)
passed all four tests. The full workflows are rerunning on this head.

The final build has the same native source identity as `1fff85d6a`.
The initial build, refreshed M2 and both C2 fingerprints are in the
[build windows](build-windows.json). Each AOT audit passed. The M2
fetch immediately before device qualification is pinned separately.

## Untimed qualification reader

The first untimed call returned within the frozen caps. Its reader
exited 1 with `ValueError: untraced native KS sizes or counts are missing`.
Master has no force-tile copy-out before C′. The stationary-force trace
on that call records the executed width. The reader now keeps the
original missing field and uses the trace for master only. It requires
C2's native copy-out and the trace to agree. No production, oracle,
numerical or timed-driver setting changed. The [first reader attempt](qualification-reader-v1/qualification.txt)
and its closed window are retained. Qualification restarted on the same
source after a fresh fetch.

## Upstream #3581 landed during qualification

The original M2/C2 untimed cohort passed all 42 cases at both arms.
[Qualification](pre-3581-analysis/QUALIFICATION.tsv) records resident
bytes, staged DIIS, tiles, indexed builds, panel and oracle errors.
[B's construction comparison](pre-3581-analysis/B/B-panel-comparison.tsv)
matches #3583 on all 16 reachable cases. Master advanced during this
stage, before any timing. The [#3581 checkpoint](post-3581/OVERLAP-3581.md)
records the clean rebase and byte-equal C increment. NB3 is rebuilding
both arms on the refreshed master, and the qz workflow replay is
running at the refreshed C′ head.
