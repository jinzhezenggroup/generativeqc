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
