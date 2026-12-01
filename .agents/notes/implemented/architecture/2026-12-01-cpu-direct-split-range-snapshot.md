# Decision: Publish Direct CPU range components from the live KS snapshot

Status: implemented
Date: 2026-12-01

The CPU Direct compatibility force now borrows the prepared exact-exchange
model and its live AO basis/density. Both full physical SR and LR coefficients
come from the prepared primary and range correction, not a Python method
table. Each operator uses the shared canonical AO contraction. Package the
runtime erfc leaf separately; computing SR by full-minus-LR can cancel the
small physical SR derivative. The native total-force correction remains a
distinct long-minus-short source and must not be published as the standalone
LR component.

The token and capacity checks precede numeric work; revalidate the token before
publishing either component or its work receipt. The LR stage reserves the
retained SR output, and the caller reserves the mutable and immutable outputs.
The quote excludes retained SCF storage and opaque recurrence scratch. An older
package or unsupported model may decline before admission; a quoted provider's
failure does not retry Python integral work.

Independent libcint fixed-density coordinate differences check erfc and erf
separately for RKS/UKS, with a p-shell case and exact/short/stale ABI checks.
This does not migrate the separate Direct Hcore/J route for composite models,
VV10, the already distinct mixed-DF response, CUDA, or general response.
See #2227 and the shared CPU exact-LR traversal decision.
