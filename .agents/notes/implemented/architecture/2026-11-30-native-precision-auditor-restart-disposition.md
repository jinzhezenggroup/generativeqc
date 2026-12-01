# Decision: Bind audit restart policy to the native seed owner

Status: implemented
Date: 2026-11-30

The prepared precision facade previously read a native seed slot's presence and
identity, then supplied those facts to a separate native policy query. The
paired native owner now evaluates the same role policy directly on its slot.
Python still supplies the prepared model/geometry identity and transports the
selected action under the same facade lock; it does not reconstruct lease facts.

Only a matching independent auditor can restore; fallback verification stays
cold. A stale slot also runs cold but is not dropped merely because the policy
reports it stale. Retain it until a replacement capture succeeds, preserving
the prior entry if export or resource admission fails.

Keep numeric restore as a checked native transaction separate from disposition.
Python must stage facade metadata and validate host admission only on a selected
restore, and it publishes metadata only after a successful native restore. The
native transaction still rechecks identity at restore. Folding everything into
one callback-free restore call would stage metadata on cold paths or bypass
the existing host accounting. This change does not move owner construction or
execute an auditor in native code.

See #2227 (R4), the native warm snapshot tests, and the prepared precision fleet
tests for cold fallback, stale history, resource refusal and failed replacement.
