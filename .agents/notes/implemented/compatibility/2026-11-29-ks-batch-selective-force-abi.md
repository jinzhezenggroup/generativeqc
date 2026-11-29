# Decision: Require the native KS batch force routing ABI

Status: implemented
Date: 2026-11-29

If an outdated library lacked the prepared property query, Python previously
treated each item as non-admitted. If a mixed fleet lacked selective execution,
Python demoted the native items too. Both paths put Python in charge of routing
despite lacking a decision by the live prepared owner.

Fail before replay when the necessary binding is missing. A native refusal
still selects the existing qualified compatibility consumer where allowed;
neither a missing binding nor a failed native execute is that refusal. Keep the
ordinary execute call when no mixed selection is required and leave explicit
energy-only replay independent of the force-routing bindings.

Test both missing bindings and both strictness modes without allowing either
SCF replay or compatibility force work. Retain the mixed-fleet numerical and
failed-neighbor gates, and exercise the ECP compatibility component comparisons
by narrowing simulated admission, not by resurrecting the old ABI.

Related: #2227 (R6).
