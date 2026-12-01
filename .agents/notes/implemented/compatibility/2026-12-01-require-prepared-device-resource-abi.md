# Decision: require the native prepared device resource owner

Status: implemented
Date: 2026-12-01

## Problem

The Python budgeted CUDA preparation path could use ordinary native prepare
under a frontend-bound private ledger if the installed library was missing
the public prepared resource entry point. This made a stale-library failure
look like device-owner admission, even though the native prepared object did
not own the typed resource handle.

## Decision

Both prepared batch and singleton paths require the full typed create,
prepare, observe and destroy transport. Reject missing transport before any
ledger allocation. A selected native refusal is still final. SDK consumers
already target the current ABI. Standalone allocation instrumentation keeps
its explicit private-ledger path; budgets on CPU and bounded in-owner
scientific fallbacks are unaffected.

CUDA DF fleet sizing also requires the compiled inventory owner, including
host-only resource queries. The previous Python composer stays in the test
suite as a differential oracle, not in the installed package. The Direct HF
portable composition has a separate contract and is not changed here.

## Evidence

`tests/python/test_native_prepared_resources.py` omits each required entry
point in both prepared constructors and forbids public and private allocation
on incomplete transport. Its adjacent complete-ABI tests exercise successful
admission, rejection, malformed diagnostics and partial-handle cleanup.
`tests/python/test_hf_df_fleet_resources.py` compares the compiled DF owner's
complete publication against the historical composer, checks retention and
exact/one-byte-short gates, and exercises missing or invalid native quotes.

## References

#2227, #933; `docs/maintainer/resource_planning.md`.
