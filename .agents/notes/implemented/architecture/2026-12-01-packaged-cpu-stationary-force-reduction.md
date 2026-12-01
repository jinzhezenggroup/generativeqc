# Decision: Package the ordered CPU stationary force reduction

Status: implemented
Date: 2026-12-01

The compatibility force loop already receives separately weighted atomic
components. Only their canonical unit-weight FP64 sum remained at the end of
the loop. Its existing TensorIR program and build-time lowering now share the
same sum constructor. Source coverage and order still come from the actual
stationary plan, not from a method-name table or dictionary insertion order.

Avoid a separate generated kernel or JIT cache entry for each molecule size:
generate fixed eight-atom tiles by source arity, then borrow the component
buffers and handle an uneven last tile in the native layer. Retain a private
candidate covering the whole output until every tile has passed; otherwise a
nonfinite late tile could expose results from earlier tiles. The native quote
includes that candidate and the tile scratch, and the caller additionally
reserves its output and borrowed pointer table within its existing arena.

An older package without the ABI keeps the previous bounded TensorIR route.
Failure or refusal after selecting the packaged route is final; retrying with
the old implementation would violate the same budget and failure contract.
The diagnostic interpreter remains an independent consumer, and no individual
integral or point derivative provider changes. This does not by itself retire
the Direct or mixed-range compatibility integral controller.

The regressions compare exact FP64 bytes (including cancellation and signed
zero) from single and multiple tiles, and verify exact-cap acceptance and
unchanged output on short or invalid requests. The fitted-force regression
compares the packaged result with both the old reduction and the native
complete force, and forbids TensorIR JIT on the admitted route.
