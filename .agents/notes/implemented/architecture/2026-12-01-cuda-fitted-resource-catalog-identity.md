# Decision: Match fitted CUDA resource providers against the selected catalog

Status: implemented
Date: 2026-12-01

A selected library's named KS catalog owns provider graph and spin identity
for CUDA fitted resource admission, even when the request supplies an already
resolved method. Previously this admission step recreated canonical MethodIR
in Python, so a linked quote could depend on the offline catalog even after
the requested graph was already known.

Keep the existing force, energy carrier, nonlocal, and numeric-capability
gates. A miss in an advertised catalog is authoritative for that selector;
an offline or legacy request without a catalog still uses the offline
comparison. Shape inventory and provider capacity do not change.

Refs #2227 (R5).
