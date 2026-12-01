# Decision: Lower bounded linalg and retain MP2 equation identity

Status: implemented
Date: 2026-11-29

## Decision

Generic diagonals use a reshape and a bounded static gather along the final
matrix axes. A generic trace reduces that gather; its adjoint scatters rather
than constructing an identity tensor. Scientific diagonals only admit equal row
and column domains with zero offset, and the typed zero-offset trace retains
its canonical repeated-label contraction. Real vector outer products use
broadcast and elementwise multiply. These lowerings reuse TensorIR and do not
admit symbolic solvers, decompositions, or FFT.

Restricted conventional and density-fitted MP2 use the compiler namespace for
TensorIR input, broadcasting, products, contractions and slicing. The direct
TensorIR signed sum remains for the exact four-input denominator and
noncanonical response, because reassociating the sum with binary array syntax
can change roundoff and serialized identity. Native method orchestration,
integral providers and solver policy stay with their original owners.

## Rejected alternatives

A one-hot mask for extraction or a reduction for the outer product can lose
signed zero; the gather and direct multiply preserve it. Using the annotated
trace's repeated-label VJP for generic matrices with an offset caused CUDA to
allocate a dense identity operand: job 12417 reached a 104,996,624-byte peak
against the 67,108,864-byte default budget. Generalizing the canonical
scientific contraction to every positional diagonal would also erase the
distinction between standard axis positions and strict index domains.

## Evidence

Slurm job 12418 passed all 15 linalg cases on an RTX 5090 at `sm_120` with the
unchanged resource budget. The gates compare against `array-api-strict` and
NumPy, including independent analytic JVP/VJP values and the adjoint dot
identity; native cases disable reference execution. Positive and negative
offsets, off-matrix offsets, zero extents and signed zeros are exercised.

Against the pre-migration worktree based on `7c7aca16d`, `Program.dumps()` for
`energy_program((2, 3, 2, 4), differentiable=True)`,
`df_energy_program(2, 3, 4)` and `df_energy_response_program(2, 3, 4)` are
byte-identical, as are the generated MP2 host headers and CUDA sources. This
was a one-time migration comparison, not a permanent source-spelling test.
`tests/python/test_df_mp2_equations.py` continues to check the ordered energy
and analytic factor, spectrum and noncanonical Fock response against
independent computations.

## Revisit when

Revisit the signed sum only with an explicit exact-order frontend primitive or
new independent scientific qualification of a deliberate identity change.
Revisit broadening linalg only when the new operations have corresponding
owned lowering, derivative, finite-domain, and resource gates.

## References

- Issue #2111
- [Compiler frontend](../../../../docs/developer/array_api_frontend.md)
