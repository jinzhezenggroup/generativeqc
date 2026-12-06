# Storage scope at the stack checkpoint

Both variants require a singleton restricted CUDA FP64 fit with spherical orbital shells through d and auxiliary shells through g. Use 64–124 orbital AOs and 376–761 auxiliary functions. Require a dense retained owner under the existing Automatic policy and a checked packed-single quote from value preparation through the stationary force. Count both live owners, the final occupied projection and derivative resources. Preserve any explicit layout or caller budget. A refused packed quote leaves the incumbent Automatic plan in place.

The **erf owner** qualifies when it is exchange-only, the existing metric-response gate admits it and the retained metric rank is deficient. Early refusal still goes through #3575, where the exact correction may retain its canonical integrals under the existing quote and can recompute on capacity refusal. The **full-range owner** qualifies only for a J/K fit with an admitted full-rank metric and an admitted stationary occupied response. The pure-Coulomb owner has a separate planner.

- **W** applies those conditions independently to each owner, including the full-range owner of an eligible global hybrid or RI-JK RHF reference.
- **N** adds a concurrent erf exchange owner to the full-range condition. The concurrent owner may be admitted or refused before value materialization. All 21 measured controls have this owner pair. N covers those controls directly.

The coordinator's archived measured-only variant N′ further requires the absence of nonlocal correlation. It would exclude VV10 on the same sizes and preserves the below-1,024 auxiliary bound explicitly. This is a scope decision for Claude's checkpoint, with production selection still using Automatic. [Coordinator scope record](../../../round2-design/ADDENDUM8a-storage-rule-variant.md)

## Scope across printed conditions

| Printed condition | Within the shape envelope | Potential reach |
| --- | --- | --- |
| Transition1x ωB97X DF | All counted tune and development shapes | W and N can reach both owners. A refused erf fit has no packed fitted tensor. |
| Transition1x ωB97M‑V DF | Same basis shapes on the same allowed geometries | W and N could reach both owners, subject to independent VV10 route and quote checks. N′ excludes this condition. |
| Water-cluster HF and global hybrids | The 12-atom def2-SVP rows are 96/452 | W can reach RHF, B3LYP, PBE0 and M06-2X full J/K. N does not reach these rows. |
| Water-cluster ωB97M‑V | The 12-atom def2-SVP row is 96/452 | W and N can reach both fitted owners, subject to the traced metric and quote. N′ excludes this row. |
| Water-cluster semilocal and rMD17 | Some def2-SVP sizes can overlap | J-only fitting has neither eligible exchange owner. |
| CCSD(T)/CBS RI-JK | The routine cohort's auxiliaries are at most 278. The QM7 DZ C3 and C4 shapes are 82/394 and 106/510 | W can reach those two RHF reference owners. N does not reach their full-range-only references. |
| sGDML full-DF | Malonaldehyde 90/442 and benzene 114/558 fit | W can reach their RI-JK RHF references. Toluene and ethanol are outside the bound. |
| Single-basis DF-CCSD(T) vs Psi4 | C3 82/394 and C4 106/510 fit | W can reach the RI-JK RHF on the full-DF path. The separate exact RHF control has no fitted reference owner. |
| CRBH20 | 22 of 40 DZ shapes fit. TZ and QZ exceed the orbital limits | W can reach those RI-JK RHF references. N does not reach them. |
| HORM, cc-pCVTZ exact-reference geometries and correlation-only sGDML | The reference fits are absent | The latter two use separate correlation fitting. A fresh correlation source explicitly creates a streamed metric owner, independent of the Automatic retained SCF layout. |

The archived [shape and reach inventory](../packed-storage-scope/SCOPE.md) supplies these basis dimensions. The owner trace can distinguish the reference quote from a correlated calculation reusing its metric and from a fresh streamed correlation owner. `src/methods/rccsd_method.cpp:220–238,394–405`, `src/hf/df_reference.cpp:42–66`, `src/cc/df_source_cuda.cu:152–179,221–239`.

The CPU-prepared [trace collector](../../notebook-prep/trace-printed-df-storage.py) records per-owner storage and rank, the response and preparation decisions, and the value and response quotes from the native progress trace. The fixture inventory pins the shapes. Capture requires a named variant and the matching published input command and its hashes. It accepts only registered counted tune IDs for Transition1x. No per-condition capture has been launched.

## Printed numerical statements

The default cutoff is `1.0e-10` in `src/scf/types.hpp:143`. The CUDA setup factorizes the metric with `xsyevd` (`src/scf/cuda/df_plan_setup.cpp:801–817`), sets the absolute threshold to the relative threshold times the largest eigenvalue, and retains modes above it (`885–899`). The Automatic Cholesky whitening trial for a full-rank packed owner starts at 1,024 auxiliaries (`978–1019`), above the proposed limit. Packed spectral W batching and derivative panel sizing do not alter this decision.

The existing packed-single regression checks the native ωB97M‑V analytic gradient against a centered difference of the independently fitted energy, `tests/python/test_range_separated_df.py:320–342,346–380,381–401`. The current ωB97X stack's independent fitted E+F witness is frame 9. At L3 its absolute energy difference is 9.3564267445e-11 Eh and its maximum force-component difference is 4.6607576809e-6 Eh/Bohr. At L5 the corresponding differences are 9.9760200101e-11 Eh and 4.7969188670e-6 Eh/Bohr. Both used packed storage for both fitted owners and 14 physical Fock builds. [All-on oracle readback](stack-numerics-qz.txt)

## Final measurement counters

Carry 7a §3 to the final measurement. Count #3577 geometry-only erf recomputation, #3575 retained DF erf corrections, and any adopted packed selection, along with each path's canonical or Automatic alternative. Give counts per printed arm and grid level. No new held-out inputs are needed for the checkpoint.
