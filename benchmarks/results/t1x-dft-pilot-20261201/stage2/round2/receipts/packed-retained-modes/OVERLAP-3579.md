# #3579 overlap and rebase

Read the full 22-file diff of the merged revision
`a0db0526fecd6c9bab2a9299e3a4987081f16b7e` against its parent
`8db4702deec08a798eca0f99a1aa8fc314a2f87e`. The fetch returned the
merged revision as master. The rebased refs preserve the earlier pushed
qualification heads. B stacks on the rebased A and C shares
the envelope commit independently.

## Source prediction for the registered controls

| State | Master Automatic | A, with #3579 in the base |
| --- | --- | --- |
| Full-range J/K fit | Already resident dense (enum 0). The full metric rank and stored height remain the logical auxiliary count. | A changes the layout to packed-single (enum 2) when the fit is full-rank. The stored height is still the logical auxiliary count. |
| Admitted erf fit | Already resident dense (enum 0). The retained rank is deficient, and the dense symmetric-whitened tensor keeps its full auxiliary height. | A selects packed-single (enum 2). #3579 stores only retained eigenmode rows and narrows the occupied value GEMMs to that height. The packed AO pairs and raw generation domain still use the original auxiliary functions. |
| Refused erf fit | Response refusal precedes materialization. The exact correction and analytic force retain their existing route. | The proposed packed erf fit is refused at the same guard before any rows are stored. The packed primary survives and the exact correction follows the same route. |
| Fitted erf force | The spectral force response uses the full logical metric and its incumbent 64-column panel bound. | B can increase the force panel only after A selected the packed owner. Relative to D10 the panel still uses the full-space response capacity and logical auxiliary count, rather than the stored value height. |
| Main force routes | Same fitted spectral response or exact correction. | Same orthogonal-projector derivative and exact fallback. #3579 enables a bounded Coulomb-majorant LR shell screen on the established promoted shell path and a complete-panel erf metric Hermite derivative where its own layout and capacity permit. Those are upstream kernel-level differences. |

The Automatic prediction is for the registered control sizes. It comes
from the dense-resident reference selection and #3579's guard
`!stores_full_three_center` for the promotion. The promotion is broader
for other eligible workloads. It requires a streamed source, rank
deficiency, unbudgeted Automatic live resources, scratch and a
headroom check before switching representation.

The compression is a change of coordinates in the retained subspace.
For the retained eigenvectors and eigenvalues, the compact array
satisfies `E₊ᵀE₊ = AᵀM⁺A`. The rectangular value contraction
consumes its actual stored height. The force path keeps the original
full-space spectral pseudoinverse derivative. The cutoff remains
`1e-10 × λmax`, and the existing response refusal is evaluated before
either compressed residency or a fresh materialization.

The other merged hunks reserve occupied scratch for UKS, admit eligible
ECP derivative/AO-map paths, account for the retained map before the
one-electron derivative, clear projected warm state on a strict retry,
and preserve symmetric physical CPU DF matrices. The cutoff and KS
stopping tests are unchanged in the merged diff.

Source at the rebased tree
`src/scf/cuda/df_plan_setup.cpp:893–962, 974–1107`,
`src/scf/fock_prepared.cpp:832–851, 890–928`,
`src/scf/cuda/df_occupied_exchange.cpp:250–383`,
`src/scf/cuda/df_gradient_bridge.cu:1080–1088, 1394–1414, 1499–1624, 1734–1746, 2024–2038, 2550–2563`.

## Observed post-merge comparison

The fresh master materialized a dense primary on all 42 control-levels
and a dense erf owner on the 16 fitted calls. The stored height was the
logical auxiliary count. No streamed-to-resident promotion occurred on
these inputs. A selected the same packed pair and raw-generation domain
observed in D10. The actual full-range resident factors still stored the
logical auxiliary height. In the 16 admitted erf calls, the stored height
was the retained rank. Frame 9 loaded 428 retained erf rows on each grid,
from 743 in the archived D10 layout. The master record verifies dense
storage and row height. The D10 and rebased packed traces carry the
explicit rank readback.

The 26 refused erf calls materialized one owner and kept exact erf replay
and force. All 16 fitted calls kept the same retained rank, response
admission, spectral panel and stationary force route. The fitted force
trace changed in two places from D10. The upstream erf shell screen
enabled and skipped zero recorded tasks, and the upstream Hermite
metric derivative launched once per call. These changes come from the
shared #3579 base. The case-level ledger records the storage and kernel
changes separately. The two builds passed the frozen independent oracle
checks on every control and kept the same convergence and physical work.
[Control-level ledger](control-comparison.tsv) · [Aggregate evidence](engagement/summary.json)
