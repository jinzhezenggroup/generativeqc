# Superseding PS‑1 and F1 projection record

This receipt supersedes the fitted cost calibration in `516227874`. The original data and projection remain in the branch history. The paired estimator and the null fixture ran on qz with Python 3.13.12. Float differences in the corrected null were at most 2.220446049250313e−16 against the independently frozen zero-credit fixture. The legacy null produced tune points of 0.7891906080 and 0.8915920309 even though every paired saving was zero.

| Grid | Fitted calibration | Tune point | Tune lower | Development lower | Equivalent additional uniform fitted saving | Branch A margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L3 | Relative | 1.3616048450 | 1.2996665596 | 1.3006208245 | 15.0659% | 14.1564% |
| L3 | Absolute sensitivity | 1.4977525719 | 1.4296210383 | 1.4203810224 | 22.8457% | 14.1564% |
| L5 | Relative | 1.2744039176 | 1.2401941020 | 1.2403278344 | 11.1469% | 14.6299% |
| L5 | Absolute sensitivity | 1.3238801497 | 1.2883422051 | 1.2855687903 | 14.4234% | 14.6299% |

The model uses the measured PS‑1 candidate exact endpoints for the three criteria. The equivalent uniform saving holds exact costs at the C1 inputs and asks how much further uniform savings the original P3-inclusive fitted baseline needs to reproduce the packed candidate's binding result. Packed replaces the P3 fitted credit. Both calibrations clear the three criteria at both levels. L5 misses the additional margin under both calibrations, so the branch remains **B**. Addendum 7 still requires the per-owner split and holds fitted-dense GPU work.

F1's bin-wise cold relative credits at L3 were 1.923%, 2.844%, 3.983%, 4.679%, 4.470% and 4.604%. At L5 they were 0.514%, 2.771%, 2.621%, 2.953%, 2.449% and 3.222%. The F1-only projection is equivalent to 2.194% and 1.461% further saving relative to the P3 baseline at the two binding criteria. Even assuming an independent multiplicative combination with P3, the equivalent further credits would be 4.140% and 2.694%, below the required 9.438% and 9.753%. That combination has no measured credit. The earlier cold-ms subtraction is withdrawn. F1 remains held.

## Source check of the remaining prototypes

| Prototype | Applicability with packed-single |
| --- | --- |
| F3 spectral weight batching | It can engage on an admitted rank-deficient fitted erf force on either storage. Both-packed PS‑1 retained this spectral-occupied route on all eight fitted controls per grid. F3's separate all-Q raw projection needs the F1 `spectral_raw` lease, which is absent on packed erf. Queue the weight batching independently if a packed route proceeds. See `src/scf/cuda/df_response_weights.cu:1872–1878,1929–1950` at `9a5835e33` and `src/scf/cuda/df_force_response.cpp:726–731` at the same revision. |
| F3 full-range batching | The full-rank panel contraction can still engage with a dense full owner, including the erf-only split arm. In PS‑1 both-packed controls the full exchange used the occupied packed-factor response, which dispatches separately. Use F3's full-rank panel variant only where that panel path remains active. See `src/scf/cuda/df_response_weights.cu:752–829,2022–2074` at `9a5835e33`. |
| F4 | The larger response tile is selected by `spectral_occupied` and the live workspace allowance. It can engage on packed or dense fitted erf with that route, including all fitted PS‑1 cases. On an exact erf fallback there is no fitted-erf spectral response. Queue F4 after the packed-route review. See `src/scf/cuda/df_gradient_bridge.cu:1078–1086,1717–1728,1804–1856` at `ef7b180f5`. |
| F5(b) | The bounded CUDA spatial grouping uses the canonical grid and atom inventory and has no fitted-storage predicate. Queue it for eligible packed DF and Direct. See `src/dft/cuda_xc.cpp:456–494` at `53e2d27d9`. |
| F5(c) | The defer-core-seed path uses restricted, range-separated, non-VV10 and precision guards independent of DF layout. Queue it for both integral modes. The second change borrows values-only one-electron integrals for a fitted range owner over the identical primary geometry, so it can engage with either storage in DF. Direct can only use the lazy seed. See `src/dft/cuda_ks.cpp:1644–1652` and `src/methods/dft_method.cpp:3536–3552` at `448b9030a`. |

All are held for the §4 review. F1 and F2 keep their existing branches and receipts.
