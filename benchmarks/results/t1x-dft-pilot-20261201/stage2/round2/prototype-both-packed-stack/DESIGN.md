# Diagnostic stack on merged #3575

The diagnostic build starts at `562716ab8c0b1391e2635f29cf337a8d514c9e1d`. Its only new commit is `de081a8dd0d264ed9f81bd8c02c4eb464ae15355`. It excludes #3577. The source record and parent-relative patch describe the build, while the source receipt also identifies the incremental compiler overlay.

The owner switch selects packed-single for the restricted fitted full-range and erf owners. Automatic remains the default. The attempt to prepare the erf owner still runs the merged metric gate before materialization. Refusal retains the full-range owner and takes the checked exact replay route when admitted. The switches for the two F5(c) probes can be isolated individually. The launch configuration does not carry the earlier fixed-128 panel switch, F1 or F2.

## What repeats in the erf derivative

For a deficient metric and an occupied factor, the spectral response emits `W` derivative panels over the **auxiliary basis dimension**. Each iteration over `begin` calls `consume` once for the current panel. The gradient bridge forwards the clipped auxiliary shell view into the generated panel dispatcher. The dispatcher iterates its allowed angular classes. The generated group launcher skips empty classes and submits one derivative kernel per nonempty class. The Cartesian differentiation is inside those launches. Neither the occupied rank nor a loop over Cartesian directions determines the host launch count. Capacity retries can reduce the tile, while the incumbent spectral tile has a ceiling of 64 even with ample headroom.

- `src/scf/cuda/df_response_weights.cu:1811–1900` forms the occupied spectral adjoint, then visits the auxiliary panels.
- `src/scf/cuda/df_gradient_bridge.cu:1079–1087,1706–1774,1788–1841,2420–2543` selects the response, bounds the tile and dispatches each panel to the derivative consumer.
- `src/scf/cuda/df_shell_derivatives.cu:50–81` dispatches by angular class. `src/scf/cuda/df_shell_launch.cuh:208–258` submits the corresponding kernel when its class has work.

The dense diagnostic at frame 9 recorded 318 erf launches across 30 classes, with 8–12 launches per class and 40.81 ms busy at L3. Full-range J and K each used 30 launches and about 7.8 ms. The d-bearing erf classes used variant 0 and Boys polynomials. Source [F-probe shell-class receipt](../receipts/no-code/f-probe/force-shell-classes.json).

F4 keeps the force provider and raises the tile ceiling to 512. The existing workspace limit, shell-norm reserve and allocation retry can choose a smaller tile. Under full capacity the panel counts are as follows. An individual class can launch fewer times if it does not intersect every panel. The stack trace records the executed tile and the counts per class.

| Fitted frame | erf metric rank | Auxiliaries | Panels at 64 | Panels at capacity capped at 512 |
| --- | ---: | ---: | ---: | ---: |
| rxn1312:1065 | 237 | 376 | 6 | 1 |
| rxn0874:1015 | 274 | 530 | 9 | 2 |
| rxn2011:1051 | 308 | 564 | 9 | 2 |
| rxn6577:110 | 342 | 659 | 11 | 2 |
| rxn1024:1019 | 353 | 634 | 10 | 2 |
| rxn6065:103 | 402 | 745 | 12 | 2 |
| rxn5941:0 | 409 | 743 | 12 | 2 |
| rxn5941:9 | 428 | 743 | 12 | 2 |

Ranks and auxiliary sizes come from the previous [per-owner engagement](../receipts/ps-owner-split/engagement.json.gz). The two panel columns apply ceiling division to the recorded auxiliary sizes. The fixed-128 P3 tile remains separate historical evidence.

## What engages on the packed stack

F3 batches only the spectral `W` products. It reuses the four metric matrices after the metric consumer has been enqueued on the owning stream. It splits a tile when the scratch or BLAS extent requires it, and handles one-column tails through the original calculation. It preserves the original per-auxiliary raw projection and spectral adjoint. The all-`Q` variant requires the absent dense F1 raw lease. The full-range packed exchange uses the occupied factor and final projection and bypasses the full-rank dense panel variant. See `src/scf/cuda/df_response_weights.cu:1857–1896,1968–2015` and `src/scf/cuda/df_gradient_bridge.cu:1604–1689,1830–1888`.

F5(b) uses the original centre walk and stable ordering with strict device-side distance evaluation. The geometry check compares the complete point permutation when exercised. F5(c) covers deferring the unused fallback core seed and copying the immutable one-electron values from the identical full-range geometry into the fitted erf owner. An exact correction does not borrow those values. Direct can exercise the seed and grid probes independently. Final energy, forces and SCF history must be bit-identical for these switches, including on the combined stack. See `src/dft/cuda_xc.cpp:449–516`, `src/dft/cuda_ks.cpp:1640–1738,3136–3146`, `src/methods/dft_method.cpp:3537–3556` and `src/scf/fock_prepared.cpp:497–519`.
