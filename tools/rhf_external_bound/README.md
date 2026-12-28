# Closed-shell F12 external audit

The bounded external-audit build keeps the original Davidson status and the T-slot Ritz value. A caller can request a separate, full-space check on the final whitened FP64 inputs. Only set GQC_RHF_AUDIT_BOUND=1 in a dedicated worker that requests the external check and a report, with the standard automatic host budget. Explicit host limits, UHF, missing reports, and an absent flag disable the extension. The optional workspace is capped at 1 GiB of dense arrays. Measure the full process separately, including BLAS and retained orbital columns.

Read the independent result using read_bound.py before destroying that same report. Supply the primary T slot MO count and occupied count from the same calculation. To recover those dimensions and check frozen and active subspaces independently, request GQC_RHF_AUDIT_OCCUPIED=1. The report owns a copy of the occupied columns. No call changes the external verdict, warning, or label.

The 15 FP64 fields give outcome, dimension, explicit bytes, budget, pivot, skew, reconstruction, rounding allowance, lower bound, original dimension, searched dimension, Hessian actions, Ritz value, residual norm and original external status. Only outcome 6 with a strictly positive independently checked lower bound provides additional evidence. A successful read alone makes no stability claim. Keep legacy baselines and isolated jobs separate.

The guarded RHF virtual VJP uses the original active-space budget and records completed blocks after the CUDA finite check. Use the existing F12 profile for counts and wall times. The amplitude profile includes the energy seed. Inspect route records for the homogeneous amplitude calls separately. There is no runtime switch to select a different tiling algorithm. This change leaves the UHF and Lambda solvers unchanged.

Standalone CPU checks live in verify.cpp and report.cpp. They exercise the matrix-free action, negative curvature, constrained workspace, failed read atomicity and isolation across reports. Complete same-device paired gates still require independent energy, force, finite difference, stability, continuity, resource and timing evidence.
