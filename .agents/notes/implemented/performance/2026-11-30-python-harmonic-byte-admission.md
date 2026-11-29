# Decision: Size supplied-Hessian analysis by dense storage

Status: implemented
Date: 2026-11-30

The standalone analyzer defaulted to 600 Cartesian coordinates even on hosts
that could comfortably run larger dense eigenproblems. An unconditional larger
integer has the same failure mode. Use a byte budget by default: 128 MiB for
modeled FP64 panels and vectors, without claiming an aggregate RSS or vendor
BLAS workspace bound. Preserve a caller-selected coordinate ceiling as an
alternative; if the caller sets both ceilings, require both to fit.

The preflight runs before Hessian conversion, which can itself produce a dense
copy. Budget choices are not numerical inputs to the eigensolver, so the v2
receipt identifies arrays and numerical conventions without admission controls.
This change neither bounds cubic eigensolver work nor alters the masses,
symmetry gate, rigid rank or eigensolver.

In local opt-in verification, an identity Hessian with equal 2 dalton masses
produced the analytic projected eigenvalue 0.5 for every vibrational mode.
603 coordinates fit the default and the exact 46,696,320-byte estimate, with
1.72e-15 maximum eigenvalue error. 1026 coordinates required an explicit
135,005,184-byte budget and agreed within 2.05e-15. A sentinel Hessian confirmed
coordinate and byte refusals happen before array conversion. The existing
Python tests run unchanged; the wide checks do not run in required CI.
