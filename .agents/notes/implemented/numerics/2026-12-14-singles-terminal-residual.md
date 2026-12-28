# Decision: Return CABS singles amplitudes and residual at the same iterate

Status: implemented
Date: 2026-12-14

## Problem

A stiff Sylvester equation may alternate at the rounding floor.
A final correction after the last residual evaluation paired the
updated amplitudes with the previous residual in the stationary
energy. A separate CUDA precondition also bypassed refinement
when only the initial residual exceeded tolerance.

## Decision

Share the compensated host refinement after the initial CPU or
CUDA solve. Check both the residual and the exterior spectrum.
Permit four corrections. Evaluate the residual at the final iterate
before the energy and the Fock adjoint. Keep the existing stopping
and denominator tolerances. Check for nonfinite arithmetic at
the device boundary and after host refinement.

## Evidence

The two scalar Sylvester cases in test_f12_runtime.cpp reconstruct
the returned residual and energy directly from the final amplitude.
One case exercises the residual-only entry condition. The CUDA
regression also requests the result without the Fock adjoint.
