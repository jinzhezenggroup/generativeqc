"""Negative lease control with a well-conditioned two-centre erf metric."""

import json
import math
from pathlib import Path
import sys

import numpy as np

from generativeqc import BasisProvenance, BasisSet, BasisShell, Calculator, ElementBasis, GridSpec, KsOptions
from generativeqc.profiles import canonical_hash


output, trace = map(Path, sys.argv[1:])
atoms = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.65)))
raw = {"H": [[0, [1.0, 1.0]]]}
# Identical exponent-1 s sources have an off-diagonal to diagonal
# ratio F_0(t) for t = rho*omega^2/(rho+omega^2)*r^2.
rho, omega, distance = 0.5, 0.3, 1.65
t = rho * omega**2 / (rho + omega**2) * distance**2
coupling = math.sqrt(math.pi) * math.erf(math.sqrt(t)) / (2 * math.sqrt(t))
spectrum = (1 - coupling, 1 + coupling)
# The fixture's two eigenvalues are well separated from the unchanged metric cutoff.
if spectrum[0] <= 1e-3 * spectrum[-1]:
    raise ValueError("full-rank fixture no longer has a well-conditioned erf metric")
aux_basis = BasisSet(
    "single-s-h",
    (ElementBasis(1, (BasisShell(0, ("1.0",), (("1.0",),)),)),),
    BasisProvenance("Analytic single-primitive fixture", "1", "CC0-1.0", canonical_hash(raw)),
    representation="spherical",
)
calculator = Calculator(
    method="wb97x-rks", basis="sto-3g", auxiliary_basis=aux_basis,
    basis_representation="spherical", device="cuda", density_fitting="cuda",
    precision="fp64", ks_options=KsOptions(grid=GridSpec.treutler(3)),
)
result = calculator.singlepoint(atoms, properties=("energy", "forces"))
events = [json.loads(line) for line in trace.read_text().splitlines()]
lease_bytes = sum(e.get("counters", {}).get("resident_truncated_raw_bytes", 0) for e in events)
spectral_slices = sum(e.get("counters", {}).get("response_spectral_raw_slices", 0) for e in events)
record = {
    "erf_metric_eigenvalues_divided_by_diagonal": spectrum,
    "route": result.ks_diagnostic.range_exchange_route,
    "converged": result.converged,
    "truncated_lease_bytes": lease_bytes,
    "spectral_slices": spectral_slices,
}
output.write_text(json.dumps(record, indent=2) + "\n")
if (not events or not record["converged"] or record["route"] != "fitted" or
    lease_bytes or spectral_slices or not np.isfinite(result.forces).all()):
    raise ValueError(f"full-rank negative control failed: {record}")
