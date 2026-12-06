"""A rank-one RKS response with an analytically redundant auxiliary basis."""

import json
from pathlib import Path
import sys

import numpy as np

from generativeqc import BasisProvenance, BasisSet, BasisShell, Calculator, ElementBasis, GridSpec, KsOptions
from generativeqc.profiles import canonical_hash

output, trace = map(Path, sys.argv[1:])
atoms = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.65)))
raw = {"H": [[0, [1.0, 1.0]], [0, [1.0, 1.0]]]}
shell = BasisShell(0, ("1.0",), (("1.0",),))
aux = BasisSet("two-identical-s-h", (ElementBasis(1, (shell, shell)),),
               BasisProvenance("Analytic duplicated basis fixture", "1", "CC0-1.0", canonical_hash(raw)),
               representation="spherical")
calculator = Calculator(method="wb97x-rks", basis="sto-3g", auxiliary_basis=aux,
                        basis_representation="spherical", device="cuda", density_fitting="cuda",
                        precision="fp64", ks_options=KsOptions(grid=GridSpec.treutler(3)))
result = calculator.singlepoint(atoms, properties=("energy", "forces"))
events = [json.loads(line) for line in trace.read_text().splitlines()]
keys = ("response_spectral_occupied_rank", "response_spectral_batched_projected_slices",
        "response_spectral_batched_weight_slices", "response_spectral_raw_lease_slices")
counts = {k: sum(event.get("counters", {}).get(k, 0) for event in events) for k in keys}
record = dict(energy=result.energy, forces=result.forces.tolist(), converged=result.converged,
              route=result.ks_diagnostic.range_exchange_route, iterations=result.iterations,
              fock_builds=result.ks_diagnostic.fock_builds, counts=counts)
output.write_text(json.dumps(record, indent=2) + "\n")
if not result.converged or not np.isfinite(result.forces).all():
    raise ValueError(f"invalid rank-one qualification endpoint: {record}")
