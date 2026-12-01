"""Independent CPU endpoint and repeated auditor-seed lifecycle receipt."""

from __future__ import annotations

import json

import numpy as np
from generativeqc import PrecisionCalculator, PrecisionPolicy
from generativeqc.precision_policy import ObservableTarget, TargetAccuracy
from pyscf import gto, scf

atoms = (("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7)))
target = TargetAccuracy(
    (
        ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),
        ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1e-7),
    )
)
calculator = PrecisionCalculator(
    method="rhf",
    basis="sto-3g",
    device="cpu",
    policy=PrecisionPolicy(profile="fp64", target=target),
)
identity = calculator._candidate._library.generativeqc_get_source_identity().decode()

molecule = gto.M(
    atom=atoms,
    unit="Bohr",
    basis="sto-3g",
    charge=0,
    spin=0,
    verbose=0,
)
reference = scf.RHF(molecule)
reference.conv_tol = 1e-14
reference.kernel()
reference_energy = float(reference.e_tot)
reference_forces = -np.asarray(reference.nuc_grad_method().kernel())

records = []
with calculator.prepare_batch([atoms]) as prepared:
    for replay in range(2):
        batch = prepared.execute(strict=True, properties=("energy", "forces"))
        item = batch.items[0]
        audit_calls = batch.precision_validation["audit_calls"]
        if len(audit_calls) != 1 or not audit_calls[0]["completed"]:
            raise AssertionError(
                "prepared precision endpoint did not complete one audit"
            )
        if replay == 0 and audit_calls[0]["warm_start_used"]:
            raise AssertionError("first independent audit unexpectedly consumed a seed")
        if replay == 1 and not audit_calls[0]["warm_start_used"]:
            raise AssertionError(
                "second independent audit did not restore its own seed"
            )
        energy_error = abs(item.energy - reference_energy)
        force_error = float(np.max(np.abs(item.forces - reference_forces)))
        if energy_error > 1e-8 or force_error > 1e-7:
            raise AssertionError(
                "prepared CPU endpoint exceeded independent PySCF gates"
            )
        records.append(
            {
                "replay": replay,
                "energy": item.energy,
                "energy_abs_error": energy_error,
                "maximum_force_abs_error": force_error,
                "audit_warm_start_used": audit_calls[0]["warm_start_used"],
                "audit_seed_bytes_retained": batch.precision_validation[
                    "audit_seed_bytes_retained"
                ],
                "candidate_seed_bytes_retained": batch.precision_validation[
                    "seed_bytes_retained"
                ],
            }
        )

print(
    json.dumps(
        {
            "native_source_identity": identity,
            "status": "success",
            "method": "RHF/STO-3G",
            "reference": "PySCF RHF, converged to 1e-14 Eh",
            "reference_energy": reference_energy,
            "records": records,
        },
        sort_keys=True,
    )
)
