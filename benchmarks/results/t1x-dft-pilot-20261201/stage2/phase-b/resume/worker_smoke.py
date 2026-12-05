"""Read-only diagnostic compatibility check on a synthetic water geometry."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory))
import dft_stream as worker

engine, basis_directory, output = sys.argv[1:]
basis = Path(basis_directory)
path = Path(output)
path.mkdir()
with (directory / "dft_stream.py").open("rb") as script:
    assert hashlib.file_digest(script, "sha256").hexdigest() == (
        "8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de"
    )
args = SimpleNamespace(
    out=path,
    orbital_basis=basis / "bse-6-31g_st_-v1.json.xz",
    aux_basis=None,
    jk="direct",
    method="wb97x",
    grid_level=3,
    nlc_grid_level=None,
    energy_only=True,
    gqc_energy_tolerance=None,
    gqc_density_tolerance=None,
    g4p_conv_tol=None,
    g4p_conv_tol_grad=None,
)
atoms = [("O", (0., 0., 0.)), ("H", (1.43, 0., 1.11)), ("H", (-1.43, 0., 1.11))]
factory = worker.gqc_runner if engine == "gqc" else worker.gpu4pyscf_runner
captured = None
if engine == "gqc":
    from generativeqc import PrecisionCalculator

    original = PrecisionCalculator.singlepoint

    def observe(self, *args, **kwargs):
        global captured
        captured = original(self, *args, **kwargs)
        return captured

    PrecisionCalculator.singlepoint = observe
run, settings = factory(args, [symbol for symbol, _ in atoms])
timing = {}
energy, _, converged, describe, _ = run(atoms, timing, True)
assert "wall_end_unix" in timing
description = describe()
names = ("mixed_stage_fock_builds", "strict_stage_fock_builds", "post_scf_fock_builds")
observed = {key: description[key] for key in names} if engine == "gqc" else {
    key: settings[key] for key in ("level_shift", "init_guess")
}
precision = getattr(captured, "precision", None) or {}
print(json.dumps(dict(engine=engine, energy_eh=energy, converged=converged,
                      values=observed, versions=settings.get("versions"),
                      native_counters_valid=precision.get("operator_work_counters_valid")),
                 sort_keys=True), flush=True)
assert converged
if engine == "gqc":
    assert all(observed[name] is None for name in names), observed
else:
    assert observed == {"level_shift": None, "init_guess": "minao"}, observed
