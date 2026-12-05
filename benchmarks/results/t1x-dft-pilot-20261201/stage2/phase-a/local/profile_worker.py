"""Off-block diagnostic sidecar around the frozen L3 E+F worker."""
from gzip import open as gzopen
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import cupy as cp

root, work, local, mode, stream, level_text = sys.argv[1:]
level = int(level_text)
root, work, local = map(Path, (root, work, local))
sys.path.insert(0, str(work / "stream"))
import dft_stream as base

with gzopen(root / "stage2/phase-a/cases.json.gz", "rt") as f:
    data = json.load(f)[stream]
symbols = data["symbols"]
frames = data["frames"]
limits = json.loads((work/f"stream/gates-measure-wb97x-l{level}-589b5c1.json").read_text())
local.mkdir()
basis = root / "inputs/basis"
jk = "direct" if "direct" in mode else "df"
options = SimpleNamespace(out=local, orbital_basis=basis/"bse-6-31g_st_-v1.json.xz",
                          aux_basis=basis/"bse-def2-universal-jkfit-v1.json.xz", jk=jk, method="wb97x",
                          grid_level=level, nlc_grid_level=None, energy_only=False,
                          gqc_energy_tolerance=None, gqc_density_tolerance=None,
                          g4p_conv_tol=None, g4p_conv_tol_grad=None)
def atoms(sid):
    return [(symbol, [x/base.BOHR for x in xyz])
            for symbol, xyz in zip(symbols, data["geometries"][sid], strict=True)]

sync = cp.cuda.runtime.deviceSynchronize

if not mode.startswith(("g4p", "mixed")):
    import generativeqc
    from generativeqc import InitialGuessSpec, PrecisionCalculator
    from functools import partial
    if mode.endswith("-minao"):
        generativeqc.PrecisionCalculator = partial(PrecisionCalculator, initial_guess=InitialGuessSpec("minao"))
    try:
        run, settings = base.gqc_runner(options, symbols)
    except NotImplementedError as exc:
        if mode != "gqc-endpoint-minao" or "MINAO requires FP64" not in str(exc):
            raise
        with (local/"results.jsonl").open("x") as f:
            for row in frames:
                if "endpoint-profile" in row["labels"]:
                    f.write(json.dumps(dict(row, mode=mode, level=level, role="production",
                                           unsupported_type=type(exc).__name__, unsupported=str(exc)))+"\n")
        print(type(exc).__name__ + ": " + str(exc), flush=True)
        raise SystemExit(0)  # Explicit capability comparison, never a successful endpoint.
    finally:
        generativeqc.PrecisionCalculator = PrecisionCalculator
    original = PrecisionCalculator.singlepoint
    captured = None
    def observe(self, *args, **kwargs):
        global captured
        captured = original(self, *args, **kwargs)
        return captured
    PrecisionCalculator.singlepoint = observe

    def evaluate(sid, tracing, first):
        global captured
        timing = {}
        captured = None
        if tracing:
            os.environ["GENERATIVEQC_DF_TRACE"] = str(local / ("trace-" + sid.split(":")[2] + ".jsonl"))
            if "coarse" not in mode:
                os.environ["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(local / ("progress-" + sid.split(":")[2] + ".jsonl"))
                os.environ["GENERATIVEQC_DF_HOST_TRACE"] = str(local / ("host-" + sid.split(":")[2] + ".jsonl"))
        try:
            energy, forces, converged, describe, _ = run(atoms(sid), timing, first)
        finally:
            os.environ.pop("GENERATIVEQC_DF_TRACE", None)
            os.environ.pop("GENERATIVEQC_DF_PROGRESS_TRACE", None)
            os.environ.pop("GENERATIVEQC_DF_HOST_TRACE", None)
        ks = captured.ks_diagnostic
        diagnostic = base.plain(describe())
        if ks is not None:
            diagnostic["fock_builds"] = ks.fock_builds
        return dict(energy=energy, forces=forces, converged=converged, timing=timing,
                    gates=base.gates(atoms(sid), energy, forces, limits),
                    route=ks.range_exchange_route if ks is not None else None,
                    grid_points=ks.grid_points if ks is not None else None, **diagnostic)
else:
    import bse_inputs
    from gpu4pyscf.df import df, df_jk
    from gpu4pyscf.df.grad import rhf as df_grad
    from gpu4pyscf.grad import rks as rks_grad
    from gpu4pyscf.dft import numint, rks
    from pyscf import gto
    present = {base.Z[s] for s in symbols}
    orbital = bse_inputs.pyscf_basis(bse_inputs.read(options.orbital_basis), present)
    aux = bse_inputs.pyscf_basis(bse_inputs.read(options.aux_basis), present)

    def evaluate(sid, tracing, first):
        sync()
        start = perf_counter()
        mol = gto.M(atom=atoms(sid), unit="Bohr", basis=orbital, cart=False, verbose=0)
        mf = rks.RKS(mol, xc=base.G4P_XC["wb97x"])
        if jk == "df":
            mf = mf.density_fit(auxbasis=aux)
        mf.grids.level = level
        if mode.endswith("-huckel"):
            mf.init_guess = "huckel"
        fock_count = 0
        original_get_veff = mf.get_veff
        def counted_veff(*args, **kwargs):
            nonlocal fock_count
            fock_count += 1
            return original_get_veff(*args, **kwargs)
        mf.get_veff = counted_veff
        mixed = mode == "mixed"
        if mixed:
            direct = rks.RKS(mol, xc=base.G4P_XC["wb97x"])
            fitted = mf.get_jk
            def mixed_jk(mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None, lr_factor=None, sr_factor=None):
                if not omega:
                    return fitted(mol, dm, hermi, with_j, with_k, omega, lr_factor, sr_factor)
                assert not with_j and with_k and omega > 0 and lr_factor is None and sr_factor is None
                return None, direct.get_k(mol, dm, hermi, omega=omega, lr_factor=1.0, sr_factor=0.0)
            mf.get_jk = mixed_jk
        phases = {}
        cycles = []
        wrapped = []
        def record(key, elapsed):
            phases.setdefault(key, []).append(elapsed * 1000)

        def wrap(owner, name, label):
            orig = getattr(owner, name)
            own = name in vars(owner)
            def timed(*args, **kwargs):
                key = label(*args, **kwargs) if callable(label) else label
                if key is None:
                    return orig(*args, **kwargs)
                sync()
                tick = perf_counter()
                value = orig(*args, **kwargs)
                sync()
                record(key, perf_counter()-tick)
                return value
            setattr(owner, name, timed)
            wrapped.append((owner, name, own, orig))
        def restore():
            for owner, name, own, orig in reversed(wrapped):
                if own:
                    setattr(owner, name, orig)
                else:
                    delattr(owner, name)
            wrapped.clear()

        metric_kinds = []
        if tracing:
            jk_sig = inspect.signature(mf.get_jk)
            def jk_label(*args, **kwargs):
                bound = jk_sig.bind(*args, **kwargs)
                bound.apply_defaults()
                par = bound.arguments
                return "K_lr" if par["omega"] else ("J+K_full" if par["with_k"] and par["with_j"] else ("J" if par["with_j"] else "K_full"))
            wrap(mf,"get_jk",jk_label)
            if jk == "direct":
                wrap(mf,"get_j","J")
                wrap(mf,"get_k","K_full+K_lr")
            wrap(mf, "get_fock", "DIIS+Fock")
            wrap(mf, "eig", "diagonalization")
            wrap(mf.grids, "build", "grid_setup")
            wrap(mf._numint, "build", "ao_setup")
            if "coarse" not in mode:
                wrap(numint, "eval_ao", "xc_ao")
                wrap(numint, "eval_rho", "xc_density")
                wrap(numint, "_eval_rho2", "xc_density")
                wrap(mf._numint, "eval_xc_eff", "xc_libxc")
                wrap(numint, "_scale_ao", "xc_potential_scale")
                wrap(numint, "add_sparse", "xc_potential_scatter")
            wrap(mf, "get_init_guess", "guess")
            wrap(mf._numint, "nr_rks", "xc")
            wrap(df.DF, "build", lambda self, *a, **k: "setup_LR" if k.get("omega") else "setup_full")
            from functools import wraps
            metric_decompose = df._decompose_j2c
            metric_kinds = []
            @wraps(metric_decompose)
            def remember_solver(*args, **kwargs):
                arr, tag = metric_decompose(*args, **kwargs)
                metric_kinds.append({"omega":kwargs.get("omega", args[2] if len(args)>2 else None),"rank":arr.shape[1],"factorization":tag})
                return arr, tag
            df._decompose_j2c = remember_solver
            wrapped.append((df,"_decompose_j2c",True,metric_decompose))
            wrap(df,"_decompose_j2c","metric_setup")
            wrap(df.int3c2e_bdiv,"int2c2e","metric_integrals")
            wrap(df_jk, "contract", lambda expr, *a, **k: "J_contractions" if expr in ("np,Lp->nL", "nL,Lp->np") else None)
            def callback(state):
                nonlocal phases, boundary
                now = perf_counter()
                cycles.append({"cycle":state["cycle"]+1, "wall_ms":(now-boundary)*1000, "phases":phases})
                boundary = now
                phases = {}
            mf.callback = callback
        boundary = begin_scf = perf_counter()
        try:
            energy = float(mf.kernel())
            sync()
            scf_ms = (perf_counter()-begin_scf)*1000
            post = phases
            phases = {}
        finally:
            mf.callback = None
            restore()
        actual_fock_count = fock_count
        begin_force = perf_counter()
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        if mixed:
            fitted = grad.jk_energy_per_atom
            exact = direct.nuc_grad_method()
            def per_atom(dm, *, j_factor, k_factor, hermi, omega=None, **kwargs):
                if not omega:
                    return fitted(dm, j_factor=j_factor, k_factor=k_factor, hermi=hermi, **kwargs)
                assert j_factor == 0 and omega > 0
                return exact.jk_energy_per_atom(dm, j_factor=0, k_factor=k_factor, hermi=hermi, omega=omega, **kwargs)
            grad.jk_energy_per_atom = per_atom
        if tracing:
            wrap(grad,"jk_energy_per_atom",lambda *a, **k: "K_lr" if k.get("omega") else "J+K_full")
            wrap(rks_grad,"get_exc_full_response","xc")
            wrap(df_grad,"_gen_metric_solver","metric_solver")
        try:
            forces = (-cp.asnumpy(grad.kernel())).tolist()
            sync()
            force_ms = (perf_counter()-begin_force)*1000
        finally:
            restore()
        return dict(energy=energy, forces=forces, converged=bool(mf.converged),
                    fock_builds=actual_fock_count, additional_force_get_veff=fock_count-actual_fock_count,
                    grid_points=int(mf.grids.size), nao=mol.nao_nr(), small_rho_cutoff=float(mf.small_rho_cutoff), initial_guess=str(mf.init_guess),
                    energy_tolerance=float(mf.conv_tol), gradient_tolerance=mf.conv_tol_grad,
                    direct_scf=bool(mf.direct_scf), direct_scf_tol=float(mf.direct_scf_tol),
                    level_shift=mf.level_shift, metric_kinds=metric_kinds, metric_cutoff=float(df.LINEAR_DEP_THR),
                    timing={"seconds":perf_counter()-start}, iterations=int(mf.cycles),
                    scf_ms=scf_ms, force_ms=force_ms, cycle_profile=cycles, post_cycle=post,
                    force_profile=phases, gates=base.gates(atoms(sid),energy,forces,limits))

def included(row):
    labels = set(row["labels"])
    if mode == "scan":
        return True
    if mode in ("df", "df-latest", "direct", "direct-latest", "df-latest-legacy", "direct-latest-legacy"):
        return bool(labels & {"dev-exact", "build-control", "tune-exact", "tune-fitted"})
    if mode == "mixed":
        return bool(labels & {"oracle", "tune-exact"})
    if "rerun" in mode:
        return "build-control" in labels
    if "coarse" in mode or mode.endswith("-latest-endpoint"):
        return "endpoint-profile" in labels and "build-control" in labels and row["bin"] in (0,3,5)
    if "endpoint" in mode:
        return "endpoint-profile" in labels
    return bool(labels & {"dev-exact", "dev-matched", "tune-exact", "tune-fitted"})

selected = [row for row in frames if included(row)]
if not selected:
    raise SystemExit(0)
bad = False
with (local/"results.jsonl").open("x") as f:
    cases = [{"id":data["warmup"], "labels":["warmup"]}, *selected]
    for row in cases:
        sid = row["id"]
        first = "warmup" in row["labels"]
        record = dict(row, level=level, mode=mode, role="warmup" if first else "production")
        try:
            value = evaluate(sid, False, first)
            record.update(value)
            if not first and ("trace" in mode or mode.endswith("-endpoint")):
                if mode.startswith(("gqc", "direct")):
                    value = evaluate(sid, True, False)
                    record["traced"] = value
                else:
                    record["traced"] = evaluate(sid, True, False)
            if not value["converged"] or not value["gates"]["G2_finite"]:
                bad = True
        except Exception as exc:
            record.update(error_type=type(exc).__name__, error=str(exc))
            bad = True
        f.write(json.dumps(base.plain(record), allow_nan=False)+"\n")
        f.flush()
        print(mode, sid, record.get("route"), record.get("timing", {}), record.get("error",""), flush=True)
raise SystemExit(int(bad))
