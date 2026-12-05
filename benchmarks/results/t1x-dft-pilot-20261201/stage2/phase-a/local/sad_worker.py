"""Diagnose a verified MINAO-derived trial density through the existing KS seed ABI."""
import ctypes as ct
from gzip import open as gzopen
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from generativeqc import GridSpec, KsOptions, PrecisionCalculator, _native
from generativeqc.checkpoint import _restore_states
from generativeqc_compiler.dft import NativeAO

root, work, local, stream, lev = sys.argv[1:]
root, work, local = map(Path,(root,work,local))
level = int(lev)
sys.path.insert(0,str(work/"stream"))
import bse_inputs
import dft_stream as base

with gzopen(root/"stage2/phase-a/cases.json.gz","rt") as f:
    case = json.load(f)[stream]
rows = [r for r in case["frames"] if "endpoint-profile" in r["labels"]]
assert rows
local.mkdir()
basis = root/"inputs/basis"
symbols = case["symbols"]
present = {base.Z[s] for s in symbols}
orb = bse_inputs.read(basis/"bse-6-31g_st_-v1.json.xz")
aux = bse_inputs.read(basis/"bse-def2-universal-jkfit-v1.json.xz")
native_orb = bse_inputs.gqc_basis(orb,present,local,"orbital")
native_aux = bse_inputs.gqc_basis(aux,present,local,"auxiliary")
pyscf_orb = bse_inputs.pyscf_basis(orb,present)
calc = PrecisionCalculator(method=base.GQC_METHOD["wb97x"],device="cuda",
                           basis=native_orb, basis_representation="spherical", density_fitting="cuda",
                           auxiliary_basis=native_aux, ks_options=KsOptions(grid=GridSpec.treutler(level)))
limits = json.loads((work/f"stream/gates-measure-wb97x-l{level}-589b5c1.json").read_text())

def seed(atoms):
    mol = gto.M(atom=atoms, unit="Bohr", basis=pyscf_orb, cart=False, verbose=0)
    s = mol.intor_symmetric("int1e_ovlp")
    raw = scf.hf.init_guess_by_minao(mol)
    lam, u = np.linalg.eigh(s)
    assert lam.min()>0
    sq = (u*np.sqrt(lam))@u.T
    isq = (u/np.sqrt(lam))@u.T
    v,z = np.linalg.eigh(sq @ raw @ sq)
    lo,hi = -max(v)-2, 2-min(v)+2
    for _ in range(80):
        mid = (lo+hi)/2
        if np.clip(v+mid,0.,2.).sum()<mol.nelectron:
            lo=mid
        else:
            hi=mid
    occ = np.clip(v+(lo+hi)/2,0.,2.)
    closed = (z*occ)@z.T
    d = isq @ closed @ isq
    rng = np.random.default_rng(20261205)
    with NativeAO(atoms,basis=native_orb,representation="spherical") as native:
        coords = np.vstack([np.asarray(a.position)+scale*rng.normal(size=(native.nao+12,3))
                            for a in native.atoms for scale in (0.06,0.3,1.0)])
        native_values = native.evaluate(coords,order=0)[0]
        g4p_values = mol.eval_gto("GTOval_sph",coords)
        nscale=np.linalg.norm(native_values,axis=0)
        pscale=np.linalg.norm(g4p_values,axis=0)
        transform, _, rank, _ = np.linalg.lstsq(native_values/nscale,g4p_values/pscale,rcond=1e-13)
        transform *= pscale[None,:]/nscale[:,None]
        assert rank==native.nao==mol.nao_nr()
        m = float(np.max(np.abs(native_values@transform-g4p_values)))
        np.testing.assert_allclose(native_values@transform,g4p_values,atol=2e-11,rtol=2e-11)
    native_seed = transform @ d @ transform.T
    return np.ascontiguousarray((native_seed+native_seed.T)/2), {"ao_map_max_error":m,
                "raw_trace_DS":float(np.sum(s*raw)), "seed_electrons":float(occ.sum()), "nao":len(s)}

def frame(sid, seeded):
    atoms=[(symbol,[x/base.BOHR for x in xyz])
           for symbol,xyz in zip(symbols,case["geometries"][sid],strict=True)]
    diagnostic = {}
    if seeded:
        tick=perf_counter()
        density, diagnostic = seed(atoms)
        diagnostic["external_seed_ms"]=(perf_counter()-tick)*1000
    timing={}
    with base.engine_interval(timing):
        with calc._candidate.prepare_batch([atoms],charges=[0],multiplicities=[1],warm_start=True) as batch:
            batch.set_warm_start_updates(False)
            if seeded:
                coords=np.ascontiguousarray([row for _,row in atoms])
                descriptor = _native.HfWarmState(ct.sizeof(_native.HfWarmState),_native.ABI_VERSION)
                descriptor.present=1
                descriptor.coordinates=coords.ctypes.data_as(ct.POINTER(ct.c_double))
                descriptor.coordinate_count=coords.size
                descriptor.density=density.ctypes.data_as(ct.POINTER(ct.c_double))
                descriptor.density_count=density.size
                tick=perf_counter()
                _native.check(batch._library,_restore_states(batch,ct.pointer(descriptor)),context=batch._context)
                diagnostic["seed_restore_ms"]=(perf_counter()-tick)*1000
            item=batch.execute(strict=True,properties=("energy","forces")).items[0]
    forces = [list(map(float,f)) for f in item.forces]
    ks=item.ks_diagnostic
    return dict(id=sid,seeded=seeded,diagnostic=diagnostic,level=level,energy=float(item.energy),
                forces=forces,converged=bool(item.converged),timing=timing,iterations=item.iterations,
                fock_builds=ks.fock_builds,route=ks.range_exchange_route,
                initial_guess=item.initial_guess,abs_last_dE=item.energy_change,density_rms=item.density_rms,
                physical_residual_rms=item.physical_residual_rms, gates=base.gates(atoms,item.energy,forces,limits))

bad=False
with (local/"sad-results.jsonl").open("x") as f:
    for row in [{"id":case["warmup"],"labels":["warmup"]},*rows]:
        for seeded in (False,True):
            try:
                value=frame(row["id"],seeded)
            except Exception as exc:
                value=dict(id=row["id"],level=level,seeded=seeded,error_type=type(exc).__name__,error=str(exc))
                bad=True
            f.write(json.dumps(base.plain(dict(value,labels=row["labels"])),allow_nan=False)+"\n")
            f.flush()
            print(row["id"],level,seeded,value.get("iterations"),value.get("error",""),flush=True)
raise SystemExit(int(bad))
