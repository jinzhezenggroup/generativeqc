"""Reproduce the native metric-response predicate without SCF or CUDA."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
inputs=Path(sys.argv[2])
out=Path(sys.argv[3])
sys.path[:0]=[str(root/"work-wb97x-589b5c1/stream"), str(root/"pytools"),
             str(root.parent/"h100-portability/20261027-fd06/env/lib/python3.11/site-packages")]
import numpy as np
from scipy.linalg import eigvalsh
from pyscf import gto
from bse_inputs import read, pyscf_basis
from dft_stream import BOHR,Z

auxiliary=read(root/"inputs/basis/bse-def2-universal-jkfit-v1.json.xz")
geometries=json.loads((inputs/"geometries.json").read_text())
manifest=json.loads((out/"devset-v1.json").read_text())
assert set(geometries)=={x["stream"] for x in manifest["blocks"]["dev"]}
relative=1e-10
radius=128*np.finfo(np.float64).eps

def metric(mol,omega):
    with mol.with_range_coulomb(omega):
        metric=mol.intor("int2c2e",hermi=1)
    spectrum=eigvalsh(metric)
    assert np.all(np.isfinite(spectrum)) and spectrum[-1]>0
    distances=spectrum/spectrum[-1]-relative
    closest=distances[np.argmin(abs(distances))]
    return {"closest_relative":float(closest),"relative_guard_radius":float(radius),
            "lambda_max":float(spectrum[-1]),"retained_rank":int((distances>0).sum()),
            "response_refused":bool(abs(closest)<=radius)}

def one_stream(entry):
    stream=entry["stream"]
    info=geometries[stream]
    result=[]
    symbols=info["symbols"]
    basis=pyscf_basis(auxiliary,{Z[x] for x in symbols})
    for picked in entry["samples"]:
        sid=picked["id"]
        atom=[(x, [a/BOHR for a in y]) for x,y in zip(symbols,info["samples"][sid],strict=True)]
        mol=gto.M(atom=atom,unit="Bohr",basis=basis,cart=False,verbose=0)
        spectrum=metric(mol,0.3)
        record={"id":sid,"stream":stream,"bin":entry["bin"],"natoms":entry["natoms"],"aux_aos":mol.nao,
                "erf":spectrum,"predicted_exact":spectrum["response_refused"]}
        if spectrum["response_refused"]:
            record["full"]=metric(mol,0.0)
            record["predicted_exact"]=not record["full"]["response_refused"]
        result.append(record)
    return result

def counts(rows):
    return [len(rows),sum(x["predicted_exact"] for x in rows)]

def main():
    result=[]
    with ProcessPoolExecutor(max_workers=8) as workers:
        for i, rows in enumerate(workers.map(one_stream,manifest["blocks"]["dev"]),1):
            result.append(rows)
            if i%15==0:
                print("complete streams",i,flush=True)
    flat=[x for stream in result for x in stream]
    with (out/"predictor.jsonl").open("x") as stream:
        for x in flat:
            stream.write(json.dumps(x,allow_nan=False)+"\n")
    n,k=counts(flat)
    rng=np.random.Generator(np.random.PCG64(2026120502))
    boot=[]
    per_bin=[]
    weights=np.asarray(manifest["eligible_configurations_per_bin"],dtype=float)
    weights/=weights.sum()
    for b,definition in enumerate(manifest["bins"]):
        samples=[rows for rows in result if rows[0]["bin"]==b]
        total, positives=counts([x for rows in samples for x in rows])
        per_stream=np.asarray([counts(rows)[1] for rows in samples],dtype=float)/20
        draws=per_stream[rng.integers(0,len(samples),size=(10000,len(samples)))].mean(axis=1)
        boot.append(draws)
        per_bin.append({"bin":definition,"streams":len(samples),"n":total,"k":positives,"rate":positives/total,
                        "cluster_ci95":np.quantile(draws,[.025,.975]).tolist()})
    measured_weights=np.asarray([r["n"]/n for r in per_bin])
    result={"n":n,"k":k,"raw_rate":k/n,"cluster_ci95":np.quantile(measured_weights@np.array(boot),[.025,.975]).tolist(),
            "eligible_configuration_weighted_rate":float(weights@np.asarray([b["rate"] for b in per_bin])),
            "weighted_cluster_ci95":np.quantile(weights@np.array(boot),[.025,.975]).tolist(),
            "bootstrap":{"draws":10000,"seed":2026120502,"unit":"stream, stratified by registered bin"},
            "per_bin":per_bin}
    (out/"predictor-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()
