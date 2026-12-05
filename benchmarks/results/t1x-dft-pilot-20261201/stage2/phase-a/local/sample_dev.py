"""Draw the preregistered off-block development pool on the CPU notebook."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
h5 = Path(sys.argv[2])
out = Path(sys.argv[3])
sys.path[:0] = [str(root / "pytools"),str(Path(__file__).parent)]
import numpy as np
import h5py
from sample import BINS, ELEMENT, allocate, systematic_indices, systematic_pps

seed = 2026120501
streams = 180
k = 20
manifest_file = root / "prep-out/manifest-v3.json"
manifest = json.loads(manifest_file.read_text())
inventory = json.loads((root / "prep-out/inventory.json").read_text())
source = manifest["source_file"]
assert h5.name == source["file"] and h5.stat().st_size == source["bytes"]
assert inventory["sha256"] == source["sha256"]
assert list(map(list,BINS)) == manifest["bins"]
excluded = {entry["stream"] for block in ("measure","tune","extension") for entry in manifest["blocks"][block]}
def name(row):
    return f"{row['formula']}/{row['rxn']}"
pools = [[row for row in inventory["reactions"] if lo <= row["natoms"] <= hi and name(row) not in excluded]
         for lo,hi in BINS]
for pool in pools:
    pool.sort(key=name)
    assert all(row["finite"] and row["shape_ok"] and row["electrons"] % 2 == 0 and row["configurations"] >= k
               for row in pool)
weights = [sum(row["configurations"] for row in pool) for pool in pools]
counts = allocate(weights,streams,4)
entries = []
with h5py.File(h5,"r") as dataset:
    for b,(pool,m) in enumerate(zip(pools,counts,strict=True)):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed,spawn_key=(b,0))))
        for row in systematic_pps(pool,m,rng):
            stream = name(row)
            assert stream not in excluded
            g = dataset["data"][stream]
            x = g["positions"]
            indices = systematic_indices(len(x),k,rng)
            assert len(set(indices)) == k and len(x) == row["configurations"]
            def geometry(i, warmup=False):
                return {"id": f"t1x:{stream}:{i}" + (":warmup" if warmup else ""), "index":i,
                        "role":"reactant" if i==0 else "product" if i==9 else
                               "transition_state" if i in (row.get("transition_state_index") or []) else "path",
                        "iteration":0 if i<10 else 1+(i-10)//8,"systematic":not warmup,"forced":False,
                        "coord_sha256":hashlib.sha256(np.ascontiguousarray(x[i],dtype=np.float64).tobytes()).hexdigest()}
            entries.append({"stream":stream,"bin":b,"natoms":row["natoms"],"split":row["split"],
                "configurations_published":len(x),"symbols":[ELEMENT[int(z)] for z in g["atomic_numbers"][()]],
                "warmup":geometry(0,True),"samples":[geometry(i) for i in indices]})
assert len({x["stream"] for x in entries}) == streams
payload = {
    "schema":"t1x-wb97x-stage2-devset/1","seed":seed,"numpy":np.__version__,
    "rule":"Exclude all reactions in the measure, tune and extension blocks. Allocate 180 streams across the six registered atom-count bins by largest remainder proportional to the off-block published configuration counts, with a minimum of four streams per bin. Within each bin sample sorted reactions with a random permutation and systematic PPS by configuration count, then draw 20 indices with one random start and fixed spacing in the published order. An uncounted reactant warm-up is separate. PCG64 SeedSequence(seed, spawn_key=(bin, 0)).",
    "source_file":source,"original_manifest_sha256":hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
    "bins":manifest["bins"],"eligible_reactions_per_bin":[len(pool) for pool in pools],
    "eligible_configurations_per_bin":weights,"streams_per_bin":counts,"configurations_per_stream":k,
    "planning_expected_exact":streams*k*16/1200,
    "blocks":{"dev":entries}
}
out.write_text(json.dumps(payload,indent=1,allow_nan=False)+"\n")
print("sampled",streams,k*streams,counts)
