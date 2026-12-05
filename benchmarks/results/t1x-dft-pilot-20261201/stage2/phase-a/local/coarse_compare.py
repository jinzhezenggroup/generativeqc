"""Compare per-iteration XC with and without the fine-grained profiling wrappers."""
from gzip import open as gzopen
import json
from pathlib import Path
from statistics import mean, median
import sys

q=Path(sys.argv[1])
series=json.load(gzopen(q/"profiles-summary.json.gz","rt"))["profiles"]
raw={(r["level"],r["mode"],r["id"]):r for r in series}
def xc(r):
    if "native" in r:
        return mean(x["xc_device_ms"] for x in r["native"]["native_fock_frames"][1:])
    return mean(x["xc_wall_ms"] for x in r["g4p"]["fock_frames"][1:])
def rows(level, mode, tuned_mode):
    return [(row,raw[(l,tuned_mode,sid)]) for (l,m,sid),row in raw.items()
            if l==level and m==mode and (l,tuned_mode,sid) in raw]
out=[]
for l in (3,5):
    for shape in ("df","direct"):
        gqc="gqc-"+("direct-" if shape=="direct" else "")
        g4p="g4p-"+("direct-" if shape=="direct" else "")
        frame_names={row["id"] for row,_ in rows(l,gqc+"coarse-endpoint",gqc+"endpoint")}&{
            row["id"] for row,_ in rows(l,g4p+"coarse-endpoint",g4p+"endpoint")}
        if not frame_names: continue
        out.append(dict(level=l,jk=shape,n=len(frame_names), arms={}))
        for a in (gqc,g4p):
            pp=[(small,big) for small,big in rows(l,a+"coarse-endpoint",a+"endpoint") if small["id"] in frame_names]
            obs=out[-1]["arms"][a.strip("-")]={"coarse_xc_ms":mean(xc(s) for s,b in pp),
                "detailed_xc_ms":mean(xc(b) for s,b in pp),
                "coarse_over_plain_median":median(s["traced"]["timing"]["seconds"]/s["timing"]["seconds"] for s,b in pp),
                "detailed_over_plain_median":median(b["traced"]["timing"]["seconds"]/b["timing"]["seconds"] for s,b in pp)}
(q/"coarse-comparison.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
