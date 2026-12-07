"""Claude diagnostic (after Codex quota ran out): rerun the two development cases with one
environment switch changed, mirroring campaign.py's GQC arm setup. Development configurations only."""
import json, os, subprocess, sys
from pathlib import Path
P = Path("/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201")
SH = P / "stage2/round2/add19-scf-bisection-20261207T151243Z"
W = Path("/tmp/gqc-add18-source-matched-m2-20261207T123620Z")
local = W / "add19"
registered = P / "stage2/round2/rehearsal-on-pre-merge-tree-R-non-deciding/gate-bundle-rehearsal-on-pre-merge-tree-R-non-deciding"
CASES = {"56": "C6H8O/rxn6795", "663": "C7H12/rxn9584"}
SNAPS = {"M": "M", "M2": "M2-prime", "C2": "C2-prime"}
CONTROL_ENV = {"CACHE_ROOT", "GQC_CONV", "NLC_GRID", "RESIDUALS", "STEP_SAMPLER", "THREADS", "WARMUP"}
variant_name, arms, levels = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
overrides = dict(kv.split("=", 1) for kv in sys.argv[4:])
out_root = SH / "claude-override" / variant_name
out_root.mkdir(parents=True, exist_ok=False)
(out_root / "overrides.json").write_text(json.dumps(overrides) + "\n")
basis = P / "inputs/basis"
for level in levels:
    gates = registered / f"stream/gates-measure-wb97x-l{level}-589b5c1.json"
    for case, stream in CASES.items():
        for arm in arms:
            cfg = json.loads((W / "snapshots" / SNAPS[arm] / "campaign-config-g4p-latest.json").read_text())
            key = f"l{level}-{case}-{arm}"
            out = out_root / key; out.mkdir(); data = out / "record"
            env = {**{k: v for k, v in os.environ.items() if k not in CONTROL_ENV},
                   **cfg["environment"], **cfg["arm_environment"]["gqc"], "THREADS": "1"}
            for t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[t] = "1"
            env["CUPY_CACHE_DIR"] = str(out / "cupy-cache")
            env["GENERATIVEQC_STATIONARY_CACHE"] = str(out / "runtime-cache")
            env["GENERATIVEQC_JIT_SCCACHE_ROOT"] = str(out / "jit-owners")
            env.update(overrides)
            av = [cfg["interpreters"]["gqc"], "-B", "-u", str(local / "observe.py"), str(local / "dft_stream.py"),
                  str(out / "observation.json"), "--engine", "gqc", "--method", "wb97x", "--jk", "df",
                  "--geometries", str(local / "cases/geometries.json"), "--stream", stream,
                  "--ids", str(local / "cases" / (stream.replace("/", "__") + ".txt")),
                  "--orbital-basis", str(basis / "bse-6-31g_st_-v1.json.xz"),
                  "--aux-basis", str(basis / "bse-def2-universal-jkfit-v1.json.xz"), "--grid-level", level,
                  "--gates", str(gates), "--out", str(data)]
            with (out / "worker.log").open("x") as log:
                code = subprocess.call(av, env=env, cwd=cfg["source"], stdout=log, stderr=subprocess.STDOUT)
            recs = data / "records.jsonl"
            rec = json.loads(recs.read_text().splitlines()[0]) if recs.exists() else {}
            print(json.dumps({"variant": variant_name, "key": key, "exit": code, "energy": rec.get("energy"),
                              "iterations": rec.get("iterations"), "status": rec.get("status"),
                              "occupied_xc_provisional": (rec.get("native_ks_execution") or {}).get(
                                  "occupied_xc_provisional_builds")}), flush=True)
