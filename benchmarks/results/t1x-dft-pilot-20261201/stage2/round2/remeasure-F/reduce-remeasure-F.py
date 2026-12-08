"""Re-measurement on F: integrity checks, route counters and label comparison for one block and grid.

Subcommands (all read the extracted step directory written by run-remeasure-F.sh):
  check   STEP_DIR MANIFEST.json BLOCK GATES.json OUT.json
          The process ledger covers every stream and arm of the block, every arm and stream holds the
          manifest's counted IDs and warm-up, the recorded gates are the frozen gates, and every summary
          names the registered worker (and, for GenerativeQC, the gate library).
  routes  STEP_DIR LABEL OUT.json
          ADDENDUM7a section 3 counters from the worker's untraced fields (final-route-report.py), per
          GenerativeQC arm, without restricting the counter set, plus per arm the median SCF iterations
          (GenerativeQC `iterations`, GPU4PySCF `cycles`) and the occupied-XC provisional counts.
  labels  STEP_DIR LABELS.json OUT.json.xz
          The label comparison of the first measurement: published ORCA labels in CODATA 2014 units,
          QC-passed matched IDs, offsets removed per reaction, signed label minus computed for programs,
          first minus second for paired methods.
  combine MANIFEST.json MEASURE_DIR EXTENSION_DIR OUT_MANIFEST.json OUT_DIR
          The secondary 108-stream estimate: a manifest whose block `combined` is measure + extension, and
          a directory of links to both blocks' stream directories.
"""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[2]
sys.path.insert(0, str(PILOT / "stream"))
import stream_analyze  # noqa: E402

ARMS = ("gqc-df", "gpu4pyscf-df", "gqc-direct", "gpu4pyscf-direct")
WORKER_SHA = "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2"
BUILD = {
    "revision": "5f8269e5c630855e07bde02e06caedecb14d4ffb",
    "library_sha256": "61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4",
    "native_source_identity": "50b5e8a04e177b0d93a8f0acf7f40d027be0c41ccd84a6689d6b410a7d9607c9",
    "worker_sha256": WORKER_SHA,
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=1, allow_nan=False)
        stream.write("\n")


def check(step_dir, manifest_path, block, gates_path, out):
    step_dir = Path(step_dir)
    manifest, gates = read(manifest_path), read(gates_path)
    rows = manifest["blocks"][block]
    wanted = {row["stream"]: [s["id"] for s in row["samples"]] for row in rows}
    warmups = {row["stream"]: row["warmup"]["id"] for row in rows}
    runs = read(step_dir / "runs.json")
    recorded = [(row["stream"], row["arm"].replace(":", "-")) for row in runs]
    problems = []
    if sorted(recorded) != sorted((s, a) for s in wanted for a in ARMS):
        problems.append("process ledger does not cover exactly every stream and arm once")
    nonzero = [{"stream": r["stream"], "arm": r["arm"], "returncode": r["returncode"]} for r in runs if r["returncode"]]
    arms = stream_analyze.load(step_dir)
    if set(arms) != set(ARMS):
        problems.append(f"arms {sorted(arms)}")
    for arm, streams in arms.items():
        if set(streams) != set(wanted):
            problems.append(f"{arm}: missing or extra streams")
        for stream, item in streams.items():
            summary = item["summary"]
            if [r["id"] for r in item["production"]] != wanted.get(stream):
                problems.append(f"{arm} {stream}: counted records differ from the manifest")
            if summary["gates"] != gates:
                problems.append(f"{arm} {stream}: recorded gates differ from the frozen gates")
            if summary.get("script_sha256") != WORKER_SHA:
                problems.append(f"{arm} {stream}: worker differs")
            if summary["engine"] == "gqc" and summary.get("library_sha256") != BUILD["library_sha256"]:
                problems.append(f"{arm} {stream}: library differs")
            if (summary.get("warmup") or {}).get("id") != warmups[stream]:
                problems.append(f"{arm} {stream}: warm-up differs from the manifest")
    write(out, {"block": block, "streams": len(wanted), "processes": len(runs),
                "nonzero_returncodes": nonzero, "problems": problems, "pass": not problems})
    return 0 if not problems else 1


def routes(step_dir, label, out):
    step_dir = Path(step_dir)
    spec = spec_from_file_location("final_routes", PILOT / "stage2/round2/notebook-prep/final-route-report.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    medians, provisional = {}, {}
    for directory in sorted(p for p in step_dir.iterdir() if p.is_dir() and "--" in p.name):
        summary = read(directory / "summary.json")
        arm = summary["engine"] + "-" + summary["jk"]
        records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
        key = "iterations" if summary["engine"] == "gqc" else "cycles"
        medians.setdefault(arm, []).extend(r[key] for r in records if r["role"] == "production" and r.get(key) is not None)
        if summary["engine"] == "gqc":
            rows.extend(module.read_worker_run(directory, BUILD, label))
    for row in rows:
        if row["role"] == "production" and row["observed"]:
            value = row["execution"]["occupied_xc_provisional"]
            item = provisional.setdefault(row["arm"], {"configurations_with_provisional_builds": 0, "provisional_builds": 0})
            item["configurations_with_provisional_builds"] += int(value > 0)
            item["provisional_builds"] += value
    write(out, {"label": label, "build": BUILD, "routes": module.summarize(rows),
                "median_scf_iterations": {a: {"median": statistics.median(v), "n": len(v), "field": "iterations" if a.startswith("gqc") else "cycles"}
                                          for a, v in sorted(medians.items())},
                "occupied_xc_provisional": provisional})
    return 0


def _passed(arms, arm):
    return {r["id"]: (stream, r) for stream, item in arms[arm].items() for r in item["production"] if r["passed"]}


def _stats(pairs, energy, force):
    """pairs: {id: stream}; energy/force: per-ID signed differences (Eh, Eh/Bohr array)."""
    by_stream = {}
    for sid, stream in pairs.items():
        by_stream.setdefault(stream, []).append(sid)
    offsets = {stream: float(np.mean([energy[i] for i in ids])) for stream, ids in by_stream.items()}
    centered = np.array([energy[i] - offsets[pairs[i]] for i in pairs])
    forces = np.concatenate([np.ravel(force[i]) for i in pairs]) if pairs else np.array([])
    return {"offset_per_stream": offsets, "offset_range": [min(offsets.values()), max(offsets.values())],
            "energy_offset_removed": {"rms": float(np.sqrt(np.mean(centered**2))), "max": float(np.abs(centered).max())},
            "force_component": {"rms": float(np.sqrt(np.mean(forces**2))), "max": float(np.abs(forces).max())},
            "n": len(pairs)}


def labels(step_dir, labels_path, out):
    arms = stream_analyze.load(Path(step_dir))
    published = read(labels_path)
    hartree, bohr = stream_analyze.LABEL_HARTREE, stream_analyze.LABEL_BOHR
    result = {"cohort": f"{Path(step_dir).name}-production", "programs": {}, "between_programs": {}, "direct_minus_df": {},
              "units": {"energy": "Eh", "force": "Eh/Bohr"},
              "label_units": {"hartree_ev": hartree, "bohr_angstrom": bohr}}
    passed = {arm: _passed(arms, arm) for arm in ARMS}
    # Distinct production configurations of the block, as in the first measurement's file.
    result["n"] = len({r["id"] for arm in ARMS for item in arms[arm].values() for r in item["production"]})
    for arm in ARMS:
        pairs = {sid: stream for sid, (stream, _) in passed[arm].items()}
        energy, force = {}, {}
        for sid, (stream, row) in passed[arm].items():
            label = published[stream]["samples"][sid]
            energy[sid] = label["energy_ev"] / hartree - row["energy"]
            force[sid] = np.asarray(label["forces_ev_per_angstrom"]) * bohr / hartree - np.asarray(row["forces_eh_per_bohr"])
        result["programs"][arm] = _stats(pairs, energy, force)

    def paired(first, second):
        common = sorted(set(passed[first]) & set(passed[second]))
        pairs = {sid: passed[first][sid][0] for sid in common}
        energy = {sid: passed[first][sid][1]["energy"] - passed[second][sid][1]["energy"] for sid in common}
        force = {sid: np.asarray(passed[first][sid][1]["forces_eh_per_bohr"]) - np.asarray(passed[second][sid][1]["forces_eh_per_bohr"])
                 for sid in common}
        return _stats(pairs, energy, force)

    for jk in ("df", "direct"):
        result["between_programs"][f"gqc-{jk}_minus_gpu4pyscf-{jk}"] = paired(f"gqc-{jk}", f"gpu4pyscf-{jk}")
    for engine in ("gqc", "gpu4pyscf"):
        result["direct_minus_df"][engine] = paired(f"{engine}-direct", f"{engine}-df")
    with lzma.open(out, "xt") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
        stream.write("\n")
    return 0


def combine(manifest_path, measure_dir, extension_dir, out_manifest, out_dir):
    manifest = read(manifest_path)
    combined = dict(manifest)
    combined["blocks"] = {**manifest["blocks"], "combined": manifest["blocks"]["measure"] + manifest["blocks"]["extension"]}
    write(out_manifest, combined)
    out_dir = Path(out_dir)
    out_dir.mkdir()
    for source in (Path(measure_dir), Path(extension_dir)):
        for directory in sorted(p for p in source.iterdir() if p.is_dir() and "--" in p.name):
            (out_dir / directory.name).symlink_to(directory.resolve())
    return 0


def main():
    action, *args = sys.argv[1:]
    actions = {"check": check, "routes": routes, "labels": labels, "combine": combine}
    raise SystemExit(actions[action](*args))


if __name__ == "__main__":
    main()
