"""Re-measurement on F: integrity checks, route counters and label comparison for one block and grid.

Subcommands (STEP_DIR is an extracted block step written by run-remeasure-G.sh):
  check   STEP_DIR MANIFEST.json BLOCK LEVEL GATES.json INPUTS.sha256 LOCAL_PREFIX OUT.json
          Fails on anything that makes the timed step unusable: a stream directory inventory or process
          ledger that is not exactly every stream and arm once; a nonzero process return code; a ledger
          cache mode other than empty; a summary whose stream, engine or J/K treatment differs from its
          directory; a different worker, GenerativeQC library, functional, grid level, GPU4PySCF release,
          math-thread count or per-process cache directory; recorded gates other than the frozen gates;
          an ID list or geometry file whose hash differs from INPUTS.sha256 (sha256sum format, paths
          ./geometries.json and ./ids/<stream>.txt); a warm-up that is not exactly one returned record
          with the manifest's warm-up ID ahead of production; counted IDs that differ from the manifest.
  routes  STEP_DIR LABEL OUT.json
          ADDENDUM7a section 3 counters from the worker's untraced fields (final-route-report.py), per
          GenerativeQC arm, with the median SCF iterations per arm (returned steady attempts, as in
          stream_analyze; negative "unavailable" sentinels excluded and counted) and the occupied-XC
          provisional counts. Exits 1 after writing when native route coverage is incomplete.
  labels  STEP_DIR LABELS.json OUT.json.xz
          The label comparison in the first measurement's layout: published ORCA labels in CODATA 2014
          units, QC-passed matched IDs (passed by both arms for paired comparisons), offsets removed per
          reaction, signed label minus computed for programs, first minus second for paired methods.
  memory  STEP_DIR OUT.json
          Per arm the maxima of `device_memory_mib_after` (this process, nvidia-smi compute apps) and
          `gpu_memory_used_mib_after` (device-wide), over all recorded structures, and the larger of the two.
  combine MANIFEST.json MEASURE_DIR EXTENSION_DIR LEVEL OUT_MANIFEST.json OUT_DIR
          The secondary 108-stream estimate: after checking both blocks' directory inventories and that
          every summary was recorded at LEVEL, a manifest whose block `combined` is measure + extension,
          and a directory of links to both blocks' stream directories.
"""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[2]
sys.path.insert(0, str(PILOT / "stream"))
import stream_analyze  # noqa: E402

ARMS = ("gqc-df", "gpu4pyscf-df", "gqc-direct", "gpu4pyscf-direct")
WORKER_SHA = "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2"
BUILD = {
    "revision": "0f79e8c2f80a186ba1d2b0f636bfad522f964796",
    "library_sha256": "129a8425b0e60a2470e7c9ae3af9dafdd29a90f327d0588af1b152f9ea81c6f6",
    "native_source_identity": "e802b23aa6fd89850887f16cc6a6d15eba1621eaf8aa94f55bf95364b9e56a25",
    "worker_sha256": WORKER_SHA,
}
GPU4PYSCF = "1.9.3"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=1, allow_nan=False)
        stream.write("\n")


def stream_file(stream):
    return stream.replace("/", "__")


def expected_directories(manifest, block):
    return {f"{stream_file(row['stream'])}--{arm}": (row["stream"], arm)
            for row in manifest["blocks"][block] for arm in ARMS}


def recorded_level(summary):
    settings = summary["settings"]
    if summary["engine"] == "gqc":
        grid = settings.get("grid")
        return int(grid[len("treutler("):-1]) if isinstance(grid, str) and grid.startswith("treutler(") else None
    return settings.get("grids.level")


def inventory_problems(step_dir, manifest, block, level):
    """Exact directory inventory, and each summary bound to its directory's stream, engine, J/K and level."""
    wanted = expected_directories(manifest, block)
    present = {p.name for p in Path(step_dir).iterdir() if p.is_dir()}
    problems = []
    if present != set(wanted):
        problems.append(f"{block}: stream directories missing {sorted(set(wanted) - present)[:5]} "
                        f"extra {sorted(present - set(wanted))[:5]}")
    for name in sorted(present & set(wanted)):
        stream, arm = wanted[name]
        summary = read(Path(step_dir) / name / "summary.json")
        if (summary.get("stream"), f"{summary.get('engine')}-{summary.get('jk')}") != (stream, arm):
            problems.append(f"{name}: summary names {summary.get('stream')} {summary.get('engine')}-{summary.get('jk')}")
        if recorded_level(summary) != int(level):
            problems.append(f"{name}: recorded grid level {recorded_level(summary)}, expected {level}")
    return problems


def read_inputs_sha(path):
    table = {}
    for line in Path(path).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        table[name.lstrip("*").removeprefix("./")] = digest
    return table


def check(step_dir, manifest_path, block, level, gates_path, inputs_sha_path, local_prefix, out):
    step_dir = Path(step_dir)
    manifest, gates, inputs = read(manifest_path), read(gates_path), read_inputs_sha(inputs_sha_path)
    rows = {row["stream"]: row for row in manifest["blocks"][block]}
    problems = inventory_problems(step_dir, manifest, block, level)

    runs = read(step_dir / "runs.json")
    recorded = sorted((row["stream"], row["arm"].replace(":", "-")) for row in runs)
    if recorded != sorted((s, a) for s in rows for a in ARMS):
        problems.append("process ledger does not cover exactly every stream and arm once")
    nonzero = [{"stream": r["stream"], "arm": r["arm"], "returncode": r["returncode"]} for r in runs if r["returncode"]]
    if nonzero:
        problems.append(f"{len(nonzero)} nonzero process return codes")
    caches = sorted({row.get("cache") for row in runs}, key=str)
    if caches != ["empty"]:
        problems.append(f"ledger cache modes {caches}")

    identities = {"orbital_basis_sha256": set(), "aux_basis_sha256": set(), "geometries_sha256": set()}
    for name, (stream, arm) in sorted(expected_directories(manifest, block).items()):
        directory = step_dir / name
        if not (directory / "summary.json").is_file():
            continue
        summary = read(directory / "summary.json")
        settings = summary["settings"]
        records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
        label = f"{arm} {stream}"
        if summary.get("script_sha256") != WORKER_SHA:
            problems.append(f"{label}: worker differs")
        if summary.get("method") != "wb97x":
            problems.append(f"{label}: method {summary.get('method')}")
        if summary["engine"] == "gqc":
            if summary.get("library_sha256") != BUILD["library_sha256"]:
                problems.append(f"{label}: library differs")
            if settings.get("method") != "wb97x-rks":
                problems.append(f"{label}: GenerativeQC method {settings.get('method')}")
        else:
            if (settings.get("versions") or {}).get("gpu4pyscf") != GPU4PYSCF:
                problems.append(f"{label}: GPU4PySCF {(settings.get('versions') or {}).get('gpu4pyscf')}")
            if settings.get("xc") != "HYB_GGA_XC_WB97X":
                problems.append(f"{label}: GPU4PySCF xc {settings.get('xc')}")
        if summary.get("threads") != {key: "1" for key in THREAD_VARIABLES}:
            problems.append(f"{label}: math threads {summary.get('threads')}")
        if summary.get("cupy_cache_dir") != f"{local_prefix}/{block}/{name}-cupy-cache":
            problems.append(f"{label}: cache directory {summary.get('cupy_cache_dir')}")
        if summary["gates"] != gates:
            problems.append(f"{label}: recorded gates differ from the frozen gates")
        if summary.get("ids_file_sha256") != inputs.get(f"ids/{stream_file(stream)}.txt"):
            problems.append(f"{label}: ID list hash differs from the registered inputs")
        if summary.get("geometries_sha256") != inputs.get("geometries.json"):
            problems.append(f"{label}: geometry file hash differs from the registered inputs")
        for key in identities:
            identities[key].add(summary.get(key))
        warm = [r for r in records if r["role"] == "warmup"]
        expected_warm = rows[stream]["warmup"]["id"]
        if (len(warm) != 1 or not records or records[0] is not warm[0] or warm[0]["id"] != expected_warm
                or warm[0]["status"] != "returned" or (summary.get("warmup") or {}).get("id") != expected_warm
                or (summary.get("warmup") or {}).get("status") != "returned"):
            problems.append(f"{label}: warm-up is not one returned {expected_warm} ahead of production")
        if [r["id"] for r in records if r["role"] == "production"] != [s["id"] for s in rows[stream]["samples"]]:
            problems.append(f"{label}: counted records differ from the manifest")
    if len(identities["orbital_basis_sha256"]) != 1 or len(identities["geometries_sha256"]) != 1:
        problems.append("orbital basis or geometry identity is not one value")
    write(out, {"block": block, "level": int(level), "streams": len(rows), "processes": len(runs),
                "nonzero_returncodes": nonzero, "ledger_cache_modes": caches,
                "identities": {k: sorted(v, key=str) for k, v in identities.items()},
                "problems": problems, "pass": not problems})
    return 0 if not problems else 1


def routes(step_dir, label, out):
    step_dir = Path(step_dir)
    spec = spec_from_file_location("final_routes", PILOT / "stage2/round2/notebook-prep/final-route-report.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    iterations, sentinels, provisional = {}, {}, {}
    for directory in sorted(p for p in step_dir.iterdir() if p.is_dir() and "--" in p.name):
        summary = read(directory / "summary.json")
        arm = summary["engine"] + "-" + summary["jk"]
        records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
        # Population of stream_analyze's iterations_p50: returned steady attempts.
        production = [r for r in records if r["role"] == "production"]
        attempts = production if summary.get("warmup") else production[1:]
        values = [r.get("iterations", r.get("cycles")) for r in attempts if r["status"] == "returned"]
        values = [v for v in values if v is not None]
        iterations.setdefault(arm, []).extend(v for v in values if v >= 0)
        sentinels[arm] = sentinels.get(arm, 0) + sum(v < 0 for v in values)
        if summary["engine"] == "gqc":
            rows.extend(module.read_worker_run(directory, BUILD, label))
    for row in rows:
        if row["role"] == "production" and row["observed"]:
            value = row["execution"]["occupied_xc_provisional"]
            item = provisional.setdefault(row["arm"], {"configurations_with_provisional_builds": 0, "provisional_builds": 0})
            item["configurations_with_provisional_builds"] += int(value > 0)
            item["provisional_builds"] += value
    reports = module.summarize(rows)
    write(out, {"label": label, "build": BUILD, "routes": reports,
                "median_scf_iterations": {
                    a: {"median": stream_analyze.q(v, 0.5) if v else None, "n": len(v),
                        "unavailable_sentinels_excluded": sentinels[a],
                        "field": "iterations" if a.startswith("gqc") else "cycles",
                        "population": "returned steady attempts"}
                    for a, v in sorted(iterations.items())},
                "occupied_xc_provisional": provisional})
    return 1 if any(row.get("record_missing") for row in reports) else 0


def _passed(arms, arm):
    return {r["id"]: (stream, r) for stream, item in arms[arm].items() for r in item["production"] if r["passed"]}


def _stats(pairs, energy, force):
    """pairs: {id: stream}; energy/force: per-ID signed differences (Eh, Eh/Bohr array)."""
    by_stream = {}
    for sid, stream in pairs.items():
        by_stream.setdefault(stream, []).append(sid)
    offsets = {stream: float(np.mean([energy[i] for i in ids])) for stream, ids in by_stream.items()}
    if not pairs:
        return {"offset_per_stream": {}, "offset_range": None,
                "energy_offset_removed": {"rms": None, "max": None}, "force_component": {"rms": None, "max": None}}
    centered = np.array([energy[i] - offsets[pairs[i]] for i in pairs])
    forces = np.concatenate([np.ravel(force[i]) for i in pairs])
    return {"offset_per_stream": offsets, "offset_range": [min(offsets.values()), max(offsets.values())],
            "energy_offset_removed": {"rms": float(np.sqrt(np.mean(centered**2))), "max": float(np.abs(centered).max())},
            "force_component": {"rms": float(np.sqrt(np.mean(forces**2))), "max": float(np.abs(forces).max())}}


def labels(step_dir, labels_path, out):
    arms = stream_analyze.load(Path(step_dir))
    published = read(labels_path)
    hartree, bohr = stream_analyze.LABEL_HARTREE, stream_analyze.LABEL_BOHR
    result = {"cohort": f"{Path(step_dir).name}-production",
              # Distinct production configurations of the block, as in the first measurement's file.
              "n": len({r["id"] for arm in ARMS for item in arms[arm].values() for r in item["production"]}),
              "programs": {}, "between_programs": {}, "direct_minus_df": {},
              "units": {"energy": "Eh", "force": "Eh/Bohr"},
              "label_units": {"hartree_ev": hartree, "bohr_angstrom": bohr}}
    passed = {arm: _passed(arms, arm) for arm in ARMS}
    for arm in ARMS:
        pairs = {sid: stream for sid, (stream, _) in passed[arm].items()}
        energy, force = {}, {}
        for sid, (stream, row) in passed[arm].items():
            label = published[stream]["samples"][sid]
            energy[sid] = label["energy_ev"] / hartree - row["energy"]
            force[sid] = np.asarray(label["forces_ev_per_angstrom"]) * bohr / hartree - np.asarray(row["forces_eh_per_bohr"])
        result["programs"][arm] = {**_stats(pairs, energy, force), "n": len(pairs)}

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


def memory(step_dir, out):
    """Per arm, over every recorded structure (all roles), the maxima of the worker's process-level
    `device_memory_mib_after` and device-wide `gpu_memory_used_mib_after`, and the larger of the two."""
    arms = stream_analyze.load(Path(step_dir))
    result = {}
    for arm, streams in sorted(arms.items()):
        row = {}
        for field in ("device_memory_mib_after", "gpu_memory_used_mib_after"):
            values = [(r[field], stream, r["id"]) for stream, item in streams.items() for r in item["records"]
                      if r.get(field) is not None]
            top = max(values, default=None)
            row[field] = {"max_mib": top[0] if top else None, "stream": top[1] if top else None,
                          "id": top[2] if top else None, "records_with_value": len(values),
                          "records": sum(len(item["records"]) for item in streams.values())}
        maxima = [row[f]["max_mib"] for f in ("device_memory_mib_after", "gpu_memory_used_mib_after")
                  if row[f]["max_mib"] is not None]
        row["max_of_both_mib"] = max(maxima, default=None)
        result[arm] = row
    write(out, {"block": Path(step_dir).name, "arms": result})
    return 0


def combine(manifest_path, measure_dir, extension_dir, level, out_manifest, out_dir):
    manifest = read(manifest_path)
    problems = (inventory_problems(measure_dir, manifest, "measure", level)
                + inventory_problems(extension_dir, manifest, "extension", level))
    if problems:
        raise SystemExit("combine refused: " + "; ".join(problems[:5]))
    combined = dict(manifest)
    combined["blocks"] = {**manifest["blocks"], "combined": manifest["blocks"]["measure"] + manifest["blocks"]["extension"]}
    write(out_manifest, combined)
    out_dir = Path(out_dir)
    out_dir.mkdir()
    for source, block in ((Path(measure_dir), "measure"), (Path(extension_dir), "extension")):
        for name in sorted(expected_directories(manifest, block)):
            (out_dir / name).symlink_to((source / name).resolve())
    return 0


def main():
    action, *args = sys.argv[1:]
    actions = {"check": check, "routes": routes, "labels": labels, "memory": memory, "combine": combine}
    raise SystemExit(actions[action](*args))


if __name__ == "__main__":
    main()
