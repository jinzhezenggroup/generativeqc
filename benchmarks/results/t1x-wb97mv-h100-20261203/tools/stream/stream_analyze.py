"""Summarize one run_streams.py output root (run on qz CPU).

Usage: python -I stream_analyze.py OUT_ROOT MANIFEST.json BLOCK OUTPUT.json [LABELS.json]

Per arm (ENGINE-JK[-energy]) and stream it reads summary.json and
records.jsonl and reports:
- the chain sampled -> returned -> converged -> passed QC;
- steady per-structure seconds (structures 2..N), the first-structure
  seconds, import and setup seconds and the whole-process seconds;
- labels per GPU hour, steady and whole process, pooled over streams as
  passed / summed seconds (not a mean of per-stream rates);
- gate distributions (net force and net torque maxima);
- for GPU4PySCF the SCF and force phases; for GenerativeQC the difference
  between the energy-and-forces arm and the energy-only arm when both ran.

Engine-to-engine agreement is reported for every pair of arms that share the
Coulomb/exchange treatment and computed forces. With LABELS.json the
deviations from the published labels are added (offset per stream,
offset-removed energy deviation, force components).

Steady state is every production structure when the stream ran a warm-up
structure, otherwise structures 2..N. Failed or unconverged attempts keep
their seconds in every denominator and add nothing to the numerators.

With BLOCK = measure the dataset estimate is added. Per bin b it uses the mean
over streams of the stream's mean steady seconds t_b, pass fraction p_b and
start-up overhead o_b (whole-process seconds minus the summed production
seconds). With N_b published configurations and R_b published reactions:
- seconds per attempted label T = sum_b (N_b / N) t_b;
- QC-passed labels per GPU hour = 3600 * (sum_b (N_b / N) p_b) / T;
- dataset GPU hours = (sum_b N_b t_b + sum_b R_b o_b) / 3600, reported with
  its two terms.
Ratios between engines are ratios of these estimates, never means of
per-stream or per-bin ratios. Intervals are 95% percentile intervals from a
bootstrap that resamples streams within bins, with the same resampled streams
for every arm.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_C, _MU0 = 299792458.0, 4.0e-7 * math.pi
_HPLANCK, _E, _ME = 6.626070040e-34, 1.6021766208e-19, 9.10938356e-31
_EPS0 = 1 / _MU0 / _C**2
_HBAR = _HPLANCK / (2 * math.pi)
LABEL_BOHR = 4e10 * math.pi * _EPS0 * _HBAR**2 / _ME / _E**2  # Angstrom, ase.units 3.22.1 (CODATA 2014)
LABEL_HARTREE = _ME * _E**3 / 16 / math.pi**2 / _EPS0**2 / _HBAR**2  # eV
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 20261201


def q(values, p):
    return float(np.quantile(np.asarray(values, dtype=np.float64), p)) if len(values) else None


def load(root: Path) -> dict:
    arms = defaultdict(dict)
    for summary_path in sorted(root.glob("*/summary.json")):
        stream_name, arm = summary_path.parent.name.split("--")
        summary = json.loads(summary_path.read_text())
        records = [json.loads(line) for line in (summary_path.parent / "records.jsonl").read_text().splitlines()]
        arms[arm][summary["stream"]] = {"summary": summary, "directory": summary_path.parent, "records": records,
                                        "production": [r for r in records if r["role"] == "production"]}
    return arms


def arm_report(streams: dict) -> dict:
    chain = defaultdict(int)
    steady, first, setup, imports, whole, iters = [], [], [], [], [], []
    passed_steady = passed_all = 0
    steady_seconds_sum = whole_sum = 0.0
    net_force, net_torque, scf, force = [], [], [], []
    failures = []
    per_stream = {}
    for name, item in streams.items():
        s, prod = item["summary"], item["production"]
        for key, value in s["chain"].items():
            chain[key] += value
        attempts = prod if s.get("warmup") else prod[1:]
        rest = [r for r in attempts if r["status"] == "returned"]
        steady += [r["seconds"] for r in rest]
        steady_seconds_sum += sum(r["seconds"] for r in attempts)
        passed_steady += sum(1 for r in attempts if r["passed"])
        passed_all += sum(1 for r in prod if r["passed"])
        whole_sum += s["end_to_end_seconds"]
        whole.append(s["end_to_end_seconds"])
        if prod and prod[0]["status"] == "returned":
            first.append(prod[0]["seconds"])
        setup.append(s["setup_seconds"])
        imports.append(s["import_seconds"])
        iters += [r.get("iterations", r.get("cycles")) for r in rest if r.get("iterations", r.get("cycles")) is not None]
        net_force += [r["net_force_max"] for r in prod if "net_force_max" in r]
        net_torque += [r["net_torque_max"] for r in prod if "net_torque_max" in r]
        scf += [r["scf_seconds"] for r in rest if r.get("scf_seconds") is not None]
        force += [r["force_seconds"] for r in rest if r.get("force_seconds") is not None]
        failures += [{"stream": name, **f} for f in s["failures"]]
        per_stream[name] = {
            "natoms": s["natoms"], "steady_mean": float(np.mean([r["seconds"] for r in rest])) if rest else None,
            "steady_attempts": len(attempts),
            "steady_mean_all_attempts": float(np.mean([r["seconds"] for r in attempts])) if attempts else None,
            "steady_pass_fraction": float(np.mean([bool(r["passed"]) for r in attempts])) if attempts else None,
            "startup_overhead": s["end_to_end_seconds"] - sum(r["seconds"] for r in prod),
            "warmup_seconds": (s.get("warmup") or {}).get("seconds"),
            "steady_p50": q([r["seconds"] for r in rest], 0.5), "first": prod[0].get("seconds") if prod else None,
            "import": s["import_seconds"], "setup": s["setup_seconds"], "whole": s["end_to_end_seconds"],
            "chain": s["chain"], "peak_mib": s["peak_device_memory_mib_nvidia_smi"],
            "iterations_p50": s.get("steady_iterations_p50")}
    return {
        "streams": len(streams), "chain": dict(chain), "failures": failures,
        "steady_seconds": {"p50": q(steady, 0.5), "p90": q(steady, 0.9), "mean": float(np.mean(steady)) if steady else None},
        "first_structure_seconds": {"p50": q(first, 0.5), "max": max(first) if first else None},
        "import_seconds_p50": q(imports, 0.5), "setup_seconds_p50": q(setup, 0.5),
        "whole_process_seconds_p50": q(whole, 0.5),
        "labels_per_gpu_hour_steady": passed_steady / (steady_seconds_sum / 3600) if steady_seconds_sum else None,
        "labels_per_gpu_hour_whole_process": passed_all / (whole_sum / 3600) if whole_sum else None,
        "iterations_p50": q(iters, 0.5),
        "net_force_max": {"p50": q(net_force, 0.5), "p99": q(net_force, 0.99), "max": max(net_force) if net_force else None},
        "net_torque_max": {"p50": q(net_torque, 0.5), "p99": q(net_torque, 0.99), "max": max(net_torque) if net_torque else None},
        "steady_phase_seconds": {"scf_mean": float(np.mean(scf)) if scf else None,
                                 "force_mean": float(np.mean(force)) if force else None},
        "per_stream": per_stream}


def pair_difference(a: dict, b: dict) -> dict:
    """Differences a - b over structures both arms passed; energies also with the per-stream mean removed."""
    de, dc, df, n = [], [], [], 0
    for name in a.keys() & b.keys():
        ra = {r["id"]: r for r in a[name]["production"] if r["passed"]}
        rb = {r["id"]: r for r in b[name]["production"] if r["passed"]}
        common = sorted(ra.keys() & rb.keys())
        if not common:
            continue
        n += len(common)
        d = np.array([ra[sid]["energy"] - rb[sid]["energy"] for sid in common])
        de += np.abs(d).tolist()
        dc += np.abs(d - d.mean()).tolist()
        df += [float(np.abs(np.asarray(ra[sid]["forces_eh_per_bohr"]) - np.asarray(rb[sid]["forces_eh_per_bohr"])).max())
               for sid in common]
    return {"common_passed": n, "energy_max_abs": max(de) if de else None, "energy_p50": q(de, 0.5),
            "energy_stream_centered_max_abs": max(dc) if dc else None,
            "force_component_max_abs": max(df) if df else None, "force_component_p50_of_structure_max": q(df, 0.5)}


def label_report(streams: dict, labels: dict) -> dict:
    offsets, centered, forces, worst = [], [], [], {}
    for name, item in streams.items():
        rows = [r for r in item["production"] if r["passed"]]
        if not rows:
            continue
        e = np.array([r["energy"] for r in rows])
        le = np.array([labels[name]["samples"][r["id"]]["energy_ev"] for r in rows]) / LABEL_HARTREE
        d = le - e
        offset = float(d.mean())
        f = np.concatenate([
            (np.asarray(labels[name]["samples"][r["id"]]["forces_ev_per_angstrom"]) * LABEL_BOHR / LABEL_HARTREE
             - np.asarray(r["forces_eh_per_bohr"])).ravel() for r in rows])
        offsets.append(offset)
        centered.append(d - offset)
        forces.append(f)
        worst[name] = {"offset": offset, "energy_centered_max_abs": float(np.abs(d - offset).max()),
                       "force_max_abs": float(np.abs(f).max()), "structures": len(rows)}
    c, f = np.concatenate(centered), np.concatenate(forces)
    return {"streams": len(offsets), "structures": int(c.size), "offset_min": min(offsets), "offset_max": max(offsets),
            "energy_centered_max_abs": float(np.abs(c).max()), "energy_centered_rms": float(np.sqrt(np.mean(c**2))),
            "force_max_abs": float(np.abs(f).max()), "force_rms": float(np.sqrt(np.mean(f**2))), "per_stream": worst}


def dataset_estimate(reports: dict, manifest: dict, block: str) -> dict:
    """Configuration-weighted dataset estimates with a paired stream bootstrap inside bins."""
    n_bin = np.asarray(manifest["published_configurations_per_bin"], dtype=np.float64)
    r_bin = np.asarray(manifest["published_reactions_per_bin"], dtype=np.float64)
    weights = n_bin / n_bin.sum()
    bin_of = {s["stream"]: s["bin"] for s in manifest["blocks"][block]}
    arms = sorted(reports)
    common = sorted(set.intersection(*[
        {n for n, row in reports[a]["per_stream"].items() if row["steady_mean_all_attempts"] is not None}
        for a in arms])) if arms else []
    by_bin = [[n for n in common if bin_of[n] == b] for b in range(len(weights))]
    out = {"bin_weights": weights.tolist(), "published_configurations_per_bin": n_bin.tolist(),
           "published_reactions_per_bin": r_bin.tolist(), "streams_per_bin": [len(b) for b in by_bin],
           "streams_missing_from_an_arm": sorted(set(bin_of) - set(common)),
           "bootstrap": {"replicates": BOOTSTRAP, "seed": BOOTSTRAP_SEED, "paired_by_stream": True}, "arms": {}, "ratios": {}}
    if any(not b for b in by_bin):
        out["error"] = "a bin has no stream common to all arms"
        return out
    table = {a: {key: [np.array([reports[a]["per_stream"][n][key] for n in names]) for names in by_bin]
                 for key in ("steady_mean_all_attempts", "steady_pass_fraction", "startup_overhead")} for a in arms}

    def estimate(arm: str, picks: list | None = None) -> dict:
        def means(key: str) -> np.ndarray:
            return np.array([np.mean(v if picks is None else v[p]) for v, p in
                             zip(table[arm][key], picks or [None] * len(by_bin))])
        t, p, o = means("steady_mean_all_attempts"), means("steady_pass_fraction"), means("startup_overhead")
        seconds = float(weights @ t)
        steady_hours, startup_hours = float(n_bin @ t) / 3600, float(r_bin @ o) / 3600
        return {"seconds_per_attempted_label": seconds, "pass_fraction": float(weights @ p),
                "labels_per_gpu_hour_steady": 3600 * float(weights @ p) / seconds,
                "dataset_gpu_hours": steady_hours + startup_hours, "dataset_gpu_hours_steady": steady_hours,
                "dataset_gpu_hours_startup": startup_hours,
                "bin_mean_seconds": t.tolist(), "bin_pass_fraction": p.tolist(), "bin_startup_overhead_seconds": o.tolist()}

    point = {a: estimate(a) for a in arms}
    keys = ("seconds_per_attempted_label", "labels_per_gpu_hour_steady", "dataset_gpu_hours")
    # Ratios are always GenerativeQC over GPU4PySCF within one Coulomb/exchange treatment.
    pairs = [(a, b) for a in arms for b in arms
             if a.startswith("gqc-") and b.startswith("gpu4pyscf-") and a.split("-")[1:] == b.split("-")[1:]]
    draws = {a: {k: np.zeros(BOOTSTRAP) for k in keys} for a in arms}
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for i in range(BOOTSTRAP):
        picks = [rng.integers(0, len(names), len(names)) for names in by_bin]
        for a in arms:
            e = estimate(a, picks)
            for k in keys:
                draws[a][k][i] = e[k]
    for a in arms:
        out["arms"][a] = {**point[a], **{k + "_ci95": [float(v) for v in np.quantile(draws[a][k], [0.025, 0.975])] for k in keys}}
    for a, b in pairs:
        for label, key, invert in (("throughput", "labels_per_gpu_hour_steady", False), ("dataset_gpu_hours", "dataset_gpu_hours", True)):
            value = point[b][key] / point[a][key] if invert else point[a][key] / point[b][key]
            sample = draws[b][key] / draws[a][key] if invert else draws[a][key] / draws[b][key]
            lo, hi = (float(v) for v in np.quantile(sample, [0.025, 0.975]))
            out["ratios"][f"{a}_over_{b}__{label}"] = {
                "value": value, "ci95": [lo, hi], "ci95_relative_width": (hi - lo) / value,
                "meaning": (f"{a} labels per GPU hour divided by {b}" if not invert
                            else f"{b} dataset GPU hours divided by {a}")}
    return out


def main(out_root: str, manifest_path: str, block: str, output: str, labels_path: str | None = None) -> None:
    arms = load(Path(out_root))
    manifest = json.loads(Path(manifest_path).read_text())
    reports = {arm: arm_report(streams) for arm, streams in arms.items()}
    out = {"schema": "t1x-dft-pilot-stream-analysis/1", "root": str(out_root), "block": block,
           "label_units": {"hartree_ev": LABEL_HARTREE, "bohr_angstrom": LABEL_BOHR}, "arms": reports,
           "engine_differences": {}, "energy_only_split": {}, "labels": {}}
    names = sorted(arms)
    for a in names:
        for b in names:
            if a < b and "energy" not in a and "energy" not in b:
                out["engine_differences"][f"{a}__vs__{b}"] = pair_difference(arms[a], arms[b])
    for arm in names:
        energy_arm = arm + "-energy"
        if energy_arm in reports and reports[arm]["steady_seconds"]["mean"] and reports[energy_arm]["steady_seconds"]["mean"]:
            total, energy = reports[arm]["steady_seconds"]["mean"], reports[energy_arm]["steady_seconds"]["mean"]
            out["energy_only_split"][arm] = {"energy_and_forces_mean": total, "energy_only_mean": energy,
                                            "difference": total - energy}
    if labels_path:
        labels = json.loads(Path(labels_path).read_text())
        for arm in names:
            if "energy" not in arm:
                out["labels"][arm] = label_report(arms[arm], labels)
    if block == "measure":
        out["dataset_estimate"] = dataset_estimate({a: r for a, r in reports.items() if "energy" not in a}, manifest, block)
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    brief = {arm: {k: v for k, v in r.items() if k != "per_stream"} for arm, r in reports.items()}
    print(json.dumps({"arms": brief, "engine_differences": out["engine_differences"],
                      "energy_only_split": out["energy_only_split"],
                      "labels": {a: {k: v for k, v in r.items() if k != "per_stream"} for a, r in out["labels"].items()},
                      "dataset_estimate": out.get("dataset_estimate")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
