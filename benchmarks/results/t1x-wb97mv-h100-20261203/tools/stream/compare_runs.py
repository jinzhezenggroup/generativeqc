"""Compare two run_streams.py roots that differ in one setting, structure by structure (run on qz CPU).

Usage: python -I compare_runs.py ROOT_A ROOT_B OUTPUT.json

Used for the thread-count check (1 against 8 math threads), the grid-level
check (level 3 against level 5) and the reference-program release check
(GPU4PySCF 1.9.0 against 1.9.3). Only steady structures that returned in both
roots are compared: every production structure when the stream had a warm-up,
otherwise production structures 2..N.

Per arm: mean seconds over the common structures in A and in B, B over A, and
the largest absolute energy and force-component difference between A and B.
Per Coulomb/exchange treatment: GPU4PySCF seconds over GenerativeQC seconds in
A and in B on the structures common to both engines and both roots. These are
pooled over the compared tune structures and are not dataset estimates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from stream_analyze import load


def steady(item: dict) -> dict:
    rows = item["production"] if item["summary"].get("warmup") else item["production"][1:]
    return {r["id"]: r for r in rows if r["status"] == "returned"}


def table(arms: dict) -> dict:
    return {arm: {sid: row for item in streams.values() for sid, row in steady(item).items()}
            for arm, streams in arms.items()}


def setting(arms: dict) -> dict:
    out = {}
    for arm, streams in arms.items():
        s = next(iter(streams.values()))["summary"]
        out[arm] = {"threads": s["threads"].get("OMP_NUM_THREADS"), "grid": s["settings"].get("grid", s["settings"].get("grids.level")),
                    "method": s["method"], "versions": s["settings"].get("versions"), "streams": len(streams)}
    return out


def main(root_a: str, root_b: str, output: str) -> None:
    raw_a, raw_b = load(Path(root_a)), load(Path(root_b))
    a, b = table(raw_a), table(raw_b)
    out = {"schema": "t1x-dft-pilot-run-comparison/1", "root_a": root_a, "root_b": root_b,
           "settings_a": setting(raw_a), "settings_b": setting(raw_b), "arms": {}, "engine_ratio": {}}
    for arm in sorted(a.keys() & b.keys()):
        ids = sorted(a[arm].keys() & b[arm].keys())
        if not ids:
            continue
        ta = np.array([a[arm][i]["seconds"] for i in ids])
        tb = np.array([b[arm][i]["seconds"] for i in ids])
        row = {"structures": len(ids), "seconds_mean_a": float(ta.mean()), "seconds_mean_b": float(tb.mean()),
               "b_over_a": float(tb.mean() / ta.mean()),
               "passed_a": sum(1 for i in ids if a[arm][i]["passed"]), "passed_b": sum(1 for i in ids if b[arm][i]["passed"]),
               "net_torque_max_a": max(a[arm][i]["net_torque_max"] for i in ids if "net_torque_max" in a[arm][i]),
               "net_torque_max_b": max(b[arm][i]["net_torque_max"] for i in ids if "net_torque_max" in b[arm][i])}
        both = [i for i in ids if a[arm][i].get("forces_eh_per_bohr") is not None and b[arm][i].get("forces_eh_per_bohr") is not None]
        row["energy_diff_max_abs"] = max(abs(a[arm][i]["energy"] - b[arm][i]["energy"]) for i in ids)
        if both:
            row["force_component_diff_max_abs"] = max(
                float(np.abs(np.asarray(a[arm][i]["forces_eh_per_bohr"]) - np.asarray(b[arm][i]["forces_eh_per_bohr"])).max())
                for i in both)
        iters = lambda t: [t[arm][i].get("iterations", t[arm][i].get("cycles")) for i in ids]  # noqa: E731
        if all(v is not None for v in iters(a) + iters(b)):
            row["iterations_mean_a"], row["iterations_mean_b"] = float(np.mean(iters(a))), float(np.mean(iters(b)))
        for key in ("scf_seconds", "force_seconds"):
            if all(a[arm][i].get(key) is not None and b[arm][i].get(key) is not None for i in ids):
                row[key + "_mean_a"] = float(np.mean([a[arm][i][key] for i in ids]))
                row[key + "_mean_b"] = float(np.mean([b[arm][i][key] for i in ids]))
        out["arms"][arm] = row
    for jk in ("df", "direct"):
        g, p = f"gqc-{jk}", f"gpu4pyscf-{jk}"
        if all(x in a and x in b for x in (g, p)):
            ids = sorted(a[g].keys() & a[p].keys() & b[g].keys() & b[p].keys())
            if ids:
                mean = lambda t, arm: float(np.mean([t[arm][i]["seconds"] for i in ids]))  # noqa: E731
                out["engine_ratio"][jk] = {
                    "structures": len(ids),
                    "gpu4pyscf_seconds_over_gqc_seconds_a": mean(a, p) / mean(a, g),
                    "gpu4pyscf_seconds_over_gqc_seconds_b": mean(b, p) / mean(b, g)}
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
