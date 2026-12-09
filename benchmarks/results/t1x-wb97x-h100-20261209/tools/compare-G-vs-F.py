"""Per-record comparison of the G and F re-measurement records for one block and grid (addendum 23).

Usage: python compare-G-vs-F.py F_STEP_DIR G_STEP_DIR NAME OUT.json
  F_STEP_DIR / G_STEP_DIR  an extracted block step (measure/ or extension/) of run-remeasure-{F,G}.sh

Records are paired by arm, configuration ID and role (warm-up, production, repeat-first), so the
repeat-first call of a stream is compared with its own counterpart, never with the production call of
the same ID. For each GenerativeQC arm it lists two sets:
  1. records whose energy differs between G and F by more than the arm's frozen energy cap
     (DF 4e-8 Eh, Direct 5e-9 Eh);
  2. records whose iteration or Fock-build count differs between G and F.
It also gives the largest energy and force-component differences over all records and over the
records outside both sets. The GPU4PySCF arms run the same code on both dates; their largest
differences are reported as a control.
"""
import json
import sys
from collections import Counter
from pathlib import Path

CAP = {"df": 4e-8, "direct": 5e-9}


def records(step):
    out = {}
    for path in sorted(Path(step).glob("*--*/records.jsonl")):
        stream, arm = path.parent.name.split("--")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (arm, r["id"], r["role"])
            if key in out:
                raise SystemExit(f"{path}: duplicate record {key}")
            out[key] = r
    return out


def main():
    f_dir, g_dir, name, out = sys.argv[1:5]
    f, g = records(f_dir), records(g_dir)
    result = {"name": name, "caps_eh": CAP, "pairing": "arm, id, role", "arms": {}}
    for arm in sorted({k[0] for k in f} | {k[0] for k in g}):
        keys = sorted({k[1:] for k in f if k[0] == arm} | {k[1:] for k in g if k[0] == arm})
        missing = [list(k) for k in keys if (arm, *k) not in f or (arm, *k) not in g]
        energy_set, count_set, status_diff, rows = [], [], [], []
        for i, role in keys:
            a, b = f.get((arm, i, role)), g.get((arm, i, role))
            if a is None or b is None:
                continue
            if a["status"] != "returned" or b["status"] != "returned":
                status_diff.append({"id": i, "role": role, "F": a["status"], "G": b["status"]})
                continue
            de = b["energy"] - a["energy"]
            dfm = max(abs(x - y) for ra, rb in zip(a["forces_eh_per_bohr"], b["forces_eh_per_bohr"])
                      for x, y in zip(ra, rb))
            row = {"id": i, "role": role, "E_F": a["energy"], "E_G": b["energy"], "dE": de, "max_dF": dfm,
                   "iterations_F": a.get("iterations"), "iterations_G": b.get("iterations"),
                   "fock_builds_F": a.get("fock_builds"), "fock_builds_G": b.get("fock_builds")}
            rows.append(row)
            if not arm.startswith("gqc-"):
                continue
            jk = arm.split("-", 1)[1]
            if abs(de) > CAP[jk]:
                energy_set.append(row)
            if (a.get("iterations"), a.get("fock_builds")) != (b.get("iterations"), b.get("fock_builds")):
                count_set.append(row)
        flagged = {(r["id"], r["role"]) for r in energy_set + count_set}
        rest = [r for r in rows if (r["id"], r["role"]) not in flagged]
        e_ids = {(r["id"], r["role"]) for r in energy_set}
        c_ids = {(r["id"], r["role"]) for r in count_set}
        result["arms"][arm] = {
            "records": len(keys), "records_by_role": dict(Counter(role for _, role in keys)),
            "missing_on_one_side": missing, "status_differences": status_diff,
            "max_abs_dE": max((abs(r["dE"]) for r in rows), default=0.0),
            "max_abs_dF": max((r["max_dF"] for r in rows), default=0.0),
            "outside_sets": {"records": len(rest), "max_abs_dE": max((abs(r["dE"]) for r in rest), default=0.0),
                             "max_abs_dF": max((r["max_dF"] for r in rest), default=0.0)},
            "set1_energy_over_cap": energy_set, "set2_iteration_or_fock_change": count_set,
            "set2_only": sorted(map(list, c_ids - e_ids)), "set1_only": sorted(map(list, e_ids - c_ids)),
        }
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    for arm, r in result["arms"].items():
        o = r["outside_sets"]
        print(f"{name} {arm}: n={r['records']} {r['records_by_role']} missing={len(r['missing_on_one_side'])} "
              f"status_diff={len(r['status_differences'])} max|dE|={r['max_abs_dE']:.2e} max|dF|={r['max_abs_dF']:.2e} "
              f"outside: n={o['records']} |dE|<={o['max_abs_dE']:.2e} |dF|<={o['max_abs_dF']:.2e} "
              f"set1={[(x['id'], x['role']) for x in r['set1_energy_over_cap']]} "
              f"set2={[(x['id'], x['role']) for x in r['set2_iteration_or_fock_change']]}")


if __name__ == "__main__":
    main()
