"""Qualification and work census for the D9 resident-AO diagnostic."""

import importlib
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent))
d9 = importlib.import_module("packed-planner-campaign")
stack = d9.stack

SWITCH = "GENERATIVEQC_DIAG_KS_DF_RESIDENT_AO"
FLAGS = {**d9.BASE, **d9.options(d9.TILES), **d9.AO_OBSERVE}
POINT_FIELDS = (
    "xc_point_batch_tiles", "xc_point_batch_bytes", "xc_resident_ao_bytes",
    "xc_point_ao_visits", "occupied_xc_provisional",
    "xc_potential_provider_allowance", "xc_density_provider_allowance",
)


def records(directory, prefix):
    (path,) = directory.glob(f"{prefix}-*.jsonl")
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def xc_census(path):
    rows = []
    for event in records(path, "trace"):
        if event["operation"] != "cuda_ks_xc_shared":
            continue
        if not event["valid"] or event["dropped_regions"]:
            raise ValueError("missing or invalid SCF XC work trace")
        row = {k: event["counters"].get(k) for k in POINT_FIELDS}
        row["ao_eval_regions"] = sum(region["name"] == "xc_ao" for region in event["regions"])
        rows.append(row)
    if not rows or any(
        any(row[k] is None for k in POINT_FIELDS[:5]) for row in rows
    ):
        raise ValueError("incomplete native SCF resident-AO census")
    return rows


def resident_diagnostic(path):
    values = {}
    found = set()
    for event in records(path, "progress"):
        if event["name"] != "diagnostic_ks_df_resident_ao":
            continue
        found.add(event["id"])
        if event["event"] == "VALUE":
            values[event["key"]] = event["value"]
    if len(found) > 1:
        raise ValueError("resident AO was attempted more than once on one owner")
    return values


def ao_plan(view):
    return {key: value for key, value in view["ao_selection"].items()
            if key != "discovery_seconds"}


class Campaign(d9.Campaign):
    def __init__(self, project, config, root, revision, archive_path):
        super().__init__(project, config, root, revision, archive_path)
        cfg = stack.read(config)
        if any(SWITCH in env for env in (cfg["environment"], cfg["arm_environment"]["gqc"])):
            raise ValueError("ambient resident AO switch in the build receipt")

    def observe_resident(self, case, level, label, flags, oracle):
        row, view = self.observe(case, level, label, flags, oracle)
        path = self.root / label
        census = xc_census(path)
        if len(census) != row["fock_builds"]:
            raise ValueError("SCF XC census and physical Fock counts differ")
        return row, view, census, resident_diagnostic(path)

    def run_qualification(self):
        results = []
        for level in stack.LEVELS:
            for index, case in enumerate(self.cases):
                tag = f"L{level}-{index:02d}"
                oracle = self.oracle(case, level, f"{tag}-oracle")
                off, before, xc_before, rejected = self.observe_resident(
                    case, level, f"{tag}-off", FLAGS, oracle)
                on, after, xc_after, diagnostic = self.observe_resident(
                    case, level, f"{tag}-on", {**FLAGS, SWITCH: "1"}, oracle)
                comparison = self.compare_work(off, on, level)
                if rejected:
                    raise ValueError("switch-off requested the diagnostic")
                if (d9.signature(before) != d9.signature(after)
                        or before["xc_tiles"] != after["xc_tiles"]
                        or ao_plan(before) != ao_plan(after)
                        or off["jk_action_counts"] != on["jk_action_counts"]):
                    raise ValueError(f"{tag}: the DF/XC planner changed outside R1")
                gate = on["grid_points"] >= 2**19
                if bool(diagnostic) != gate:
                    raise ValueError(f"{tag}: diagnostic request disagrees with compact gate")
                if diagnostic and case["role"] == "exact" and diagnostic["exact_replayed"] != 1:
                    raise ValueError(f"{tag}: exact LR did not replay")
                for a, b in zip(xc_before, xc_after, strict=True):
                    invariant = (*POINT_FIELDS[:2], *POINT_FIELDS[3:])
                    if any(a[k] != b[k] for k in invariant):
                        raise ValueError(f"{tag}: other XC selection changed")
                    if a["xc_resident_ao_bytes"] or (
                        b["xc_resident_ao_bytes"] and b["ao_eval_regions"]
                    ):
                        raise ValueError(f"{tag}: partial or unexpected AO cache use")
                resident = {row["xc_resident_ao_bytes"] for row in xc_after}
                if len(resident) != 1:
                    raise ValueError(f"{tag}: resident bytes changed across SCF builds")
                (resident_bytes,) = resident
                if resident_bytes and (not diagnostic or resident_bytes > diagnostic[
                    "resident_ao_allowance_bytes"
                ]):
                    raise ValueError(f"{tag}: resident bytes exceed the recorded allowance")
                results.append({
                    "id": case["id"], "level": level, "bin": case["bin"],
                    "role": case["role"], "grid_points": on["grid_points"],
                    "tiles": after["xc_tiles"], "fock_builds": on["fock_builds"],
                    "resident_bytes": resident_bytes, "compact_grid_gate": gate,
                    "diagnostic": diagnostic, "xc_before": xc_before, "xc_after": xc_after,
                    "planner": d9.signature(after), "delta_against_switch_off": comparison,
                    "switch_off_oracle": before["endpoint"], "switch_on_oracle": after["endpoint"],
                    "energy_bit_equal": d9.bit_equal(off["energy"], on["energy"]),
                    "history_bit_equal": d9.bit_equal(off["ks_history"], on["ks_history"]),
                    "headroom_peak_samples": {
                        "off": before["peak_sampled_device_bytes"],
                        "on": after["peak_sampled_device_bytes"],
                    },
                })
                stack.write(self.root / "qualification.json", results)


if __name__ == "__main__":
    project, config, output = map(Path, sys.argv[1:4])
    revision, archive = sys.argv[4:]
    controller = Campaign(project, config, output, revision, Path(archive))
    with controller.commands:
        controller.run_qualification()
