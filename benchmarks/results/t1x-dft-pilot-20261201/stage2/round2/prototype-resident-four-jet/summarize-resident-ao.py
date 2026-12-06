"""Keep the switch-on/off R1 evidence compact without discarding controls."""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys


def maximum(rows, record, field):
    return max(row[record]["delta"][field] for row in rows)


def grid_summary(rows):
    if len(rows) != 21 or Counter(row["role"] for row in rows) != {"fitted": 8, "exact": 13}:
        raise ValueError("qualification is missing a registered control")
    return {
        "controls": len(rows),
        "passed_frozen_caps": len(rows),
        "compact_grid_guard_pass": dict(Counter(r["role"] for r in rows if r["compact_grid_gate"])),
        "resident": sum(r["resident_bytes"] > 0 for r in rows),
        "physical_fock_builds": sum(r["fock_builds"] for r in rows),
        "point_batch_tiles": sorted({x["xc_point_batch_tiles"] for row in rows
                                     for x in row["xc_after"]}),
        "max_resident_bytes": max(r["resident_bytes"] for r in rows),
        "max_counterfactual_ao_panel_bytes": max(
            row["xc_after"][0]["xc_point_ao_visits"] * 32 for row in rows if row["compact_grid_gate"]
        ) if any(row["compact_grid_gate"] for row in rows) else None,
        "quality": {
            label: {
                key: maximum(rows, side, key) for key in rows[0][side]["delta"]
            }
            for label, side in (("off_to_oracle", "switch_off_oracle"),
                                ("on_to_oracle", "switch_on_oracle"))
        },
        "max_delta_against_switch_off": {
            key: max(r["delta_against_switch_off"][key] for r in rows)
            for key in rows[0]["delta_against_switch_off"]
        },
        "bit_equal_e": sum(r["energy_bit_equal"] for r in rows),
        "bit_equal_history": sum(r["history_bit_equal"] for r in rows),
        "max_peak_mib": {
            side: max(r["headroom_peak_samples"][side] for r in rows) / 2**20
            for side in ("off", "on")
        },
        "max_peak_delta_mib": max(
            r["headroom_peak_samples"]["on"] - r["headroom_peak_samples"]["off"] for r in rows
        ) / 2**20,
    }


def controls_table(rows):
    result = [
        "# R1 engagement by control",
        "",
        "Fock counts and tile selections matched for both arms. Peak MiB are sampled",
        "whole-device use. The candidate resident count applies to every SCF build.",
        "The device comparison and oracle deltas are in the qualification JSON.",
        "",
        "| L | ID | Route | Points | Compact grid admitted | Focks | SCF / force tile | Batch tiles | R1 bytes | Peak off / on, MiB |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        record = [
            row["level"], f'`{row["id"]}`', row["role"], row["grid_points"],
            "yes" if row["compact_grid_gate"] else "no", row["fock_builds"],
            " / ".join(map(str, row["tiles"])), row["xc_after"][0]["xc_point_batch_tiles"],
            row["resident_bytes"], " / ".join(
                str(row["headroom_peak_samples"][side] >> 20) for side in ("off", "on")),
        ]
        result.append("| " + " | ".join(map(str, record)) + " |")
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:3])
    with gzip.open(source, "rt") as handle:
        results = json.load(handle)
    if len({(row["id"], row["level"]) for row in results}) != 42 or len(results) != 42:
        raise ValueError("missing or duplicate registered control/level calls")
    levels = {level: grid_summary([row for row in results if row["level"] == level])
              for level in (3, 5)}
    (out / "summary.json").write_text(json.dumps(levels, indent=2) + "\n")
    (out / "CONTROLS.md").write_text(controls_table(results))
