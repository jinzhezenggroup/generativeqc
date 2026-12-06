"""Read route and tile evidence from one trace pair per frozen-worker call."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def scope_values(progress, name):
    values = {}
    for row in progress:
        if row["name"] == name and row["event"] == "VALUE":
            values.setdefault(row["id"], {})[row["key"]] = row["value"]
    return list(values.values())


def read_call(trace, progress, call, arm):
    if not trace or any(not row["valid"] or row["dropped_regions"] for row in trace):
        raise ValueError("CUDA trace is absent, invalid or truncated")
    (tile_policy,) = scope_values(progress, "ks_xc_tile_selection")
    scf = [t["counters"] for t in trace if t["operation"] == "cuda_ks_xc_shared"]
    (force,) = [t["counters"] for t in trace if t["operation"] == "stationary_force"]
    counts = call["fock_builds"]
    warm_rebases = sum(row["name"] == "cuda_ks_warm_energy_rebase" and
                      row["event"] == "END" and row["status"] == "returned" for row in progress)
    # The incumbent warm-energy rebase can rebuild J/K at fixed D while
    # retaining the preceding XC. Count it as Fock work without a new Vxc.
    xc_builds = len(scf)
    if type(counts) is not int or not xc_builds or xc_builds + warm_rebases != counts:
        raise ValueError(f"execution shows {xc_builds} XC records and {warm_rebases} warm rebases "
                         f"for {counts} physical Fock builds")
    (scf_tile,) = {row["xc_scf_tile_points"] for row in scf}
    if scf_tile != tile_policy["selected_scf_tile"]:
        raise ValueError("prepared and executed SCF tiles disagree")
    force_tile = force["grid_tile_points"]
    vxc_count = sum(row["xc_indexed_fp64_vxc"] == 1 for row in scf)
    if vxc_count not in (0, xc_builds):
        raise ValueError("potential binding changed across physical builds")
    (allowance,) = {row["xc_potential_provider_allowance"] for row in scf}
    bindings = [
        row for row in scope_values(progress, "cuda_xc_potential_binding")
        if row["tile_points"] == scf_tile and row["provider_allowance_bytes"] == allowance
        and (row["algorithm"] == "indexed-symmetric-cross-gemm") == bool(vxc_count)
    ]
    if not bindings:
        raise ValueError("no prepared point/potential binding matches the executed XC")
    point = next((row for row in reversed(bindings) if row.get("automatic_point_program")), bindings[-1])
    owners = {}
    for owner in scope_values(progress, "prepared_df_value_owner"):
        radial = "erf" if owner["long_range_operator"] else "full_range"
        if radial in owners:
            raise ValueError(f"ambiguous prepared DF owner for {radial}")
        owners[radial] = owner
    if arm == "gqc-df" and "full_range" not in owners:
        raise ValueError("missing primary fitted owner")
    erf_responses = [
        row["counters"] for row in trace
        if row["operation"] == "force_response" and row["counters"].get("response_long_range_operator")
    ]
    panels = [row.get("response_spectral_executed_tile", 0) for row in erf_responses]
    f4 = any(row.get("response_capacity_spectral_admitted") == 1 and
             row.get("response_spectral_executed_tile", 0) > 64 for row in erf_responses)
    long_range_calls = [row for row in trace if row["operation"] == "cuda_lr_eri_action"]
    geometry_direct = sum(row["counters"].get("geometry_rys_recompute_actions", 0)
                          for row in long_range_calls)
    replay_count = sum(any(
        r["name"].startswith("lr_gpu_replay/") for r in row["regions"]
    ) for row in long_range_calls)
    exact_fallback = arm == "gqc-df" and bool(long_range_calls)
    lr_count = len(long_range_calls)
    compact = tile_policy["compact_fitted_range_eligible"] == 1
    matched_force = (tile_policy["compact_force_tile_matched"] == 1
                     and force_tile == scf_tile)
    packed_full = owners.get("full_range", {}).get("value_storage") == 2
    packed_erf = owners.get("erf", {}).get("value_storage") == 2
    selected_full = owners.get("full_range", {}).get("compact_ks_packing_selected") == 1
    selected_erf = owners.get("erf", {}).get("compact_ks_packing_selected") == 1
    if f4 and not (packed_erf and selected_erf):
        raise ValueError("the compact response panel has no A-selected erf owner")
    if exact_fallback and "erf" in owners:
        raise ValueError("independent fitted and exact erf owners both published")
    if compact and not ({"full_range", "erf"} <= owners.keys()):
        raise ValueError("compact XC published without both fitted owners")

    return {
        "observed": True,
        "engaged": {
            "direct_geometry_rys": arm == "gqc-direct" and 0 < geometry_direct == lr_count,
            "direct_mixed_geometry_rys": arm == "gqc-direct" and 0 < geometry_direct < lr_count,
            "df_exact_erf_fallback": exact_fallback,
            "df_retained_exact_erf": exact_fallback and 0 < replay_count == lr_count,
            "df_mixed_exact_erf_replay": exact_fallback and 0 < replay_count < lr_count,
            "full_range_packed_single": packed_full,
            "erf_packed_single": packed_erf,
            "a_full_range_selected": selected_full,
            "a_erf_selected": selected_erf,
            "b_capacity_sized_panel": f4,
            "c_scf_tile_8192": compact and scf_tile == 8192,
            "c_matched_force_tile": compact and matched_force,
            "c_matched_force_tile_8192": compact and matched_force and force_tile == 8192,
            "c_indexed_vxc": compact and scf_tile == 8192 and vxc_count == xc_builds,
            "c_descent_below_8192": compact and scf_tile < 8192,
        },
        "execution": {
            "owners": owners, "erf_force_panels": panels, "scf_tile": scf_tile,
            "force_tile": force_tile, "tile_policy": tile_policy, "point_binding": point,
            "physical_xc_builds": xc_builds, "warm_energy_rebase_builds": warm_rebases,
            "indexed_physical_builds": vxc_count, "geometry_rys_actions": geometry_direct,
            "exact_gpu_replay_actions": replay_count, "total_erf_actions": lr_count,
            "occupied_xc_provisional": sum(row.get("occupied_xc_provisional", 0) for row in scf),
        },
    }


def readback(index_path):
    index = json.loads(index_path.read_text())
    output = []
    root = index_path.parent
    header = {k: v for k, v in index.items() if k != "calls"}
    for call in index["calls"]:
        entry = {**header, **call, "observed": False}
        if call["status"] != "returned":
            entry["reason"] = "non-return"
        else:
            try:
                trace = root / call["trace"]
                progress = root / call["progress"]
                entry.update(read_call(records(trace), records(progress), call, header["arm"]))
                entry["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                entry["progress_sha256"] = hashlib.sha256(progress.read_bytes()).hexdigest()
            except (OSError, KeyError, ValueError) as error:
                entry["reason"] = f"{type(error).__name__}: {error}"
        output.append(entry)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexes", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        for index in args.indexes:
            for row in readback(index):
                print(json.dumps(row, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
