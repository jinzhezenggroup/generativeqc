"""Adjudicate the measured Direct recompute candidate in stream-cost units."""

from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("inversion", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    if (args.receipt / "exit").read_text().strip() != "0":
        raise ValueError("D1-beta did not exit successfully")
    rows = read(args.receipt / "paired/summary.json")
    traces = read(args.receipt / "paired/trace-receipts.json")
    alternate = read(args.receipt / "engagement/alternate-omega.json")
    start, end, node, window, result = (args.receipt / "window").read_text().strip().split("\t")
    seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    levels = {}
    for level in (3, 5):
        controls = [item for item in rows if item["level"] == level]
        if len(controls) != 21 or len({item["id"] for item in controls}) != 21:
            raise ValueError(f"incomplete Direct cohort at L{level}")
        target = read(args.inversion)["levels"][str(level)]["direct"]
        stream_before = target["projected_mean_s_after_p5"]
        reference = target["reference_mean_s"]
        width = target["projected_tune_lower"] / target["projected_tune_point"]
        design_ms = target["required"][target["binding"]]["additional_direct_ms"]
        caps = read(args.frozen / f"caps-measure-wb97x-l{level}-589b5c1.json")["caps"]["direct"]
        medians = []
        checks = []
        for row in controls:
            pairs = row["pairs"]
            medians.append({
                "id": row["id"], "bin": row["bin"], "repetitions": len(pairs),
                "incumbent_s": median(x["incumbent"]["seconds"] for x in pairs),
                "candidate_s": median(x["candidate"]["seconds"] for x in pairs),
                "paired_s": row["paired_median_s"], "repeat_spread_s": row["paired_spread_s"],
            })
            for pair in pairs:
                first, other = pair["incumbent"], pair["candidate"]
                parity = pair["endpoint_parity"]
                checks.append({
                    "work": all(first[k] == other[k] and type(first[k]) is int
                                for k in ("fock_builds", "iterations")),
                    "oracle": all(arm["delta"][k] <= value
                                  for arm in (first, other) for k, value in caps.items()),
                    "parity": parity["energy_abs"] <= 1e-10
                    and parity["force_component_abs"] <= caps["force_component_abs"],
                })
        d_ms = 1000 * mean(x["paired_s"] for x in medians)
        fraction = mean(x["paired_s"] / x["incumbent_s"] for x in medians)
        points = {}
        for convention, saving in (("delta", d_ms / 1000), ("relative", stream_before * fraction)):
            endpoint = stream_before - saving
            if endpoint <= 0:
                raise ValueError(f"{convention} projects a nonpositive stream endpoint at L{level}")
            point = reference / endpoint
            lower = width * point
            points[convention] = dict(stream_saving_ms=1000 * saving, stream_candidate_s=endpoint,
                                      tune_point=point, tune_lower=lower,
                                      pass_design_requirement=1000 * saving >= design_ms,
                                      pass_point=point >= 1.30, pass_lower=lower > 1.2)
        traced = []
        for row in traces[str(level)]:
            baseline = row["baseline_attribution"]
            candidate = row["candidate_attribution"]
            geo_count = candidate["counters"].get("geometry_rys_recompute_actions", 0)
            paired_case = next(x for x in controls if x["id"] == row["id"])
            physical = {p["candidate"]["fock_builds"] for p in paired_case["pairs"]}
            replay = any("replay" in key for attribution in (baseline, candidate)
                         for key in attribution["regions"] if key.startswith("lr_"))
            traced.append({
                "id": row["id"], "geometry_rys_actions": geo_count, "physical_fock_builds": sorted(physical),
                "incumbent_geometry_rys_actions": baseline["counters"].get("geometry_rys_recompute_actions", 0),
                "incumbent_peak_sampled_device_bytes": row["incumbent_peak_sampled"],
                "candidate_peak_sampled_device_bytes": row["candidate_peak_sampled"],
                "candidate_topology_quote": {
                    key: value for key, value in candidate["progress_values"].items()
                    if "geometry_lr" in key and "bytes" in key
                },
                "has_replay": replay, "agrees": physical == {geo_count} and not replay
                and not baseline["counters"].get("geometry_rys_recompute_actions"),
            })
        (omega,) = (row for row in alternate if row["level"] == level)
        worst = {
            label: {
                k: max((pair["endpoint_parity"] if label == "candidate_vs_incumbent"
                        else pair[label]["delta"])[k] for row in controls for pair in row["pairs"])
                for k in caps
            }
            for label in ("incumbent", "candidate", "candidate_vs_incumbent")
        }
        all_checks = dict(native_report=result == "0",
                          work=all(x["work"] for x in checks), caps=all(x["oracle"] for x in checks),
                          parity=all(x["parity"] for x in checks),
                          traced_recompute=len(traced) == 3 and all(x["agrees"] for x in traced),
                          alternate_omega=omega["omega"] == 0.2 and
                          max(omega["max_abs"], omega["relative_frobenius"]) <= 1e-10,
                          repeat_spread=all(x["paired_s"] > x["repeat_spread_s"] for x in medians),
                          projected=all(all(v for k, v in point.items() if k.startswith("pass_"))
                                        for point in points.values()))
        levels[str(level)] = dict(n=len(medians), incumbent_mean_s=mean(x["incumbent_s"] for x in medians),
                                  candidate_mean_s=mean(x["candidate_s"] for x in medians),
                                  paired_mean_saving_ms=d_ms, paired_relative_fraction=fraction,
                                  stream_baseline_after_p5_s=stream_before, binding_requirement_ms=design_ms,
                                  projections=points, max_delta=worst, alternate_omega=omega,
                                  caps=caps, sample_trace=traced, controls=medians, checks=all_checks)
    print(json.dumps(dict(qualified=all(all(row["checks"].values()) for row in levels.values()),
                          window=dict(start=start, end=end, node=node, stage=window,
                                      wall_s=seconds, card_hours=seconds / 3600),
                          levels=levels), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
