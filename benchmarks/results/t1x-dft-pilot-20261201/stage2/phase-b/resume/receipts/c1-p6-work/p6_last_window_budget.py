"""Plan the unstarted L5 combined stage from completed endpoint receipts."""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1])
work = ("p5", "p6-l3", "p6-l5", "p6-plus-p5-l3")
observations = {}
l5_times = defaultdict(list)
for stage in work:
    directory = root / f"c1-{stage}"
    rows = json.loads((directory / f"{stage}-summary.json").read_text())
    start, stop, *_ = (directory / f"{stage}.window").read_text().strip().split("\t")
    wall_seconds = (datetime.fromisoformat(stop) - datetime.fromisoformat(start)).total_seconds()
    call_times = [
        pair[side]["seconds"] for row in rows for pair in row["pairs"]
        for side in ("incumbent", "candidate")
    ]
    observations[stage] = {
        "wall_seconds": wall_seconds,
        "plain_calls": len(call_times),
        "observed_non_engine_s_per_plain_call": (wall_seconds - sum(call_times)) / len(call_times),
    }
    for row in rows:
        if row["level"] == 5:
            l5_times[row["id"]].extend(
                pair[side]["seconds"] for pair in row["pairs"]
                for side in ("incumbent", "candidate")
            )
if len(l5_times) != 21:
    raise ValueError("the L5 scheduling estimate needs the full 21-geometry cohort")
maximum_pairs = 7
total_calls = 2 * maximum_pairs * len(l5_times)
engine_seconds = 2 * maximum_pairs * sum(max(times) for times in l5_times.values())
overhead_seconds = total_calls * max(
    row["observed_non_engine_s_per_plain_call"] for row in observations.values()
)
# Charge the largest observed process/trace overhead and reserve a further
# five minutes for rereading the DSO, trace variation, and platform jitter.
fixed_padding_seconds = 5 * 60
budget_seconds = math.ceil(engine_seconds + overhead_seconds + fixed_padding_seconds)
print(json.dumps({
    "kind": "scheduling estimate",
    "geometry_count": len(l5_times),
    "maximum_pairs_per_geometry": maximum_pairs,
    "maximum_timed_calls": total_calls,
    "component_stage_observations": observations,
    "engine_seconds_using_largest_observation_per_geometry": engine_seconds,
    "overhead_seconds_using_largest_observed_stage_average": overhead_seconds,
    "additional_reserve_seconds": fixed_padding_seconds,
    "minimum_window_seconds": budget_seconds,
}, indent=2, allow_nan=False))
