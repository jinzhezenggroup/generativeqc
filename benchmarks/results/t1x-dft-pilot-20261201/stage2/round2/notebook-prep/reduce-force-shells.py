"""Read the fitted force shell classes and their actual instantiated lowerings."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys


def read_case(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as database:
        selected = list(database.execute(
            "SELECT k.start, k.end, k.streamId, n.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds n ON k.demangledName=n.id "
            "WHERE n.value LIKE '%::shell_panel<%' OR n.value LIKE '%metric_shell_derivative%' "
            "OR n.value LIKE '%metric_pair_derivatives%' OR n.value LIKE '%::unpack_values(%' "
            "ORDER BY k.start"
        ))
    spectral_streams = {stream for _, _, stream, symbol in selected if "::unpack_values(" in symbol}
    if len(spectral_streams) != 1:
        raise ValueError(f"the spectral reconstruction stream is ambiguous in {path}")
    spectral_stream = spectral_streams.pop()
    complete_full_k = False
    classes = defaultdict(lambda: {"launches": 0, "busy_ns": 0})
    for start, stop, stream, symbol in selected:
        if "metric_shell_derivative" in symbol and stream != spectral_stream:
            complete_full_k = True
        match = re.search(r"::shell_panel<([^>]+)>", symbol)
        if not match:
            continue
        args = [int(item) for item in re.findall(r"\) *(\d+)", match[1])]
        if len(args) != 7:
            raise ValueError(f"invalid angular-class template: {symbol}")
        radial = "K.erf" if stream == spectral_stream else "J.full" if complete_full_k else "K.full"
        a, b, p, variant, rys, screen, mixed = args
        key = (radial, a, b, p, variant, "Rys" if rys else "Boys polynomial", bool(screen), bool(mixed))
        classes[key]["launches"] += 1
        classes[key]["busy_ns"] += stop - start
    rows = [
        dict(radial=radial, angular=[a, b, p], execution_variant=variant, lowering=lowering,
             kernel_screening=screen, mixed=mixed, **observed)
        for (radial, a, b, p, variant, lowering, screen, mixed), observed in sorted(classes.items())
    ]
    if {row["radial"] for row in rows} != {"J.full", "K.full", "K.erf"}:
        raise ValueError(f"the timeline could not separate all derivative contractions in {path}")
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = []
    for path in sorted(root.rglob("cuda.sqlite")):
        receipt = json.loads((path.parent / "result/results.jsonl").read_text())
        results.append({"id": receipt["id"], "level": receipt["level"],
                        "trace": str(path.relative_to(root)), "classes": read_case(path)})
    if len(results) != 2:
        raise ValueError("need one fitted force timeline per grid level")
    print(json.dumps(results, indent=2))
