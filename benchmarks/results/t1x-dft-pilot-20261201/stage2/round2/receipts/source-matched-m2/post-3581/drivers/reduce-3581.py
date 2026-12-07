"""Read the actual CUDA grid and block dimensions without a DF trace."""

import json
from pathlib import Path
import sqlite3
import sys


def case(directory, arm, level, frame):
    row = json.loads((directory / "result" / "results.jsonl").read_text())
    if row["converged"] is not True or any(
        value is not True for key, value in row["gates"].items() if key.startswith("G")
    ):
        raise ValueError(f"profile failed frozen acceptance on {arm} L{level} frame {frame}")
    with sqlite3.connect(f"file:{directory / 'xc.sqlite'}?mode=ro", uri=True) as db:
        observed = db.execute("""
            SELECT name.value, kernel.gridX, kernel.gridY, kernel.gridZ,
                   kernel.blockX, kernel.blockY, kernel.blockZ, COUNT(*)
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
            JOIN StringIds AS name ON kernel.shortName = name.id
            WHERE name.value LIKE '%accumulate_compensated_xc_totals%'
               OR name.value LIKE '%tiled_potential%'
               OR name.value LIKE '%tiled_diagonal_potential%'
               OR name.value LIKE '%mirror_symmetric_potential%'
               OR name.value LIKE '%pending_ordered_ring_gram%'
            GROUP BY 1,2,3,4,5,6,7
        """).fetchall()
        total = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    if not total:
        raise ValueError(f"the CUDA launch census is empty on {arm} L{level} frame {frame}")
    return {
        "arm": arm, "level": level, "frame": frame, "route": row["route"],
        "physical_fock_builds": row["fock_builds"], "device_kernels": total,
        "native_ks_execution": row["native_ks_execution"],
        "launches": [{"kernel": name, "grid": dims[:3], "block": dims[3:6],
                      "n": count} for name, *dims, count in observed],
    }


def main(root, path):
    root = Path(root)
    with Path(path).open("x") as output:
        entries = [case(root / f"{arm}-L{level}-{frame}", arm, level, frame)
                   for arm in ("M2", "C2") for level in (3, 5) for frame in (9, 1941)]
        json.dump(entries, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
