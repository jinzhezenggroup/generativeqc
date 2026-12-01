"""Build the fixed-seed Transition1x sample manifest (run on qz CPU).

Usage: python -I sample.py Transition1x.h5 inventory.json manifest.json

Stream. One stream is one reaction: a fixed atom list and configurations in
the order of the published ``positions`` array (NEB iteration major, image
minor).

Design. The measure block is a two-stage sample in which every published
configuration of a size bin has the same inclusion probability, so the block
supports estimates for the whole dataset.

- Strata: reactions are binned by atom count (BINS). The measure allocation
  per bin is proportional to the number of published configurations in the
  bin (largest remainder, at least MIN_PER_BIN streams).
- Stage 1, reactions: within a bin the reactions, sorted by ``formula/rxn``,
  are put in a random order and ``m`` of them are drawn by systematic sampling
  with probability proportional to their number of published configurations
  (random start, step N_bin / m on the cumulative configuration count).
- Stage 2, configurations: within a drawn reaction with ``n`` configurations,
  K are taken by systematic sampling over the published order (random real
  start u in [0, n / K), indices floor(u + j n / K)). Order is preserved.

A configuration of bin b is therefore included with probability m_b K / N_b.
Exact duplicate coordinate blocks are published labels and stay in the pool.

Warm-up. Every stream also names the relaxed reactant (index 0) as a warm-up
structure. It is computed first and never counted, so the timed steady state
covers all K sampled configurations instead of dropping the earliest one.
The warm-up entry does not consume random numbers; the drawn streams and
samples are those of manifest schema 2.

Tune and extension blocks are drawn the same way from the reactions left
after the measure draw, so the three blocks are disjoint by reaction. Tune
streams additionally carry the reactant (index 0), the product (index 9) and
the stored transition state of the reaction, flagged ``forced``; they are
used to set gates and reproduce the protocol and are not used for estimates.

Random numbers: ``PCG64(SeedSequence(SEED, spawn_key=(bin, block)))`` with
block 0 = measure, 1 = tune, 2 = extension. Each generator yields, in this
order, the permutation, the stage-1 start and the stage-2 starts of the
drawn reactions in draw order.

The manifest keeps identifiers and a sha256 of each float64 coordinate block,
not coordinates, energies or forces.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

SEED = 20261201
BINS = ((4, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 23))  # inclusive atom counts
MEASURE_TOTAL = 60
MIN_PER_BIN = 4
TUNE_PER_BIN = 2
EXT_PER_BIN = 8
K = 20
ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O"}
BLOCKS = (("measure", 0), ("tune", 1), ("extension", 2))


def allocate(weights: list[float], total: int, minimum: int) -> list[int]:
    """Largest-remainder proportional allocation with a per-bin minimum."""
    rest = total - minimum * len(weights)
    if rest < 0:
        raise ValueError("total is below the per-bin minimum")
    scale = sum(weights)
    exact = [rest * w / scale for w in weights]
    counts = [minimum + int(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - int(exact[i])), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def systematic_pps(pool: list[dict], m: int, rng: np.random.Generator) -> list[dict]:
    """Randomly ordered systematic sampling with probability proportional to size."""
    ordered = [pool[j] for j in rng.permutation(len(pool))]
    sizes = np.array([r["configurations"] for r in ordered], dtype=np.float64)
    step = sizes.sum() / m
    if sizes.max() >= step:
        raise ValueError("a reaction is larger than the sampling step")
    points = rng.uniform(0.0, step) + step * np.arange(m)
    picks = np.searchsorted(np.cumsum(sizes), points, side="right")
    return [ordered[int(i)] for i in picks]


def systematic_indices(n: int, k: int, rng: np.random.Generator) -> list[int]:
    start = rng.uniform(0.0, n / k)
    return [int(math.floor(start + j * n / k)) for j in range(k)]


def main(h5_path: str, inventory_path: str, output: str) -> None:
    inventory = json.loads(Path(inventory_path).read_text())
    rows = inventory["reactions"]
    for row in rows:
        if not (row["finite"] and row["shape_ok"]) or any(z not in ELEMENT for z in row["elements"]) \
                or row["electrons"] % 2 or row["configurations"] < K:
            raise ValueError(f"unexpected reaction record: {row['formula']}/{row['rxn']}")

    def bin_of(natoms: int) -> int:
        for i, (lo, hi) in enumerate(BINS):
            if lo <= natoms <= hi:
                return i
        raise ValueError(f"atom count {natoms} outside BINS")

    pools: list[list[dict]] = [[] for _ in BINS]
    for row in rows:
        pools[bin_of(row["natoms"])].append(row)
    pools = [sorted(p, key=lambda r: (r["formula"], r["rxn"])) for p in pools]
    weight = [sum(r["configurations"] for r in p) for p in pools]
    counts = {"measure": allocate([float(w) for w in weight], MEASURE_TOTAL, MIN_PER_BIN),
              "tune": [TUNE_PER_BIN] * len(BINS), "extension": [EXT_PER_BIN] * len(BINS)}

    manifest = {
        "schema": "t1x-dft-pilot-manifest/3", "seed": SEED, "numpy": np.__version__,
        "rule": __doc__.strip(), "source_file": {k: inventory[k] for k in ("file", "bytes", "md5", "sha256")},
        "bins": [list(b) for b in BINS], "configurations_per_stream": K,
        "published_configurations_total": int(sum(weight)),
        "published_configurations_per_bin": weight,
        "published_reactions_per_bin": [len(p) for p in pools],
        "streams_per_bin": counts,
        "measure_inclusion_probability_per_bin": [counts["measure"][b] * K / weight[b] for b in range(len(BINS))],
        "blocks": {name: [] for name, _ in BLOCKS},
    }
    with h5py.File(h5_path, "r") as handle:
        def entry(row: dict, b: int, picks: list[int], forced: list[int]) -> dict:
            group = handle["data"][row["formula"]][row["rxn"]]
            z = group["atomic_numbers"][()]
            x = np.ascontiguousarray(group["positions"][()], dtype=np.float64)
            n = len(x)
            ts = set(row.get("transition_state_index") or [])
            chosen = sorted(set(picks) | set(forced))
            return {
                "stream": f"{row['formula']}/{row['rxn']}", "bin": b, "split": row["split"],
                "natoms": row["natoms"], "heavy_atoms": row["heavy_atoms"],
                "symbols": [ELEMENT[int(v)] for v in z], "configurations_published": n,
                "warmup": {"id": f"t1x:{row['formula']}/{row['rxn']}:0:warmup", "index": 0, "role": "reactant",
                           "coord_sha256": hashlib.sha256(x[0].tobytes()).hexdigest()},
                "samples": [{"id": f"t1x:{row['formula']}/{row['rxn']}:{i}", "index": i,
                             "iteration": 0 if i < 10 else 1 + (i - 10) // 8,
                             "saved_iterations": 1 + (n - 10) // 8,
                             "systematic": i in picks, "forced": i in forced and i not in picks,
                             "role": ("reactant" if i == 0 else "product" if i == 9 else
                                      "transition_state" if i in ts else "path"),
                             "coord_sha256": hashlib.sha256(x[i].tobytes()).hexdigest()}
                            for i in chosen]}

        for b, pool in enumerate(pools):
            taken: set[tuple[str, str]] = set()
            for name, code in BLOCKS:
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED, spawn_key=(b, code))))
                rest = [r for r in pool if (r["formula"], r["rxn"]) not in taken]
                drawn = systematic_pps(rest, counts[name][b], rng)
                if len({(r["formula"], r["rxn"]) for r in drawn}) != len(drawn):
                    raise ValueError("a reaction was drawn twice")
                for row in drawn:
                    taken.add((row["formula"], row["rxn"]))
                    picks = systematic_indices(row["configurations"], K, rng)
                    if len(set(picks)) != K:
                        raise ValueError("systematic indices repeat")
                    forced = [0, 9, *(row.get("transition_state_index") or [])[:1]] if name == "tune" else []
                    manifest["blocks"][name].append(entry(row, b, picks, forced))
    for name, block in manifest["blocks"].items():
        print(name, len(block), "streams", sum(len(s["samples"]) for s in block), "configurations",
              [sum(1 for s in block if s["bin"] == b) for b in range(len(BINS))])
    Path(output).write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
