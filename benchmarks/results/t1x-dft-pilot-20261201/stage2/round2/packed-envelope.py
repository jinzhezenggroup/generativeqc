"""Record the spherical shape of every counted tune and development configuration."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path

from bse_inputs import SYMBOLS


def dimensions(path, symbols):
    raw = path.read_bytes()
    basis = json.loads(lzma.decompress(raw))
    result = {}
    for symbol in symbols:
        shells = basis["elements"][str(SYMBOLS.index(symbol) + 1)]["electron_shells"]
        orbitals, maximum = 0, 0
        for shell in shells:
            angular = shell["angular_momentum"]
            columns = len(shell["coefficients"])
            angular = angular * columns if len(angular) == 1 else angular
            if len(angular) != columns:
                raise ValueError(f"unrecognized BSE contraction: {symbol} in {path.name}")
            orbitals += sum(2 * value + 1 for value in angular)
            maximum = max(maximum, *angular)
        result[symbol] = (orbitals, maximum)
    return result, sha256(raw).hexdigest()


def bin_id(natoms, bounds):
    return next(i for i, (low, high) in enumerate(bounds) if low <= natoms <= high)


def inventory(tune_manifest, development_manifest, orbital, aux, pilot):
    original_raw, development_raw = (path.read_bytes() for path in (tune_manifest, development_manifest))
    dev = json.loads(development_raw)
    original_sha = sha256(original_raw).hexdigest()
    if original_sha != dev["original_manifest_sha256"]:
        raise ValueError("original manifest differs from registered hash")
    blocks = json.loads(original_raw)["blocks"]
    blocked = {row["stream"] for name in ("measure", "extension") for row in blocks[name]}
    selected = {"tune": blocks["tune"], "development": dev["blocks"]["dev"]}
    names = [row["stream"] for streams in selected.values() for row in streams]
    if set(names) & blocked or len(set(names)) != len(names):
        raise ValueError("off-block shape inventories overlap")
    symbols = {sym for streams in selected.values() for row in streams for sym in row["symbols"]}
    obs, obs_sha = dimensions(orbital, symbols)
    df, df_sha = dimensions(aux, symbols)
    phase_a = pilot / "stage2/phase-a/local"
    tune_exact = {
        row["exact"] for row in map(
            json.loads, (phase_a / "review1-tune-exact-time.jsonl").read_text().splitlines()
        )
    }
    dev_exact = {row["id"] for row in json.loads(
        (phase_a / "review1-metric.json").read_text()
    )["spectra"]}
    out = {}
    for name, streams in selected.items():
        exact = tune_exact if name == "tune" else dev_exact
        entries, counts = [], Counter()
        for row in streams:
            element = row["symbols"]
            nao, naux = (sum(basis[sym][0] for sym in element) for basis in (obs, df))
            lo, lx = (max(basis[sym][1] for sym in element) for basis in (obs, df))
            outside_dimensions = not (64 <= nao <= 124 and 376 <= naux <= 761)
            outside_shells = lo > 2 or lx > 4
            index = bin_id(len(element), dev["bins"])
            samples = row["samples"]
            if name == "development" and len(samples) != 20:
                raise ValueError("development stream has the wrong production count")
            if any(p["id"].endswith(":warmup") for p in samples):
                raise ValueError("uncounted warm-up in the shape inventory")
            counts.update({"outside_dimensions": len(samples) if outside_dimensions else 0,
                           "outside_shells": len(samples) if outside_shells else 0,
                           "outside_union": len(samples) if outside_dimensions or outside_shells else 0})
            for sample in samples:
                entries.append(dict(
                    id=sample["id"], stream=row["stream"], bin=index, spherical_aos=nao,
                    spherical_auxiliaries=naux, orbital_max_l=lo, auxiliary_max_l=lx,
                    exact=sample["id"] in exact, inside=not (outside_dimensions or outside_shells),
                ))
        ids = {row["id"] for row in entries}
        if len(ids) != len(entries) or not exact <= ids:
            raise ValueError("registered route and shape inventories differ")
        out[name] = dict(configurations=len(entries), streams=len(streams), **counts, rows=entries)
    if (out["tune"]["configurations"], out["development"]["configurations"]) != (275, 3600):
        raise ValueError("counted cohorts differ from the registered manifests")
    return dict(
        envelope=dict(orbital_aos=[64, 124], auxiliary_aos=[376, 761], orbital_max_l=2, auxiliary_max_l=4),
        sha256={"tune_manifest": original_sha, "development_manifest": sha256(development_raw).hexdigest(),
                "orbital_basis": obs_sha, "auxiliary_basis": df_sha},
        **out,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for attr in ("tune_manifest", "development_manifest", "orbital", "aux", "pilot"):
        parser.add_argument(attr, type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(**vars(args)), separators=(",", ":")))


if __name__ == "__main__":
    main()
