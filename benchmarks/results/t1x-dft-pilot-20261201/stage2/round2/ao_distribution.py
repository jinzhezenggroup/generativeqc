"""Count spherical contracted AOs on the registered tune and development cohorts."""

import argparse
from collections import Counter
import hashlib
import json
import lzma
from pathlib import Path

from bse_inputs import SYMBOLS


def histogram(rows, dimensions, maximum):
    streams, systems = Counter(), Counter()
    overflow_streams, overflow_systems = 0, 0
    for row in rows:
        orbitals = sum(dimensions[symbol] for symbol in row["symbols"])
        n = len(row["samples"])
        streams[orbitals] += 1
        systems[orbitals] += n
        if orbitals > maximum:
            overflow_streams += 1
            overflow_systems += n
    return {
        "stream_histogram": dict(sorted(streams.items())),
        "production_configuration_histogram": dict(sorted(systems.items())),
        "streams": sum(streams.values()),
        "production_configurations": sum(systems.values()),
        "minimum_aos": min(streams),
        "maximum_aos": max(streams),
        "streams_above_bound": overflow_streams,
        "production_configurations_above_bound": overflow_systems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tune_manifest", type=Path)
    parser.add_argument("development_manifest", type=Path)
    parser.add_argument("basis", type=Path)
    args = parser.parse_args()
    dev_bytes = args.development_manifest.read_bytes()
    main_bytes = args.tune_manifest.read_bytes()
    basis_bytes = args.basis.read_bytes()
    dev = json.loads(dev_bytes)
    original_sha = hashlib.sha256(main_bytes).hexdigest()
    if original_sha != dev["original_manifest_sha256"]:
        raise ValueError("the tune manifest differs from the registered one")
    tune = json.loads(main_bytes)["blocks"]["tune"]
    dev_rows = dev["blocks"]["dev"]
    basis = json.loads(lzma.decompress(basis_bytes))
    relevant = {symbol for row in tune + dev_rows for symbol in row["symbols"]}
    dimensions = {symbol: 0 for symbol in relevant}
    for symbol in relevant:
        atomic_number = SYMBOLS.index(symbol) + 1
        for shell in basis["elements"][str(atomic_number)]["electron_shells"]:
            angular = shell["angular_momentum"]
            coefficients = shell["coefficients"]
            if len(angular) == 1:
                angular = angular * len(coefficients)
            if len(angular) != len(coefficients):
                raise ValueError("unsupported BSE contraction grouping")
            dimensions[symbol] += sum(2 * momentum + 1 for momentum in angular)
    bound = 128
    print(json.dumps({
        "orbital_basis_sha256": hashlib.sha256(basis_bytes).hexdigest(),
        "tune_manifest_sha256": original_sha,
        "development_manifest_sha256": hashlib.sha256(dev_bytes).hexdigest(),
        "spherical_aos_per_atom": dict(sorted(dimensions.items())),
        "bound": bound,
        "tune": histogram(tune, dimensions, bound),
        "development": histogram(dev_rows, dimensions, bound),
    }, indent=2))


if __name__ == "__main__":
    main()
