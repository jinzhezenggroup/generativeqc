"""Read stored basis and endpoint metadata for the packed-storage scope review."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from collections import Counter
from pathlib import Path
from typing import Iterable

RESULTS = Path("benchmarks/results")
ATOMIC_NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16}


def read(path: Path):
    if path.suffix == ".xz":
        with lzma.open(path, "rt") as source:
            return json.load(source)
    return json.loads(path.read_text())


def serialized_sizes(basis: dict) -> dict[int, tuple[int, int]]:
    assert basis["representation"] == "spherical"
    return {
        atom["atomic_number"]: (
            sum(
                (2 * shell["angular_momentum"] + 1) * len(shell["coefficients"])
                for shell in atom["shells"]
            ),
            max(shell["angular_momentum"] for shell in atom["shells"]),
        )
        for atom in basis["elements"]
    }


def nwchem_sizes(path: Path) -> dict[int, tuple[int, int]]:
    sizes: dict[int, int] = Counter()
    max_l: dict[int, int] = {}
    selected = None
    columns: list[bool] = []

    def finish() -> None:
        if selected is not None:
            element, angular = selected
            sizes[element] += (2 * angular + 1) * sum(columns)
            max_l[element] = max(angular, max_l.get(element, 0))

    for line in path.read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields or fields[0] in {"END", "BASIS"}:
            continue
        if fields[0].isalpha():
            finish()
            columns = []
            element = ATOMIC_NUMBER.get(fields[0])
            selected = None if element is None else (element, "SPDFGHI".index(fields[1]))
        elif selected is not None:
            nonzero = [float(value.upper().replace("D", "E")) != 0 for value in fields[1:]]
            if columns:
                columns = [a or b for a, b in zip(columns, nonzero, strict=True)]
            else:
                columns = nonzero
    finish()
    return {element: (sizes[element], angular) for element, angular in max_l.items()}


def dimensions(atoms: Iterable[int], orbital, auxiliary) -> dict:
    elements = tuple(atoms)
    nao = sum(orbital[z][0] for z in elements)
    naux = sum(auxiliary[z][0] for z in elements)
    return dict(
        nao=nao,
        naux=naux,
        orbital_l_max=max(orbital[z][1] for z in elements),
        auxiliary_l_max=max(auxiliary[z][1] for z in elements),
        dense_raw_bytes=dense_raw_bytes(nao, naux),
    )


def dense_raw_bytes(nao: int, naux: int) -> int:
    return nao * nao * naux * 8


def water_clusters(root: Path) -> dict:
    directory = root / RESULTS / "paper-hfdft-cold3-20261120/h100"
    files = read(directory / "inputs.json.xz")["files"]
    small = root / RESULTS / "pbe0-def2-svp-20261003/def2-svp-ho.json"
    mtz = root / "python/generativeqc/data/r2scan3c/def2-mtzvpp-h-ar.json"
    orbital = {"def2-svp": serialized_sizes(read(small)), "def2-mtzvpp": serialized_sizes(read(mtz))}
    owners = {}
    for row in read(directory / "samples.json.xz")["records"]:
        if row["arm"] != "standard" or row["mode"] != "df":
            continue
        name, count = row["method"], row["atoms"]
        if count % 3:
            raise ValueError("water cohort contains a partial molecule")
        key = f"{name}/{count}"
        if key not in owners:
            aux = files[f"inputs/{name}-auxiliary.json"]
            owners[key] = dimensions(
                (8, 1, 1) * (count // 3),
                orbital[row["orbital_basis"].lower()],
                serialized_sizes(aux["value"]),
            )
    return owners


def sgdml(root: Path) -> dict:
    directory = root / RESULTS / "sgdml-ccsdt-pilot-20261128"
    owners = {}
    for molecule, record in read(directory / "manifest.json")["molecules"].items():
        orbital = "cc-pvtz" if molecule == "ethanol" else "cc-pvdz"
        element_tag = "HC" if set(record["symbols"]) <= {"H", "C"} else "HCO"
        basis = directory / "inputs/basis"
        owners[molecule] = dimensions(
            (ATOMIC_NUMBER[s] for s in record["symbols"]),
            serialized_sizes(read(basis / f"{orbital}-{element_tag}.json")),
            serialized_sizes(read(basis / f"{orbital}-jkfit-{element_tag}.json")),
        )
    return owners


def saved_cbs(root: Path) -> dict:
    records = read(root / RESULTS / "cbs-routine-standard-20261025/records.json.xz")
    return {
        cohort: {
            case: [
                dict(orbital=orb, auxiliary=aux, nao=nao, naux=naux,
                     dense_raw_bytes=dense_raw_bytes(nao, naux))
                for orb, aux, nao, naux in zip(
                    row["protocol"]["orbital_bases"], row["protocol"]["auxiliary_bases"],
                    row["protocol"]["nao"], row["protocol"]["naux"], strict=True
                )
            ]
            for case, row in catalog.items()
        }
        for cohort, catalog in (
            ("routine_full_df", records["native"]["native-final5"]["cases"]),
            ("qm7_full_df", records["qm7_controls"]),
        )
    }


def crbh20(root: Path, basis_dir: Path) -> dict:
    directory = root / RESULTS / "crbh20-cbs-20261125"
    assets = {
        f"{orb}{suffix}": basis_dir / f"{orb}{suffix}.dat"
        for orb in ("cc-pvdz", "cc-pvtz", "cc-pvqz")
        for suffix in ("", "-jkfit")
    }
    basis = {name: nwchem_sizes(path) for name, path in assets.items()}
    # Compare the source parser to the serialized H/C/O snapshots as a shape check.
    retained = root / RESULTS / "sgdml-ccsdt-pilot-20261128/inputs/basis"
    for name in ("cc-pvdz", "cc-pvdz-jkfit", "cc-pvtz", "cc-pvtz-jkfit"):
        for z, shape in serialized_sizes(read(retained / f"{name}-HCO.json")).items():
            if basis[name][z] != shape:
                raise ValueError(f"basis counting differs for {name} element {z}")
    systems = read(directory / "inputs.json")["systems"]
    return {
        "basis_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in assets.items()
        },
        "owners": {
            key: {
                name: dimensions(
                    (ATOMIC_NUMBER[element] for element, _ in item["bohr"]),
                    basis[name], basis[name + "-jkfit"],
                )
                for name in ("cc-pvdz", "cc-pvtz", "cc-pvqz")
            }
            for key, item in systems.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("pyscf_basis_dir", type=Path)
    args = parser.parse_args()
    root = args.source_root
    fixtures = read(root / RESULTS / "ccsdt-external-forces-20261125/fixtures.json")
    single_basis = {
        key: dict(nao=row["nao"], naux=row["naux"],
                  dense_raw_bytes=dense_raw_bytes(row["nao"], row["naux"]))
        for key, row in fixtures["cases"].items()
    }
    print(json.dumps(dict(
        water_clusters=water_clusters(root), sgdml_full_df=sgdml(root),
        cbs_ri_jk=saved_cbs(root), df_ccsdt_single_basis=single_basis,
        crbh20=crbh20(root, args.pyscf_basis_dir),
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
