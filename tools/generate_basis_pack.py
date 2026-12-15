#!/usr/bin/env python3
"""Generate the small runtime Gaussian basis pack from Basis Set Exchange.

The generated JSON is intentionally data-only: the native engine still owns
normalization, validation, and all scientific execution. Regenerate it only
from the pinned Basis Set Exchange 0.11 distribution and review any numerical
diff.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _expanded_shells(shell: dict[str, Any]) -> list[dict[str, Any]]:
    """Split BSE combined/general contractions into native single-l shells."""

    angular = [int(value) for value in shell["angular_momentum"]]
    exponents = list(shell["exponents"])
    coefficients = list(shell["coefficients"])
    if len(angular) == 1:
        angular = angular * len(coefficients)
    elif len(angular) != len(coefficients):
        raise ValueError(
            "unsupported BSE shell: angular momenta and contractions cannot "
            "be paired unambiguously"
        )

    expanded: list[dict[str, Any]] = []
    for momentum, contraction in zip(angular, coefficients, strict=True):
        if momentum > 5:
            raise ValueError(
                f"basis contains l={momentum}, above the executable s-p-d-f-g-h scope"
            )
        if len(contraction) != len(exponents):
            raise ValueError("BSE exponent/coefficient lengths differ")
        # Keep decimal strings so pack regeneration does not lose source
        # precision before the runtime converts values to IEEE double.
        expanded.append(
            {
                "angular_momentum": momentum,
                "exponents": exponents,
                "coefficients": contraction,
            }
        )
    return expanded


DEFAULT_BASES = (
    "sto-3g",
    "3-21g",
    "6-31g",
    "6-31g*",
    "6-31g**",
    "6-31+g*",
    "6-31++g**",
    "6-311g*",
    "6-311g**",
    "def2-svp",
    "def2-svpd",
    "def2-tzvp",
    "def2-tzvpp",
    "def2-tzvpd",
    "cc-pvdz",
    "cc-pvtz",
    "aug-cc-pvdz",
    "aug-cc-pvtz",
    "pcseg-1",
    "cc-pvdz-f12",
    "def2-universal-jfit",
    "def2-universal-jkfit",
    "def2-svp-rifit",
    "def2-tzvp-rifit",
    "def2-tzvpp-rifit",
    "cc-pvdz-rifit",
    "cc-pvtz-rifit",
    "cc-pvtz-jkfit",
    "aug-cc-pvdz-rifit",
    "cc-pvdz-f12-optri",
)

DEFAULT_ALIASES = {
    "6-31g(d)": "6-31g*",
    "6-31g(d,p)": "6-31g**",
    "6-31+g(d)": "6-31+g*",
    "6-31++g(d,p)": "6-31++g**",
    "6-311g(d)": "6-311g*",
    "6-311g(d,p)": "6-311g**",
    "def2/j": "def2-universal-jfit",
    "def2-j": "def2-universal-jfit",
    "def2/jk": "def2-universal-jkfit",
    "def2-jk": "def2-universal-jkfit",
    "def2-svp/c": "def2-svp-rifit",
    "def2-tzvp/c": "def2-tzvp-rifit",
    "def2-tzvpp/c": "def2-tzvpp-rifit",
}


def _pack_from_bse_record(
    requested_name: str, basis: dict[str, Any], elements: list[int]
) -> dict[str, Any]:
    packed_elements: dict[str, Any] = {}
    for atomic_number in elements:
        source = basis["elements"].get(str(atomic_number))
        if source is None:
            continue
        if source.get("ecp_potentials") or source.get("ecp_electrons"):
            raise ValueError(
                f"{requested_name} element {atomic_number} requires an ECP"
            )
        shells: list[dict[str, Any]] = []
        for shell in source.get("electron_shells", []):
            shells.extend(_expanded_shells(shell))
        packed_elements[str(atomic_number)] = shells
    return {"elements": packed_elements}


def _filter_preserved_basis(
    record: dict[str, Any], maximum_element: int
) -> dict[str, Any]:
    """Filter a preserved basis record's elements to ``1..maximum_element``."""
    filtered = dict(record)
    filtered["elements"] = {
        key: value
        for key, value in record.get("elements", {}).items()
        if 1 <= int(key) <= maximum_element
    }
    return filtered


def make_pack(
    names: list[str],
    maximum_element: int,
    *,
    bse_json_dir: Path | None = None,
    existing_pack: Path | None = None,
) -> dict[str, Any]:
    """Return a deterministic pack for all elements through ``maximum_element``."""

    elements = list(range(1, maximum_element + 1))
    preserved: dict[str, Any] = {}
    if existing_pack is not None and existing_pack.exists():
        preserved = json.loads(existing_pack.read_text(encoding="utf-8")).get(
            "bases", {}
        )
    packed_bases: dict[str, Any] = {}
    for requested_name in names:
        canonical_name = requested_name.lower().replace("_", "-")
        if bse_json_dir is not None:
            candidate = bse_json_dir / f"{canonical_name.replace('/', '_')}.json"
            if candidate.exists():
                basis = json.loads(candidate.read_text(encoding="utf-8"))
                packed_bases[canonical_name] = _pack_from_bse_record(
                    requested_name, basis, elements
                )
                continue
            if canonical_name in preserved:
                packed_bases[canonical_name] = _filter_preserved_basis(
                    preserved[canonical_name], maximum_element
                )
                continue
            raise FileNotFoundError(
                f"missing BSE JSON {candidate} and no preserved entry for {canonical_name}"
            )
        if canonical_name in preserved:
            packed_bases[canonical_name] = _filter_preserved_basis(
                preserved[canonical_name], maximum_element
            )
            continue
        import basis_set_exchange as bse

        if bse.__version__ != "0.11":
            raise RuntimeError("catalog regeneration requires basis_set_exchange==0.11")
        basis = bse.get_basis(requested_name, elements=elements)
        packed_bases[canonical_name] = _pack_from_bse_record(
            requested_name, basis, elements
        )

    aliases = {
        alias: target
        for alias, target in DEFAULT_ALIASES.items()
        if target in packed_bases and alias not in packed_bases
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": "Basis Set Exchange 0.11",
        "maximum_element": maximum_element,
        "bases": packed_bases,
    }
    if aliases:
        payload["aliases"] = aliases
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--basis",
        action="append",
        dest="bases",
        default=None,
        help="basis name to include; may be repeated",
    )
    parser.add_argument("--maximum-element", type=int, default=18)
    parser.add_argument(
        "--bse-json-dir",
        type=Path,
        default=None,
        help="optional directory of pinned BSE complete JSON 0.1 files",
    )
    parser.add_argument(
        "--preserve-existing",
        type=Path,
        default=None,
        help="optional existing basis_pack.json to retain unchanged records from",
    )
    args = parser.parse_args()
    names = args.bases or list(DEFAULT_BASES)
    if not 1 <= args.maximum_element <= 118:
        raise ValueError("--maximum-element must be in [1, 118]")

    pack = make_pack(
        names,
        args.maximum_element,
        bse_json_dir=args.bse_json_dir,
        existing_pack=args.preserve_existing,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(pack, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
