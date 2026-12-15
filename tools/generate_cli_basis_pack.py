"""Generate the shared Python-free native basis catalog from the bundled BSE subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _number(value: object, *, positive: bool, label: str) -> str:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise TypeError(f"{label} must be a decimal scalar")
    text = str(value)
    number = float(text)
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ValueError(f"invalid {label}: {value!r}")
    return text


def load_pack(
    path: Path,
) -> tuple[
    dict[str, object],
    list[tuple[str, list[tuple[int, int, list[tuple[str, str]]]]]],
]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("bases"), dict):
        raise ValueError("unsupported bundled basis-pack schema")

    result = []
    for name, basis in sorted(payload["bases"].items()):
        if not re.fullmatch(r"[a-z0-9,*()+-]+", name):
            raise ValueError(f"invalid canonical basis name: {name!r}")
        elements = basis.get("elements") if isinstance(basis, dict) else None
        if set(basis) != {"elements"} or not isinstance(elements, dict) or not elements:
            raise ValueError(f"{name}: basis requires element records")
        rows = []
        for atomic_text, shells in sorted(
            elements.items(), key=lambda item: int(item[0])
        ):
            atomic_number = int(atomic_text)
            if (
                not 1 <= atomic_number <= 118
                or not isinstance(shells, list)
                or not shells
            ):
                raise ValueError(f"{name}: invalid element record {atomic_text!r}")
            for shell in shells:
                if not isinstance(shell, dict):
                    raise TypeError(f"{name}: shell must be an object")
                if set(shell) != {"angular_momentum", "exponents", "coefficients"}:
                    raise ValueError(
                        f"{name}: native basis records do not silently discard shell metadata"
                    )
                angular = shell.get("angular_momentum")
                exponents = shell.get("exponents")
                coefficients = shell.get("coefficients")
                if (
                    not isinstance(angular, int)
                    or isinstance(angular, bool)
                    or angular < 0
                    or not isinstance(exponents, list)
                    or not isinstance(coefficients, list)
                    or not exponents
                    or len(exponents) != len(coefficients)
                ):
                    raise ValueError(f"{name}: malformed shell for Z={atomic_number}")
                primitives = [
                    (
                        _number(exponent, positive=True, label="basis exponent"),
                        _number(coefficient, positive=False, label="basis coefficient"),
                    )
                    for exponent, coefficient in zip(
                        exponents, coefficients, strict=True
                    )
                ]
                rows.append((atomic_number, angular, primitives))
        result.append((name, rows))
    return payload, result


def _decimal_text(value: object) -> str:
    """Match BasisShell's exact, context-independent decimal canonicalization."""
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise TypeError("basis decimal must be a string or real number")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError("invalid basis decimal") from error
    if not number.is_finite():
        raise ValueError("basis decimal must be finite")
    sign, digits, exponent = number.as_tuple()
    digits = list(digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    if not any(digits):
        return "0"
    return ("-" if sign else "") + "".join(map(str, digits)) + "E" + str(exponent)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def basis_record_json(
    name: str,
    basis: dict[str, object],
    representation: str,
    source: str,
    source_sha256: str,
) -> str:
    """Build the same complete identity-bearing DTO as Python's bundled record."""
    if set(basis) != {"elements"} or not isinstance(basis["elements"], dict):
        raise ValueError(
            f"{name}: native built-in records currently require ECP-free entries"
        )
    elements = []
    source_elements = basis["elements"]
    for atomic_text, source_shells in sorted(
        source_elements.items(), key=lambda item: int(item[0])
    ):
        atomic_number = int(atomic_text)
        shells = []
        for source_group, shell in enumerate(source_shells):
            if set(shell) != {"angular_momentum", "exponents", "coefficients"}:
                raise ValueError(
                    f"{name}: native built-in record cannot omit element ECP metadata"
                )
            shells.append(
                {
                    "angular_momentum": shell["angular_momentum"],
                    "exponents": [_decimal_text(value) for value in shell["exponents"]],
                    "coefficients": [
                        [_decimal_text(value) for value in shell["coefficients"]]
                    ],
                    "source_group": source_group,
                }
            )
        elements.append(
            {
                "atomic_number": atomic_number,
                "shells": shells,
                "nuclear_charge": atomic_number,
                "ecp_core_electrons": 0,
                "ecp_data": None,
            }
        )
    record: dict[str, object] = {
        "schema": "generativeqc.basis",
        "schema_version": 1,
        "name": name,
        "elements": elements,
        "provenance": {
            "source": "generativeqc/data/basis_pack.json; Basis Set Exchange",
            "version": source,
            "license": "BSD-3-Clause",
            "checksum": source_sha256,
        },
        "representation": representation,
        "normalization": "normalized-primitives; native-normalized-contractions",
        "exponent_units": "bohr^-2",
        "ordering": "CCA-cartesian; libcint-real-spherical",
    }
    record["checksum"] = _canonical_hash(record)
    return _canonical_json(record)


def emit(
    pack: list[tuple[str, list[tuple[int, int, list[tuple[str, str]]]]]],
    source_sha256: str,
    source_payload: dict[str, object],
) -> str:
    primitives: list[tuple[str, str]] = []
    shells: list[tuple[int, int, int]] = []
    elements: list[tuple[int, int, int]] = []
    bases: list[tuple[str, int, int, int, int, int, int]] = []

    for name, rows in pack:
        shell_offset = len(shells)
        primitive_offset = len(primitives)
        element_offset = len(elements)
        current_element = None
        for atomic_number, angular, shell_primitives in rows:
            if atomic_number != current_element:
                if current_element is not None:
                    element_start = elements[-1][1]
                    elements[-1] = (
                        current_element,
                        element_start,
                        len(shells) - shell_offset - element_start,
                    )
                current_element = atomic_number
                elements.append((atomic_number, len(shells) - shell_offset, 0))
            shells.append(
                (angular, len(primitives) - primitive_offset, len(shell_primitives))
            )
            primitives.extend(shell_primitives)
        element_start = elements[-1][1]
        elements[-1] = (
            current_element,
            element_start,
            len(shells) - shell_offset - element_start,
        )
        bases.append(
            (
                name,
                element_offset,
                len(elements) - element_offset,
                shell_offset,
                len(shells) - shell_offset,
                primitive_offset,
                len(primitives) - primitive_offset,
            )
        )

    lines = [
        "// Generated by tools/generate_cli_basis_pack.py from data/basis_pack.json.",
        "// Shared SDK/CLI templates; installed execution reads no JSON and imports no Python.",
        "#ifndef GENERATIVEQC_NATIVE_BASIS_PACK_HPP",
        "#define GENERATIVEQC_NATIVE_BASIS_PACK_HPP",
        "",
        "#include <array>",
        "#include <cstdint>",
        "#include <string_view>",
        '#include "generativeqc/generativeqc.h"',
        "",
        "namespace generativeqc::molecule::basis_generated {",
        "",
        f'inline constexpr char kSourceSha256[] = "{source_sha256}";',
        "",
        "struct BasisRow {",
        "  std::string_view name;",
        "  std::uint32_t element_offset, element_count;",
        "  std::uint32_t shell_offset, shell_count;",
        "  std::uint32_t primitive_offset, primitive_count;",
        "  std::string_view cartesian_record, spherical_record;",
        "};",
        "",
        f"inline constexpr std::array<double, {len(primitives)}> kExponents{{{{",
    ]
    lines.extend(f"    {exponent}," for exponent, coefficient in primitives)
    lines.extend(
        [
            "}};",
            "",
            f"inline constexpr std::array<double, {len(primitives)}> kCoefficients{{{{",
        ]
    )
    lines.extend(f"    {coefficient}," for exponent, coefficient in primitives)
    lines.extend(
        [
            "}};",
            "",
            f"inline constexpr std::array<generativeqc_basis_shell_template_v1, {len(shells)}> kShells{{{{",
        ]
    )
    lines.extend(
        f"    {{{angular}u, {offset}u, {count}u, {offset}u, 1u}},"
        for angular, offset, count in shells
    )
    lines.extend(
        [
            "}};",
            "",
            f"inline constexpr std::array<generativeqc_basis_element_template_v1, {len(elements)}> kElements{{{{",
        ]
    )
    lines.extend(
        f"    {{{atomic_number}, 0, {offset}u, {count}u, 0, 0}},"
        for atomic_number, offset, count in elements
    )
    lines.extend(["}};", ""])
    source_bases = source_payload["bases"]
    for index, (name, _) in enumerate(pack):
        source_basis = source_bases[name]
        for representation, suffix in (
            ("cartesian", "Cartesian"),
            ("spherical", "Spherical"),
        ):
            record = basis_record_json(
                name,
                source_basis,
                representation,
                str(source_payload["source"]),
                source_sha256,
            )
            chunks = [
                record[start : start + 100] for start in range(0, len(record), 100)
            ]
            lines.append(f"inline constexpr char kBasisRecord{index}{suffix}[] =")
            lines.extend(
                f"    {json.dumps(chunk, ensure_ascii=True)}" for chunk in chunks
            )
            lines[-1] += ";"
            lines.append("")
    lines.append(f"inline constexpr std::array<BasisRow, {len(bases)}> kBases{{{{")
    for index, (
        name,
        element_offset,
        element_count,
        shell_offset,
        shell_count,
        primitive_offset,
        primitive_count,
    ) in enumerate(bases):
        lines.append(
            f'    {{"{name}", {element_offset}u, {element_count}u, {shell_offset}u, '
            f"{shell_count}u, {primitive_offset}u, {primitive_count}u, "
            f"std::string_view{{kBasisRecord{index}Cartesian, "
            f"sizeof(kBasisRecord{index}Cartesian) - 1}}, "
            f"std::string_view{{kBasisRecord{index}Spherical, "
            f"sizeof(kBasisRecord{index}Spherical) - 1}}}},"
        )
    # Alias indices point to the same canonical rows as their native records.
    indices = {name: index for index, (name, _) in enumerate(pack)}
    aliases = source_payload.get("aliases", {})
    if not isinstance(aliases, dict):
        raise TypeError("basis aliases must be a mapping")
    lines.extend(
        [
            "}};",
            "",
            "struct AliasRow { std::string_view name; std::uint32_t basis_index; };",
            f"inline constexpr std::array<AliasRow, {len(aliases)}> kAliases{{{{",
        ]
    )
    for alias, target in sorted(aliases.items()):
        if (
            not re.fullmatch(r"[a-z0-9,*()+/-]+", alias)
            or alias in indices
            or target not in indices
        ):
            raise ValueError(f"invalid basis alias: {alias!r} -> {target!r}")
        lines.append(f'    {{"{alias}", {indices[target]}u}},')
    lines.extend(
        [
            "}};",
            "",
            "}  // namespace generativeqc::molecule::basis_generated",
            "",
            "#endif",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload, pack = load_pack(args.input)
    source_sha256 = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    text = emit(pack, source_sha256, payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text(encoding="utf-8") != text:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
