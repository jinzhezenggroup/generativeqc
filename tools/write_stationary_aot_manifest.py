"""Write the installed identity record for one stationary CUDA AOT artifact."""

from __future__ import annotations

import argparse
import json
import re
import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

import generativeqc_compiler  # noqa: F401
from generative_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.integral.first_derivative_native import (
    emit_first_derivative_cuda,
)
from generativeqc_compiler.integral.first_derivative_schedule import (
    CUDA_REQUESTS_PER_UNIT,
    derivative_cuda_sources,
)
from generativeqc_compiler.method.stationary_cuda import (
    AVAILABLE_STATIONARY_AOT_PROFILE_NAMES,
    QUALIFIED_SPD_AOT_SHARD_WIDTH,
    QUALIFIED_SPD_AOT_SHARDS,
    QUALIFIED_SPD_COMPONENTS,
    STATIONARY_AOT_BUNDLE_SCHEMA,
    _legacy_profile,
    _profile_stem,
    _qualified_aot_profile,
    emit_stationary_bundled_wrapper_cuda,
    emit_stationary_component_aot_wrapper_cuda,
    emit_stationary_profile_aot_wrapper_cuda,
    emit_stationary_profile_component_aot_wrapper_cuda,
    qualified_sp_requests,
    stationary_aot_contract_identity,
    stationary_aot_manifest_integrity,
    stationary_aot_plan_identity,
    stationary_aot_profile_contract_identity,
    stationary_aot_profile_plan_identity,
    stationary_aot_profile_weight_programs,
    stationary_aot_symbol_prefix,
)

from tools.write_stationary_aot_reference import REFERENCE_SCHEMA


def _code_objects(values: list[str]) -> list[dict[str, str]]:
    result = set()
    for value in values:
        number = value.removesuffix("-real").removesuffix("-virtual")
        if not number.isdigit():
            raise ValueError(f"invalid stationary CUDA architecture: {value}")
        kinds = (
            ("cubin",)
            if value.endswith("-real")
            else ("ptx",)
            if value.endswith("-virtual")
            else ("cubin", "ptx")
        )
        result.update((f"sm_{number}", kind) for kind in kinds)
    return [
        {"architecture": architecture, "kind": kind}
        for architecture, kind in sorted(result)
    ]


def _expected_primitive_hashes(reference: Path, domain: str) -> tuple[str, ...]:
    """Read a complete build-local independent reference, rejecting partial data."""
    if domain not in ("sp", "spd"):
        raise ValueError("unsupported stationary component domain")
    payload = json.loads(reference.read_text())
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema", "sp", "spd"}
        or payload["schema"] != REFERENCE_SCHEMA
    ):
        raise ValueError("invalid stationary AOT independent primitive reference")
    for name, expected_count in (("sp", 1), ("spd", QUALIFIED_SPD_AOT_SHARDS)):
        values = payload[name]
        if (
            not isinstance(values, list)
            or len(values) != expected_count
            or any(
                not isinstance(value, str)
                or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in values
            )
        ):
            raise ValueError("incomplete stationary AOT primitive reference")
    return tuple(payload[domain])


def _expected_component_sources(
    functional: int | None,
    *,
    spin: str | None,
    profile: str | None,
    iterations: int,
    reference: Path | None = None,
) -> tuple[str, tuple[str, ...]]:
    if reference is None:
        units = derivative_cuda_sources(QUALIFIED_SPD_COMPONENTS)
        if (
            CUDA_REQUESTS_PER_UNIT != QUALIFIED_SPD_AOT_SHARD_WIDTH
            or len(units) != QUALIFIED_SPD_AOT_SHARDS
        ):
            raise RuntimeError("stationary s/p/d AOT shard contract drift")
        primitive_hashes = tuple(canonical_hash(source) for _, source in units)
    else:
        primitive_hashes = _expected_primitive_hashes(reference, "spd")
    wrapper = (
        emit_stationary_profile_component_aot_wrapper_cuda(
            profile, iterations=iterations
        )
        if profile is not None
        else emit_stationary_component_aot_wrapper_cuda(
            typing.cast("int", functional),
            spin=typing.cast("str", spin),
            iterations=iterations,
        )
    )
    return wrapper, primitive_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--expected-primitives",
        type=Path,
        help="Independent build-local primitive hashes; not a persistent source cache",
    )
    parser.add_argument("--primitive-source", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--functional", type=int, choices=(0, 1, 2))
    parser.add_argument("--spin", choices=("unpolarized", "polarized"))
    parser.add_argument("--profile", choices=AVAILABLE_STATIONARY_AOT_PROFILE_NAMES)
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--component-domain", choices=("sp", "spd"), default="sp")
    parser.add_argument("--architecture", action="append", default=[])
    parser.add_argument("--compile-architecture", action="append", default=[])
    args = parser.parse_args()
    if args.bundle and (args.profile is None or not args.primitive_source):
        parser.error(
            "bundle manifests require a named profile and its primitive sources"
        )
    if args.profile is None:
        if args.functional is None or args.spin is None:
            parser.error("--profile or --functional/--spin is required")
        functional = args.functional
        spin = args.spin
        profile = None
    else:
        if args.functional is not None or args.spin is not None:
            parser.error("--profile cannot be combined with --functional/--spin")
        selected = _qualified_aot_profile(args.profile)
        functional = selected.functional
        spin = selected.spin
        profile = args.profile
    code_objects = _code_objects(args.compile_architecture)
    architectures = sorted({item["architecture"] for item in code_objects})
    if not architectures or architectures != sorted(set(args.architecture)):
        raise ValueError("stationary AOT target/code-object architecture mismatch")

    component_domain = None
    source_identity = canonical_hash(args.source.read_text())
    schema = "generativeqc.stationary-cuda-aot.v2"
    component_payload: dict[str, object] = {}
    if args.component_domain == "spd":
        if len(args.primitive_source) != QUALIFIED_SPD_AOT_SHARDS:
            raise ValueError(
                "stationary s/p/d AOT manifest requires the complete primitive shard set"
            )
        component_domain = QUALIFIED_SPD_COMPONENTS
        actual_identity = canonical_hash(
            {
                "wrapper": canonical_hash(args.source.read_text()),
                "primitives": tuple(
                    canonical_hash(path.read_text()) for path in args.primitive_source
                ),
            }
        )
        expected_wrapper, expected_primitives = _expected_component_sources(
            functional,
            spin=spin,
            profile=profile,
            iterations=args.iterations,
            reference=args.expected_primitives,
        )
        if args.bundle:
            expected_wrapper = emit_stationary_bundled_wrapper_cuda(
                profile, component=True, iterations=args.iterations
            )
        source_identity = canonical_hash(
            {
                "wrapper": canonical_hash(expected_wrapper),
                "primitives": expected_primitives,
            }
        )
        if actual_identity != source_identity:
            raise ValueError("stationary s/p/d generated source identity mismatch")
        schema = "generativeqc.stationary-cuda-aot.v3"
        component_payload = {
            "component_domain": list(component_domain),
            "primitive_shard_width": QUALIFIED_SPD_AOT_SHARD_WIDTH,
            "primitive_shards": QUALIFIED_SPD_AOT_SHARDS,
            "primitive_source_sha256": [
                file_hash(path) for path in args.primitive_source
            ],
        }
    elif args.primitive_source:
        if len(args.primitive_source) != 1 or profile is None:
            raise ValueError(
                "shared s/p AOT requires one primitive source and --profile"
            )
        # Verify both halves at build time; runtime loading must never regenerate
        # primitives or XC/AD just to validate a packaged binary.
        actual = {
            "wrapper": source_identity,
            "primitives": (canonical_hash(args.primitive_source[0].read_text()),),
        }
        expected_primitive = (
            canonical_hash(emit_first_derivative_cuda(qualified_sp_requests()))
            if args.expected_primitives is None
            else _expected_primitive_hashes(args.expected_primitives, "sp")[0]
        )
        expected = {
            "wrapper": canonical_hash(
                emit_stationary_bundled_wrapper_cuda(
                    profile, component=False, iterations=args.iterations
                )
                if args.bundle
                else emit_stationary_profile_aot_wrapper_cuda(
                    profile, iterations=args.iterations
                )
            ),
            "primitives": (expected_primitive,),
        }
        source_identity = canonical_hash(expected)
        if canonical_hash(actual) != source_identity:
            raise ValueError("stationary s/p generated source identity mismatch")
        component_payload = {
            "primitive_source_sha256": [file_hash(args.primitive_source[0])],
        }

    if args.bundle:
        schema = STATIONARY_AOT_BUNDLE_SCHEMA
        name = f"{profile}_spd" if component_domain is not None else profile
        component_payload["symbol_prefix"] = stationary_aot_symbol_prefix(name)

    payload = {
        "schema": schema,
        "functional": functional,
        "spin": spin,
        **({"profile": profile} if profile is not None else {}),
        "plan_identity": (
            stationary_aot_profile_plan_identity(profile)
            if profile is not None
            else stationary_aot_plan_identity(functional, spin=spin)
        ),
        "partition_iterations": args.iterations,
        "weight_programs": stationary_aot_profile_weight_programs(
            profile
            if profile is not None
            else _profile_stem(_legacy_profile(functional, spin))
        ),
        **component_payload,
        "architectures": architectures,
        "compile_architectures": sorted(set(args.compile_architecture)),
        "code_objects": code_objects,
        "source_identity": source_identity,
        "source_sha256": file_hash(args.source),
        "contract_identity": (
            stationary_aot_profile_contract_identity(
                profile,
                iterations=args.iterations,
                component_domain=component_domain,
            )
            if profile is not None
            else stationary_aot_contract_identity(
                functional,
                spin=spin,
                iterations=args.iterations,
                component_domain=component_domain,
            )
        ),
        "binary_sha256": file_hash(args.library),
        "binary_bytes": args.library.stat().st_size,
        "compile_contract": {
            "fp64": True,
            "fmad": False,
            "relaxed_constexpr": True,
        },
    }
    payload["manifest_integrity_sha256"] = stationary_aot_manifest_integrity(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    if not args.output.exists() or args.output.read_text() != text:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
