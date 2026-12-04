"""Aggregate DFT CUDA force benchmark evidence into one component report.

This tool does not run a scientific endpoint and does not manufacture missing
measurements. It normalizes retained stationary/WB97M-V work records, preserves
their source hashes, and leaves unavailable component timings as JSON null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import typing
from collections.abc import Mapping
from pathlib import Path

from benchmarks._retention import raw_output_path
from benchmarks.dft_force_components import WORK_STAGES, normalize_force_work


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(record: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    keys = (
        "system",
        "method",
        "spin",
        "scenario",
        "repeat",
        "atoms",
        "aos",
        "ao_count",
        "primitive_count",
        "basis",
        "grid",
        "grid_identity",
        "endpoint",
        "selector",
        "mode",
        "density_fitting",
        "method_identity",
        "ks_options_identity",
        "library_sha256",
        "measurement_boundary",
        "scf_replayed",
    )
    return {key: record[key] for key in keys if key in record}


def _stationary_records(
    payload: Mapping[str, typing.Any],
) -> list[dict[str, typing.Any]]:
    rows = payload.get("records")
    if not isinstance(rows, list):
        return []
    result: list[dict[str, typing.Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        status = str(row.get("status", "unknown"))
        if status != "ok":
            result.append(
                {
                    "metadata": _metadata(row),
                    "status": status,
                    "error_type": row.get("error_type"),
                    "error": row.get("error"),
                }
            )
            continue
        component = row.get("component_breakdown")
        if not isinstance(component, Mapping):
            work = row.get("work")
            if not isinstance(work, Mapping):
                result.append(
                    {
                        "metadata": _metadata(row),
                        "status": "missing_component_work",
                    }
                )
                continue
            timeline = row.get("timeline")
            state_export_seconds = None
            if isinstance(timeline, Mapping):
                phases = timeline.get("exclusive_wall_seconds")
                if isinstance(phases, Mapping):
                    value = phases.get("state_export")
                    if value is not None:
                        state_export_seconds = float(value)
            component = normalize_force_work(
                work, state_export_seconds=state_export_seconds
            )
        result.append(
            {
                "metadata": _metadata(row),
                "status": "measured",
                "components": dict(component),
            }
        )
    return result


def _sample_seconds(sample: typing.Any) -> float | None:
    if not isinstance(sample, Mapping) or sample.get("seconds") is None:
        return None
    value = float(sample["seconds"])
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("external comparison duration must be finite and nonnegative")
    return value


def _warm_seconds(payload: Mapping[str, typing.Any], key: str) -> list[float]:
    samples = payload.get(key)
    if not isinstance(samples, list):
        return []
    result = []
    for sample in samples:
        value = _sample_seconds(sample)
        if value is not None:
            result.append(value)
    return result


def _external_comparison(
    payload: Mapping[str, typing.Any],
    *,
    boundary: str,
) -> dict[str, typing.Any]:
    priming = payload.get("priming")
    priming_native = priming.get("native") if isinstance(priming, Mapping) else None
    priming_reference = (
        priming.get("reference") if isinstance(priming, Mapping) else None
    )
    if boundary == "scf_energy_plus_force":
        priming_native = payload.get("native_priming", priming_native)
        priming_reference = payload.get("reference_priming", priming_reference)
    return {
        "schema": "generativeqc.dft-external-comparison.v1",
        "boundary": boundary,
        "native": {
            "prepare_seconds": payload.get("native_prepare_seconds"),
            "cold_seconds": _sample_seconds(payload.get("native_cold")),
            "priming_seconds": _sample_seconds(priming_native),
            "warm_seconds": _warm_seconds(payload, "native_samples"),
        },
        "reference": {
            "prepare_seconds": payload.get("reference_prepare_seconds"),
            "cold_seconds": _sample_seconds(payload.get("reference_cold")),
            "priming_seconds": _sample_seconds(priming_reference),
            "warm_seconds": _warm_seconds(payload, "reference_samples"),
        },
        "branches": payload.get("branches"),
        "accuracy": payload.get("accuracy"),
        "native_unavailable": payload.get("native_unavailable"),
        "native_build": payload.get("native_build"),
        "environment": payload.get("environment"),
        "reference_component_attribution": (
            "whole matched endpoint boundary only; retained GPU4PySCF evidence "
            "does not expose a compatible J/K/XC/VV10 split"
        ),
    }


def _wb97mv_records(
    payload: Mapping[str, typing.Any],
) -> list[dict[str, typing.Any]]:
    metadata = _metadata(payload)
    metadata.setdefault("method", payload.get("method", "WB97M-V/RKS"))
    status = str(payload.get("status", "unknown"))
    comparison = _external_comparison(
        payload,
        boundary="scf_energy_plus_force",
    )
    component = payload.get("native_force_components")
    if not isinstance(component, Mapping):
        work = payload.get("native_force_work")
        if work is None:
            return [
                {
                    "metadata": metadata,
                    "status": status,
                    "error": payload.get("error"),
                    "comparison": comparison,
                }
            ]
        component = normalize_force_work(work)
    normalized_status = (
        "measured" if status in {"measured", "complete", "unknown"} else status
    )
    return [
        {
            "metadata": metadata,
            "status": normalized_status,
            "components": dict(component),
            "comparison": comparison,
        }
    ]


def _readme_endpoint_records(
    payload: Mapping[str, typing.Any],
) -> list[dict[str, typing.Any]]:
    method = str(payload.get("method", ""))
    if not method.endswith(("-rks", "-uks")):
        return []
    metadata = _metadata(payload)
    metadata["mode"] = payload.get("mode")
    status = str(payload.get("status", "unknown"))
    return [
        {
            "metadata": metadata,
            "status": status,
            "error": payload.get("error"),
            "comparison": _external_comparison(payload, boundary="scf_energy"),
        }
    ]


def _matrix_records(
    payload: Mapping[str, typing.Any],
) -> list[dict[str, typing.Any]]:
    rows = payload.get("records")
    if not isinstance(rows, list):
        return []
    result: list[dict[str, typing.Any]] = []
    for case in rows:
        if not isinstance(case, Mapping):
            continue
        base = {
            key: case[key]
            for key in (
                "method",
                "selector",
                "system",
                "atoms",
                "basis",
                "density_fitting",
                "method_identity",
                "ks_options_identity",
                "library_sha256",
            )
            if key in case
        }
        case_status = str(case.get("status", "unknown"))
        if case_status != "measured":
            result.append(
                {
                    "metadata": {**base, "scenario": "case"},
                    "status": case_status,
                    "error_type": case.get("error_type"),
                    "error": case.get("error"),
                }
            )
            continue

        samples: list[Mapping[str, typing.Any]] = []
        for key in ("cold", "priming", "changed_geometry"):
            value = case.get(key)
            if isinstance(value, Mapping):
                samples.append(value)
        warm = case.get("warm")
        if isinstance(warm, list):
            samples.extend(value for value in warm if isinstance(value, Mapping))
        fixed_final_state = case.get("fixed_final_state")
        if isinstance(fixed_final_state, list):
            samples.extend(
                value for value in fixed_final_state if isinstance(value, Mapping)
            )

        for sample in samples:
            metadata = {**base, **_metadata(sample)}
            metadata["scenario"] = sample.get("scenario")
            sample_status = str(sample.get("status", "measured"))
            if sample_status != "measured":
                result.append(
                    {
                        "metadata": metadata,
                        "status": sample_status,
                        "error_type": sample.get("error_type"),
                        "error": sample.get("error"),
                    }
                )
                continue
            components = sample.get("force_components")
            if isinstance(components, Mapping):
                result.append(
                    {
                        "metadata": metadata,
                        "status": "measured",
                        "components": dict(components),
                    }
                )
                continue
            force_status = sample.get("force_status")
            if force_status not in (None, "ok"):
                result.append(
                    {
                        "metadata": metadata,
                        "status": force_status,
                        "error": sample.get("force_error"),
                    }
                )

        scf_profile = case.get("scf_profile")
        if isinstance(scf_profile, Mapping):
            profile_status = str(scf_profile.get("status", "unknown"))
        else:
            profile_status = "missing"
        profile_metadata = {
            **base,
            "scenario": "diagnostic_scf_profile",
        }
        if isinstance(scf_profile, Mapping):
            for key in ("measurement_boundary", "fixed_density", "iterations"):
                if key in scf_profile:
                    profile_metadata[key] = scf_profile[key]

        if isinstance(scf_profile, Mapping):
            if profile_status == "measured" and isinstance(
                scf_profile.get("profile"), Mapping
            ):
                result.append(
                    {
                        "metadata": profile_metadata,
                        "status": "measured",
                        "scf_profile": dict(
                            typing.cast(
                                "Mapping[str, typing.Any]", scf_profile["profile"]
                            )
                        ),
                        "trace": scf_profile.get("trace"),
                    }
                )
            else:
                result.append(
                    {
                        "metadata": profile_metadata,
                        "status": profile_status,
                        "error": scf_profile.get("reason"),
                    }
                )

        fixed_density_profile = case.get("fixed_density_scf_profile")
        if isinstance(fixed_density_profile, Mapping):
            row = {
                "metadata": {
                    **base,
                    "scenario": "diagnostic_fixed_density_scf_profile",
                    "measurement_boundary": fixed_density_profile.get(
                        "measurement_boundary"
                    ),
                    "fixed_density": fixed_density_profile.get("fixed_density"),
                    "scf_replayed": fixed_density_profile.get("scf_replayed"),
                },
                "status": str(fixed_density_profile.get("status", "unknown")),
                "expected_components": list(
                    fixed_density_profile.get("expected_components", ())
                ),
                "error": fixed_density_profile.get("reason"),
            }
            profile = fixed_density_profile.get("profile")
            if isinstance(profile, Mapping):
                row["scf_profile"] = dict(profile)
            result.append(row)
    return result


def extract_records(
    payload: Mapping[str, typing.Any],
) -> list[dict[str, typing.Any]]:
    """Extract normalized records from one retained benchmark payload."""

    schema = str(payload.get("schema", ""))
    if schema.startswith("generativeqc.stationary-cuda-force-benchmark."):
        return _stationary_records(payload)
    if schema.startswith("generativeqc.readme-wb97mv."):
        return _wb97mv_records(payload)
    if schema.startswith("generativeqc.readme-endpoint."):
        return _readme_endpoint_records(payload)
    if schema.startswith("generativeqc.dft-force-matrix."):
        return _matrix_records(payload)
    if "component_seconds" in payload or "timeline" in payload:
        return [
            {
                "metadata": _metadata(payload),
                "components": normalize_force_work(payload),
            }
        ]
    raise ValueError(f"unsupported DFT force evidence schema: {schema or '<missing>'}")


def _coverage(records: list[dict[str, typing.Any]]) -> dict[str, typing.Any]:
    component_names: set[str] = set()
    missing_names: set[str] = set()
    routes: set[str] = set()
    scf_profiled: set[str] = set()
    scf_missing: set[str] = set()
    outcomes: dict[str, int] = {}
    external_methods: set[str] = set()
    external_boundaries: set[str] = set()
    external_count = 0
    work_stages: set[str] = set()
    capacity_metrics: set[str] = set()
    fixed_final_state_records = 0
    fixed_density_missing: set[str] = set()
    for row in records:
        status = str(row.get("status", "unknown"))
        outcomes[status] = outcomes.get(status, 0) + 1
        metadata = row.get("metadata")
        scenario = (
            str(metadata.get("scenario", "")) if isinstance(metadata, Mapping) else ""
        )
        if scenario.startswith("fixed_final_state_"):
            fixed_final_state_records += 1
        if scenario == "diagnostic_fixed_density_scf_profile":
            profile = row.get("scf_profile")
            if isinstance(profile, Mapping):
                fixed_density_missing.update(
                    str(name) for name in profile.get("missing_expected_components", ())
                )
            else:
                expected = row.get("expected_components")
                if isinstance(expected, list):
                    fixed_density_missing.update(str(name) for name in expected)
        components = row.get("components")
        if isinstance(components, Mapping):
            routes.add(str(components.get("source_route")))
            work_counts = components.get("work_counts")
            if isinstance(work_counts, Mapping):
                for stage in WORK_STAGES:
                    values = work_counts.get(stage)
                    if isinstance(values, Mapping) and values:
                        work_stages.add(stage)
                capacity = work_counts.get("capacity")
                if isinstance(capacity, Mapping):
                    capacity_metrics.update(str(name) for name in capacity)
            coverage = components.get("coverage")
            if isinstance(coverage, Mapping):
                component_names.update(
                    str(name) for name in coverage.get("wall_seconds", ())
                )
                missing_names.update(
                    str(name) for name in coverage.get("missing_wall_seconds", ())
                )
        scf_profile = row.get("scf_profile")
        if isinstance(scf_profile, Mapping):
            measured = scf_profile.get("profiled_ms")
            if isinstance(measured, Mapping):
                scf_profiled.update(
                    str(name) for name, value in measured.items() if value is not None
                )
            scf_missing.update(
                str(name) for name in scf_profile.get("missing_expected_components", ())
            )
        comparison = row.get("comparison")
        if isinstance(comparison, Mapping):
            external_count += 1
            external_boundaries.add(str(comparison.get("boundary")))
            metadata = row.get("metadata")
            if isinstance(metadata, Mapping) and metadata.get("method") is not None:
                external_methods.add(str(metadata["method"]))
    return {
        "outcomes": dict(sorted(outcomes.items())),
        "source_routes": sorted(routes),
        "wall_components_observed": sorted(component_names),
        "wall_components_missing_in_at_least_one_record": sorted(missing_names),
        "scf_profiled_components_observed": sorted(scf_profiled),
        "scf_expected_components_missing_in_at_least_one_record": sorted(scf_missing),
        "external_comparison_records": external_count,
        "external_comparison_methods": sorted(external_methods),
        "external_comparison_boundaries": sorted(external_boundaries),
        "work_count_stages_observed": sorted(work_stages),
        "work_capacity_metrics_observed": sorted(capacity_metrics),
        "fixed_final_state_records": fixed_final_state_records,
        "fixed_density_scf_expected_components_missing": sorted(fixed_density_missing),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=raw_output_path, required=True)
    args = parser.parse_args()

    records: list[dict[str, typing.Any]] = []
    sources = []
    for path in args.input:
        payload = json.loads(path.read_text())
        if not isinstance(payload, Mapping):
            parser.error(f"input must contain a JSON object: {path}")
        extracted = extract_records(payload)
        records.extend(extracted)
        sources.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "schema": payload.get("schema"),
                "records": len(extracted),
            }
        )
    if not records:
        parser.error("inputs contain no DFT force evidence records")

    report = {
        "schema": "generativeqc.dft-force-component-report.v1",
        "sources": sources,
        "records": records,
        "coverage": _coverage(records),
        "measurement_policy": (
            "clean host-wall timing and profiler/device observations remain separate; "
            "unavailable component measurements are JSON null"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
