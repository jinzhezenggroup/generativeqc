"""Prevent new CUDA files and stale semantic anchors from escaping the ledger."""

import copy
import json
import lzma
import typing
from pathlib import Path

import pytest

from tools.compare_cuda_ownership import compare
from tools.report_cuda_ownership import (
    code_lines,
    load_ledger,
    ownership_report,
    validate_baseline,
)


def test_current_report_is_generated_deterministically_from_source_and_ledger() -> None:
    """Keep the current report reproducible without a merge-conflict-prone snapshot."""
    root = Path(__file__).resolve().parents[2]
    ledger = load_ledger(root / "manifests/cuda_ownership")
    first = ownership_report(root, ledger)
    second = ownership_report(root, ledger)
    validate_baseline(first)
    assert first == second
    assert first["schema"] == "generativeqc.cuda-ownership-report.v1"
    assert first["files"]
    assert not (root / "manifests/cuda_ownership_current.json").exists()
    assert not (root / "docs/cuda_ownership_current.json").exists()
    assert not (root / "docs/cuda_ownership.json").exists()
    assert not (root / "docs/cuda_ownership").exists()
    assert any((root / "manifests/cuda_ownership/files").rglob("*.json"))


def test_shared_execution_qualifiers_have_exact_runtime_ownership() -> None:
    """Shared execution annotations must stay explicitly inventoried."""
    root = Path(__file__).resolve().parents[2]
    ledger = load_ledger(root / "manifests/cuda_ownership")
    path = "src/integrals/execution_qualifiers.hpp"
    record = next(row for row in ledger["files"] if row["path"] == path)
    assert record["role"] == record["subsystem"] == "runtime"
    assert record["regions"] == []
    ledger["files"].remove(record)
    with pytest.raises(ValueError, match="unclassified=.*execution_qualifiers"):
        ownership_report(root, ledger)


def test_weighted_dispatch_declarations_have_explicit_runtime_ownership() -> None:
    """The private launch interface stays inventoried without hiding mathematics."""
    root = Path(__file__).resolve().parents[2]
    ledger = load_ledger(root / "manifests/cuda_ownership")
    path = "src/scf/shared_rys_weighted_z.hpp"
    record = next(row for row in ledger["files"] if row["path"] == path)
    assert record["role"] == record["subsystem"] == "runtime"
    assert record["regions"] == []
    ledger["files"].remove(record)
    with pytest.raises(ValueError, match="unclassified=.*shared_rys_weighted_z"):
        ownership_report(root, ledger)


@pytest.mark.parametrize(
    ("filename", "role", "subsystem"),
    [
        ("one_electron_derivatives.cu", "runtime", "one_electron_derivatives"),
        ("one_electron_derivatives_f.cu", "runtime", "one_electron_derivatives"),
        ("one_electron_gradient_launch.cuh", "scientific", "one_electron_derivatives"),
        ("one_electron_value_launch.cuh", "runtime", "one_electron_values"),
        ("one_electron_values_f.cu", "runtime", "one_electron_values"),
    ],
)
def test_angular_module_launches_retain_explicit_semantic_ownership(
    filename: str, role: str, subsystem: str
) -> None:
    """Keep native contraction science visible while inventoring host bridges."""
    root = Path(__file__).resolve().parents[2]
    ledger = load_ledger(root / "manifests/cuda_ownership")
    path = "src/scf/cuda/" + filename
    record = next(row for row in ledger["files"] if row["path"] == path)
    assert record["role"] == role
    assert record["subsystem"] == subsystem
    ledger["files"].remove(record)
    with pytest.raises(ValueError, match="unclassified"):
        ownership_report(root, ledger)


def ledger_for(tmp_path: typing.Any) -> typing.Any:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/sample.cu").write_text(
        "// header\nvoid runtime() {}\n// scientific section\nvoid formula() {}\n"
    )
    return {
        "schema": "generativeqc.cuda-ownership.v1",
        "subsystems": {
            "sample": {
                "evidence": ["src/sample.cu"],
                **{
                    name: "explicit test policy"
                    for name in (
                        "owner",
                        "current_default",
                        "generated_capability",
                        "missing_capability",
                        "retirement_condition",
                        "status",
                    )
                },
            }
        },
        "files": [
            {
                "path": "src/sample.cu",
                "role": "runtime",
                "subsystem": "sample",
                "reason": "allocation/launch owner",
                "regions": [
                    {
                        "start": "void formula()",
                        "role": "scientific",
                        "reason": "mathematical equation",
                    }
                ],
            }
        ],
        "generated_families": [
            {"name": "test", "owner": "src/sample.cu", "outputs": ["generated/*.cuh"]}
        ],
    }


def test_load_ledger_accepts_legacy_monolith(tmp_path: typing.Any) -> None:
    """Keep historical benchmark/reproduction ledgers usable by explicit path."""
    ledger = ledger_for(tmp_path)
    path = tmp_path / "legacy-cuda-ownership.json"
    path.write_text(json.dumps(ledger))
    assert load_ledger(path) == ledger


def test_complete_inventory_and_stale_region_fail_closed(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    report = ownership_report(tmp_path, ledger)
    assert report["maintained_code_lines"]["scientific"] == 1
    assert report["maintained_code_lines"]["runtime"] == 1
    (tmp_path / "src/new.cu").write_text("__global__ void unnoticed() {}\n")
    with pytest.raises(ValueError, match="unclassified"):
        ownership_report(tmp_path, ledger)
    (tmp_path / "src/new.cu").unlink()
    ledger["files"][0]["regions"][0]["start"] = "deleted formula name"
    with pytest.raises(ValueError, match="exactly once"):
        ownership_report(tmp_path, ledger)


def test_oracle_reclassification_cannot_claim_code_deletion(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    before = ownership_report(tmp_path, ledger)
    ledger["files"][0]["regions"][0]["role"] = "oracle"
    after = ownership_report(tmp_path, ledger)
    assert (
        after["all_handwritten_scientific_lines"]
        == before["all_handwritten_scientific_lines"]
    )
    assert after["maintained_code_lines"]["oracle"] == 1


def test_generated_build_output_is_separate_and_not_counted_twice(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    generated = tmp_path / "build/generated"
    generated.mkdir(parents=True)
    (generated / "kernel.cuh").write_text("// generated\nvoid kernel() {}\n")
    ledger["generated_families"][0]["outputs"].append("generated/kernel.cuh")
    report = ownership_report(tmp_path, ledger, tmp_path / "build")
    assert report["maintained_code_lines"]["scientific"] == 1
    assert len(report["generated"][0]["files"]) == 1
    assert report["generated"][0]["files"][0]["code_lines"] == 1
    assert report["generated_bytes"] > 0
    ledger["generated_families"].append(
        {**ledger["generated_families"][0], "name": "collision"}
    )
    with pytest.raises(ValueError, match="multiple families"):
        ownership_report(tmp_path, ledger)
    with pytest.raises(ValueError, match="multiple families"):
        ownership_report(tmp_path, ledger, tmp_path / "build")
    # Also verify colliding glob/literal patterns that differ syntactically
    # still fail closed when materialized under a build tree.
    ledger["generated_families"][-1]["outputs"] = ["generated/*.cuh"]
    ledger["generated_families"][0]["outputs"] = ["generated/kernel.cuh"]
    with pytest.raises(ValueError, match="multiple families"):
        ownership_report(tmp_path, ledger, tmp_path / "build")


def test_stale_generated_owner_and_evidence_paths_are_rejected(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    ledger["generated_families"][0]["owner"] = "missing_generator.py"
    with pytest.raises(ValueError, match="stale owner"):
        ownership_report(tmp_path, ledger)
    ledger["generated_families"][0]["owner"] = "src/sample.cu"
    ledger["subsystems"]["sample"]["evidence"] = ["missing_evidence.json"]
    with pytest.raises(ValueError, match="stale evidence"):
        ownership_report(tmp_path, ledger)


@pytest.mark.parametrize("stale_member", [0, 1])
def test_lossless_evidence_migration_requires_every_ledger_path_update(
    tmp_path: Path, stale_member: int
) -> None:
    """A valid compressed payload cannot excuse a dangling ownership pointer."""
    ledger = ledger_for(tmp_path)
    paths = ["source.json", "validation.json"]
    evidence = ledger["subsystems"]["sample"]["evidence"] = paths.copy()
    original = b'{"samples": [0.12345678901234567, 1e-14]}\n'
    for name in paths:
        (tmp_path / name).write_bytes(original)
    before = ownership_report(tmp_path, ledger)
    for index, name in enumerate(paths):
        packed = lzma.compress(original)
        assert lzma.decompress(packed) == original
        (tmp_path / (name + ".xz")).write_bytes(packed)
        (tmp_path / name).unlink()
        if index != stale_member:
            evidence[index] = name + ".xz"
    with pytest.raises(ValueError, match="subsystem sample has stale evidence paths"):
        ownership_report(tmp_path, ledger)
    evidence[stale_member] += ".xz"
    after = ownership_report(tmp_path, ledger)
    assert after["maintained_code_lines"] == before["maintained_code_lines"]


def test_edited_baseline_aggregate_cannot_claim_retirement(
    tmp_path: typing.Any,
) -> None:
    report = ownership_report(tmp_path, ledger_for(tmp_path))
    validate_baseline(report)
    report["maintained_code_lines"]["scientific"] += 10
    with pytest.raises(ValueError, match="totals differ"):
        validate_baseline(report)


@pytest.mark.parametrize("materialized", [False, True])
def test_generated_byte_aggregate_must_match_retained_files(
    tmp_path: typing.Any, materialized: typing.Any
) -> None:
    ledger = ledger_for(tmp_path)
    build = tmp_path / "build"
    generated = build / "generated"
    generated.mkdir(parents=True)
    (generated / "kernel.cuh").write_bytes(b"void kernel() {}\n")
    report = ownership_report(tmp_path, ledger, build if materialized else None)
    validate_baseline(report)
    # Reject both lost explicit-build bytes and invented unmaterialized bytes.
    report["generated_bytes"] = 0 if materialized else 1
    with pytest.raises(ValueError, match="generated byte total differs"):
        validate_baseline(report)


def test_physical_count_preserves_literals_and_drops_comments() -> None:
    text = '// only comment\nconst char* url = "https://example"; // comment\n/* spanning\ncomment */ int x = 1;\n\n'
    assert code_lines(text) == [False, True, False, True, False]
    assert code_lines("int x = 0xA'B'C; // ignored\n// only comment\n") == [True, False]
    assert code_lines(
        'const char* r = R"tag(// literal\n/* literal */)tag";\n// comment\n'
    ) == [True, True, False]


def test_overlapping_regions_and_new_cuda_header_are_rejected(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    (tmp_path / "src/new.hpp").write_text("__device__ void helper() {}\n")
    with pytest.raises(ValueError, match="unclassified"):
        ownership_report(tmp_path, ledger)
    (tmp_path / "src/new.hpp").unlink()
    ledger["files"][0]["regions"].append(
        {"start": "void runtime()", "role": "oracle", "reason": "overlapping claim"}
    )
    with pytest.raises(ValueError, match="overlapping"):
        ownership_report(tmp_path, ledger)


def test_physical_edits_and_unchanged_reclassification_are_separate(
    tmp_path: typing.Any,
) -> None:
    old_root, new_root = tmp_path / "old", tmp_path / "new"
    old_root.mkdir()
    new_root.mkdir()
    old_ledger = ledger_for(old_root)
    new_ledger = ledger_for(new_root)
    new_ledger["files"][0]["regions"][0]["role"] = "runtime"
    with (new_root / "src/sample.cu").open("a") as stream:
        stream.write("void another_runtime() {}\n")
    result = compare(
        old_root,
        ownership_report(old_root, old_ledger),
        new_root,
        ownership_report(new_root, new_ledger),
    )
    assert result["added"] == {"runtime": 1}
    assert result["removed"] == {}
    assert result["unchanged_lines_reclassified"] == {"scientific -> runtime": 1}
    assert result["net_role_delta"]["runtime"] == 2
    assert result["net_role_delta"]["scientific"] == -1


def test_stale_source_or_inconsistent_totals_cannot_claim_retirement(
    tmp_path: typing.Any,
) -> None:
    ledger = ledger_for(tmp_path)
    report = ownership_report(tmp_path, ledger)
    corrupted = copy.deepcopy(report)
    corrupted["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity mismatch"):
        compare(tmp_path, report, tmp_path, corrupted)
    corrupted = copy.deepcopy(report)
    corrupted["maintained_code_lines"]["scientific"] += 1
    with pytest.raises(ValueError, match="totals differ"):
        compare(tmp_path, report, tmp_path, corrupted)


@pytest.mark.parametrize(
    ("path", "native_anchor"),
    [
        (
            "src/scf/cuda/direct_bounded_dddd.cu",
            "topology.shell_pair_bounds[bra_pair] * topology.shell_pair_bounds[ket_pair]",
        ),
        (
            "src/xtb/native/src/backends/cuda/gfn2_geometry.cu",
            "pair.distance_derivative * values->inverse_distance",
        ),
        (
            "src/xtb/native/src/backends/cuda/gfn2_pairlist.cu",
            "pair.distance_derivative * values->inverse_distance",
        ),
        (
            "src/xtb/native/src/backends/cuda/gfn2_repulsion.cu",
            "first_sqrt_alpha * sqrt(second_element.arep)",
        ),
    ],
)
def test_generated_pair_roots_do_not_retire_native_scientific_composition(
    path: str,
    native_anchor: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    assert native_anchor in (root / path).read_text()
    record = json.loads(
        (root / "manifests/cuda_ownership/files" / (path + ".json")).read_text()
    )
    assert record["role"] == "scientific"
