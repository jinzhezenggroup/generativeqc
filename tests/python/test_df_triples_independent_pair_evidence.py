"""Audit canonical independent-pair sources and every retained observation offline."""

import base64
import gzip
import hashlib
import json
import lzma
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.generativeqc_validation.publication import validate_publication
from tools.generativeqc_validation.record import load_json, load_publication_record

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "benchmarks/results/df-triples-independent-pair-20261011"


@pytest.fixture(scope="module")
def retained() -> tuple[dict, dict[str, bytes]]:
    """Recover exact receipt bytes; neither GPU nor historical endpoint runs."""
    manifest = json.loads((BUNDLE / "publication.json").read_text())
    files = {
        row["path"]: (BUNDLE / row["path"]).read_bytes() for row in manifest["files"]
    }
    validate_publication(manifest, files)
    assert manifest["decision"]["scope"] == "numerical"
    decoded = json.loads(lzma.decompress(files["raw-receipts.json.xz"]))
    restored = {}
    for name, receipt in decoded.items():
        raw = (
            base64.b64decode(receipt["data"])
            if receipt["encoding"] == "base64"
            else receipt["data"].encode()
        )
        assert len(raw) == receipt["bytes"]
        assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
        restored[name] = raw
    assert len(restored) == 91
    return load_publication_record(BUNDLE), restored


def _apply_reviewed_force_owner(source: Path, executable: str) -> str:
    """Replay later reviewed owners; keep all historical measured identities."""
    relative = "src/cc/df_triples_cuda.cu"
    bundle = ROOT / "benchmarks/results/df-triples-force-distinct-moments-20261012"
    force = load_publication_record(bundle)
    reconstruction = force["source_reconstruction"]
    assert reconstruction["baseline"] == "34dd51ed3ebc5b03b17f095de2cd7b39903923c8"
    receipts = json.loads(
        lzma.decompress((bundle / "raw-receipts.json.xz").read_bytes())
    )
    baseline = receipts["baseline-source/" + relative]
    assert baseline["encoding"] == "utf-8"
    measured = baseline["data"].encode()
    assert len(measured) == baseline["bytes"]
    assert hashlib.sha256(measured).hexdigest() == baseline["sha256"]
    destination = source / relative
    assert destination.read_bytes() == measured
    patches = [
        "diff --git " + part
        for part in gzip.decompress((bundle / reconstruction["patch"]).read_bytes())
        .decode()
        .split("diff --git ")[1:]
        if part.startswith(f"a/{relative} b/{relative}\n")
    ]
    assert len(patches) == 1
    patch = patches[0].encode()
    assert len(patch) == 2878
    assert hashlib.sha256(patch).hexdigest() == (
        "bafd1ceda4ce1086580336dc53f0e3756eb95d7b6a391f37bc87deebbe4ab99f"
    )
    for options in (["--check"], []):
        subprocess.run(
            [
                executable,
                "-c",
                "core.autocrlf=false",
                "apply",
                *options,
                "--whitespace=error-all",
            ],
            input=patch,
            cwd=source,
            check=True,
            capture_output=True,
        )
    current = destination.read_bytes()
    digest = hashlib.sha256(current).hexdigest()
    assert digest == reconstruction["compiled_sources"][relative]

    # #2359 adds admission/preparation fallback, then 207dd34d repairs CUDA
    # last-error recovery. Replay the exact reviewed owner delta after #2303.
    # The fixture is the --full-index --unified=1 diff, for offline git apply.
    # Source endpoints: f2cf62d9b5bee139b3d8815ba78272f9770aa3c2 ->
    # e72097ae92cdde2f7181d4fa0bd6fa8856408e57, src/cc/df_triples_cuda.cu only.
    # These later bytes are not measured by the independent-pair receipts.
    response_patch = (
        ROOT / "tests/data/df-triples-response-defaults-reviewed.patch"
    ).read_bytes()
    assert len(response_patch) == 2363
    assert hashlib.sha256(response_patch).hexdigest() == (
        "2ec42e92aaa563e19ba3007f22bd8acc01c30ef164f9a3b8965e3301ec6f8907"
    )
    for options in (["--check"], []):
        subprocess.run(
            [
                executable,
                "-c",
                "core.autocrlf=false",
                "apply",
                *options,
                "--whitespace=error-all",
            ],
            input=response_patch,
            cwd=source,
            check=True,
            capture_output=True,
        )
    current = destination.read_bytes()
    # This is the historical e72097ae owner, not a claim that later live
    # instrumentation or performance was measured by these receipts.
    assert hashlib.sha256(current).hexdigest() == (
        "c2a2e1878e4986853d6e8f0857609208b0b3c7bb9a9007b6871b9f4225a51b71"
    )
    return hashlib.sha256(current).hexdigest()


@pytest.fixture(scope="module")
def repaired_source_hashes(
    retained: tuple, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, str]:
    """Reconstruct reviewed later deltas without changing measured GPU identities."""
    executable = shutil.which("git")
    if not executable:
        pytest.skip("Git patch application is required for source reconstruction")
    evidence, restored = retained
    metadata = json.loads(
        (BUNDLE / "post-qualification-allocation-repair.json").read_text()
    )
    assert metadata["schema"] == "generativeqc.post-qualification-source-repair.v1"
    assert (
        metadata["pre_repair_submission_commit"]
        == "be4a7ab285cddccb237e4f663bac424f5205ec0b"
    )
    assert metadata["validation"]["new_gpu_run"] is False
    patch = BUNDLE / metadata["patch"]["path"]
    assert patch.name == "post-qualification-allocation-repair.patch"
    assert len(patch.read_bytes()) == metadata["patch"]["bytes"]
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == metadata["patch"]["sha256"]
    assert (
        metadata["patch"]["sha256"]
        == "7ed684d76765230bc46024c2dd1b1c819adaf4e878aec1342799ff7c15fce59f"
    )
    expected_receipts = {
        "src/cc/df_triples_cuda.cu": "remote/source/src/cc/df_triples_cuda.cu",
        "tests/python/test_df_triples_independent_pair.py": "reviewed-tests/tests/python/test_df_triples_independent_pair.py",
    }
    assert set(metadata["files"]) == set(expected_receipts)
    source = tmp_path_factory.mktemp("allocation-repair")
    subprocess.run([executable, "init", str(source)], check=True, capture_output=True)
    for relative, receipt in expected_receipts.items():
        row = metadata["files"][relative]
        assert row["receipt"] == receipt
        measured = restored[receipt]
        assert hashlib.sha256(measured).hexdigest() == row["measured_sha256"]
        assert (
            row["measured_sha256"]
            == evidence["qualification"]["host"]["source_sha256"][relative]
        )
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(measured)
    for options in (["--check"], []):
        subprocess.run(
            [
                executable,
                "-c",
                "core.autocrlf=false",
                "apply",
                *options,
                "--whitespace=error-all",
                str(patch),
            ],
            cwd=source,
            check=True,
            capture_output=True,
            text=True,
        )
    result = {}
    for relative, row in metadata["files"].items():
        repaired = (source / relative).read_bytes()
        assert hashlib.sha256(repaired).hexdigest() == row["repaired_sha256"]
        result[relative] = row["repaired_sha256"]

    # The old allocation-repaired owner is the exact measured baseline for
    # #2303. Replay its separately qualified forward-copy delta and the later
    # reviewed defaults repair; never relabel the independent-pair GPU receipts.
    result["src/cc/df_triples_cuda.cu"] = _apply_reviewed_force_owner(
        source, executable
    )

    # The independent-pair receipt predates #2269's cross-size CLI plumbing.
    # Reconstruct that exact later delta from its separately retained source
    # patch. This binds current bytes; it does not requalify them using the old
    # independent-pair GPU/library hashes or transfer its prototype timing.
    generator = "tools/generate_df_occupied_triples.py"
    measured = restored["remote/source/" + generator]
    assert (
        hashlib.sha256(measured).hexdigest()
        == evidence["qualification"]["build"]["source_sha256"]["source/" + generator]
    )
    arena = load_json(
        ROOT / "benchmarks/results/native-memory-arena-20261011/evidence.json.xz"
    )
    assert arena["base_commit"] == "a70ebfc61644910a35916790febd51aaaffc293e"
    generator_patches = [
        "diff --git " + part
        for part in arena["source_patch"].split("diff --git ")[1:]
        if part.startswith(f"a/{generator} b/{generator}\n")
    ]
    assert len(generator_patches) == 1
    generator_patch = generator_patches[0].encode()
    assert len(generator_patch) == 1760
    assert hashlib.sha256(generator_patch).hexdigest() == (
        "f13cbd5d11cfe97e925aa0dbfeaaf45968b1238e3ae99e097013c013ba0f49fe"
    )
    destination = source / generator
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(measured)
    for options in (["--check"], []):
        subprocess.run(
            [executable, "apply", *options, "--whitespace=error-all"],
            input=generator_patch,
            cwd=source,
            check=True,
            capture_output=True,
        )
    current = destination.read_bytes()
    # This is the historical #2269 generator delta, not a live-source fingerprint
    # requirement on later compiler refactors of tools/generate_df_occupied_triples.py.
    digest = hashlib.sha256(current).hexdigest()
    assert digest == "c00b7eaabf29c940cee8a210c320d5c8be60a288e8b26bd5ead565665d42f1d0"
    result[generator] = digest
    return result


@pytest.mark.archive_replay
def test_publication_binds_measured_sources_and_reviewed_deltas_not_prototype_timing(
    retained: tuple,
    repaired_source_hashes: dict[str, str],
) -> None:
    evidence, restored = retained
    assert (
        evidence["performance"]["status"]
        == evidence["stages"]["production"]["status"]
        == "not-run"
    )
    settings = evidence["settings"]
    assert (
        settings["no_samples_pooled"] and not settings["prototype_timing_transferred"]
    )
    assert settings["actual_w_bits"] == [64, 64, 64]
    assert (
        settings["original_typed_descriptors"]
        and settings["finite_audit_values_unchanged"]
    )
    assert (
        settings["original_canonical_energy_addresses"]
        and settings["six_entry_fallback_groups"]
    )
    assert (
        settings["pointer_table_bytes"] == 48
        and settings["aligned_arena_delta_bytes"] == 256
    )
    build = evidence["qualification"]["build"]
    assert (
        build["candidate_sha256"]
        == "b48c6b1a49884b6877692cae95546a754a5ae767935de0f3dfa92781a110eb0e"
    )
    parent = load_publication_record(
        ROOT / "benchmarks/results/df-triples-panel-traversal-20261011"
    )
    assert (
        build["baseline_sha256"] == parent["qualification"]["build"]["candidate_sha256"]
    )
    assert build["recompiled_targets"] == 2 and build["borrowed_objects_unchanged"]
    assert not build["latest_master_full_reference_qualified"]
    for name, expected in build["source_sha256"].items():
        assert hashlib.sha256(restored["remote/" + name]).hexdigest() == expected
    for name, row in build["generated_sha256"].items():
        assert (
            hashlib.sha256(restored["remote/generated/" + name]).hexdigest()
            == row["sha256"]
        )
    for name in (
        "generated_df_occupied_triples_cuda.cuh",
        "generated_df_occupied_triples_cuda.cu",
    ):
        assert build["generated_sha256"][name]["unchanged_from_qualified"]
        assert (
            build["generated_sha256"][name]["sha256"]
            == parent["qualification"]["build"]["unchanged_generated_sha256"][name]
        )
    assert restored["remote/job-status.txt"].strip() == b"exit:1"
    assert restored["remote/followup-status.txt"].strip() == b"exit:0"
    assert (
        b'has no member "release"'
        in restored["remote/objects/pair-compile-initial.log"]
    )
    assert (
        b"provider.release();"
        in restored["initial/source/tests/native/test_native_contraction_pair_cuda.cu"]
    )
    # The reconstruction fixture verifies every retained reviewed delta; the
    # dirty-patch test below verifies exact measured source hashes. Neither
    # historical proof is a fingerprint requirement on today's live owner.
    assert repaired_source_hashes["src/cc/df_triples_cuda.cu"] == (
        "c2a2e1878e4986853d6e8f0857609208b0b3c7bb9a9007b6871b9f4225a51b71"
    )

    host = evidence["qualification"]["host"]
    assert host["test_cases"] == 11 and host["exit_code"] == 0
    assert host["actual_grouping_domains"] == 256
    assert host["actual_optional_allocation_domains"] == 8
    assert (
        hashlib.sha256(restored["local/host-gates.log"]).hexdigest()
        == host["output_sha256"]
    )
    for name, expected in host["source_sha256"].items():
        receipt = (
            "reviewed-tests/" + name
            if name.startswith("tests/")
            else "remote/source/" + name
        )
        assert hashlib.sha256(restored[receipt]).hexdigest() == expected


@pytest.mark.archive_replay
def test_all_api_owner_sanitizer_and_failure_observations_are_retained(
    retained: tuple,
) -> None:
    evidence, restored = retained
    assert (
        b"50 oracle/layout cases and 7 unsupported cases passed"
        in restored["remote/pair-gates.log"]
    )
    observations = evidence["qualification"]["cuda_observations"]
    assert len(observations) == 3
    for index, suite in enumerate(observations):
        assert suite == json.loads(
            restored[f"remote/targeted-observations/{index}/targeted-gpu-summary.json"]
        )
        assert suite["independent_gates_pass"] and len(suite["records"]) == 4
        assert suite["records"][-1]["unpublished_sentinels_preserved"]
        assert suite["records"][2]["paired_groups"] == 0
        for row in suite["records"][:3]:
            assert row["counts"][5] == 3
            assert row["counts"][14] == row["expected_driver_calls"]
            assert row["energy_error"] <= 3e-12
            assert row["counts"][4] <= 96 << 20
            assert row["counts"][2] == row["counts"][3] + (96 << 20) + row["counts"][23]
    for kind in ("pair", "owner"):
        for tool in ("memcheck", "initcheck"):
            assert b"ERROR SUMMARY: 0 errors" in restored[f"remote/{kind}-{tool}.log"]
    assert all(row["passed"] for row in evidence["block_errors"].values())


@pytest.mark.archive_replay
def test_separate_endpoint_retains_original_gates_work_and_energy_bits(
    retained: tuple,
) -> None:
    evidence, _ = retained
    samples = evidence["retained_samples"]["separate_pair"]
    assert [sample["variant"] for sample in samples] == ["serpentine", "base"]
    for sample in samples:
        gates = sample["gates"]
        assert (
            gates["total_energy_error"] <= 1e-8
            and gates["triples_energy_error"] <= 1e-10
        )
        assert max(gates["physical_r1"], gates["physical_r2"]) <= 1e-10
    before, after = samples[1]["record"], samples[0]["record"]
    assert before["total_energy"] == after["total_energy"]
    assert before["triples_energy"] == after["triples_energy"]
    assert before["triples_fp64_gemms"] == 1556 and after["triples_fp64_gemms"] == 908
    assert before["triples_work"] == after["triples_work"] == 2326012282334
    for key, value in before.items():
        if key.startswith("ccsd_") and not key.endswith("_seconds"):
            assert value == after[key]
    summary = evidence["qualification"]["summary"]
    assert summary["wall_speedup"] > 1 and summary["triples_speedup"] > 1
    assert summary["ccsd_capacity_delta"] == 0


@pytest.mark.archive_replay
def test_dirty_patch_restores_exact_measured_scientific_sources(
    retained: tuple, tmp_path: Path
) -> None:
    """Replay the retained patch without needing historical Git objects or a GPU."""
    executable = shutil.which("git")
    if not executable:
        pytest.skip("Git patch application is required for source reconstruction")
    evidence, restored = retained
    reconstruction = evidence["source_reconstruction"]
    original_hashes = reconstruction["patch_base_source_sha256"]
    measured_hashes = reconstruction["current_compiled_sources_exact"]
    assert len(original_hashes) == 3
    source = tmp_path / "patch-base"
    source.mkdir()
    subprocess.run([executable, "init", str(source)], check=True, capture_output=True)
    for relative, expected in original_hashes.items():
        original = restored["patch-base-source/" + relative]
        assert hashlib.sha256(original).hexdigest() == expected
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original)
    patch = tmp_path / "production.patch"
    patch.write_bytes(
        gzip.decompress((BUNDLE / reconstruction["patch_file"]).read_bytes())
    )
    subprocess.run(
        [
            executable,
            "-c",
            "core.autocrlf=false",
            "apply",
            "--check",
            "--whitespace=error-all",
            str(patch),
        ],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            executable,
            "-c",
            "core.autocrlf=false",
            "apply",
            "--whitespace=error-all",
            str(patch),
        ],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    for relative in original_hashes:
        assert (
            hashlib.sha256((source / relative).read_bytes()).hexdigest()
            == measured_hashes[relative]
        )


@pytest.mark.archive_replay
def test_historical_report_compaction_preserves_every_original_byte() -> None:
    """Space for this evidence comes from storage only, not discarded old gates."""
    raw = gzip.decompress(
        (ROOT / "benchmarks/results/local-spaces-182/report.json.gz").read_bytes()
    )
    assert len(raw) == 276817
    assert (
        hashlib.sha256(raw).hexdigest()
        == "3caf68447d26bfa614c9bb43ff123d03f34259285b05955c9025a95d0e16ec7f"
    )


@pytest.mark.archive_replay
@pytest.mark.parametrize(
    "drift",
    (
        "historical-source",
        "reconstructed-source",
        "reviewed-patch",
        "truncated-patch",
        "missing-recovery",
        "missing-retry",
    ),
)
def test_force_owner_reconstruction_rejects_unreviewed_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    executable = shutil.which("git")
    if not executable:
        pytest.skip("Git patch application is required for source reconstruction")
    relative = "src/cc/df_triples_cuda.cu"
    bundle = ROOT / "benchmarks/results/df-triples-force-distinct-moments-20261012"
    receipts = json.loads(
        lzma.decompress((bundle / "raw-receipts.json.xz").read_bytes())
    )
    measured = receipts["baseline-source/" + relative]["data"].encode()
    source = tmp_path / "reconstruction"
    destination = source / relative
    destination.parent.mkdir(parents=True)
    subprocess.run([executable, "init", str(source)], check=True, capture_output=True)
    destination.write_bytes(measured + (b"\n" if drift == "historical-source" else b""))
    if drift != "historical-source":
        root = tmp_path / "current"
        shutil.copytree(bundle, root / bundle.relative_to(ROOT))
        relative_patch = Path("tests/data/df-triples-response-defaults-reviewed.patch")
        response_patch = (ROOT / relative_patch).read_bytes()
        if drift == "reviewed-patch":
            before = b"+      if (pending != cudaSuccess"
            assert response_patch.count(before) == 1
            response_patch = response_patch.replace(
                before, b"+      if (pending == cudaSuccess"
            )
        elif drift == "truncated-patch":
            response_patch = response_patch[:-1]
        fixture = root / relative_patch
        fixture.parent.mkdir(parents=True)
        fixture.write_bytes(response_patch)
        monkeypatch.setitem(globals(), "ROOT", root)
        real_run = subprocess.run

        def apply_then_inject(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            result = real_run(command, **kwargs)
            if kwargs.get("input") == response_patch and "--check" not in command:
                contents = destination.read_bytes()
                if drift == "reconstructed-source":
                    contents += b"\n"
                elif drift == "missing-recovery":
                    before = b"const auto pending = cudaGetLastError();"
                    assert contents.count(before) == 1
                    contents = contents.replace(
                        before, b"const auto pending = cudaSuccess;"
                    )
                elif drift == "missing-retry":
                    before = b"      context_owner = prepare_context();"
                    assert contents.count(before) == 2
                    prefix, suffix = contents.rsplit(before, 1)
                    contents = prefix + suffix
                destination.write_bytes(contents)
            return result

        monkeypatch.setattr(subprocess, "run", apply_then_inject)
    with pytest.raises(AssertionError):
        _apply_reviewed_force_owner(source, executable)
