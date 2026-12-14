"""DF selection rejects incomplete, incompatible and unsafe evidence."""

import copy
import math
import runpy
import typing
from pathlib import Path

import pytest
from generativeqc_compiler.integral.df_tuning.emission import emit_candidate
from generativeqc_compiler.integral.df_tuning.policy import (
    DfDerivativeTrial,
    enumerate_trials,
    rank_profiles,
    read_profile,
)
from generativeqc_compiler.integral.tuning.process import _runtime_environment


def fixture() -> typing.Any:
    work = {
        "shell_tasks": 20,
        "active_shell_tasks": 20,
        "primitive_products": 60,
        "active_component_products": 60,
    }
    profile = {
        "classes": [
            {
                "angular": [0, 0, 0],
                "signatures": [{"primitives": [1, 1, 3], "work": work}],
            }
        ]
    }
    rows = []
    for name in ("384", "768"):
        for trial in enumerate_trials(((0, 0, 0),)):
            rows.append(
                {
                    "profile": name,
                    "candidate": trial.key,
                    "primitives": [1, 1, 3],
                    "work": dict(work),
                    "eligible": True,
                    "numerical_passed": True,
                    "milliseconds": [1.0 if trial.lowering == "rys" else 2.0] * 5,
                }
            )
    return {"384": copy.deepcopy(profile), "768": copy.deepcopy(profile)}, rows


def rank(profiles: typing.Any, rows: typing.Any) -> typing.Any:
    return rank_profiles(profiles, rows, baselines={"000": "000:polynomial:compact"})


def test_available_trials_and_identity() -> None:
    trials = enumerate_trials()
    assert len(trials) == 42
    assert len({t.key for t in trials}) == len(trials)
    assert {t.angular for t in trials if t.lowering == "rys"} == {
        t.angular for t in trials
    }
    with pytest.raises(ValueError, match="unsupported"):
        DfDerivativeTrial((3, 1, 1), "rys", 2)
    trial = trials[0]
    identity = {
        "generator_sha256": "abc",
        "architecture": "sm_120",
        "toolchain": "nvcc A",
    }
    key = trial.artifact_key(**identity)
    for field in identity:
        assert trial.artifact_key(**(identity | {field: "different"})) != key
    assert trials[1].artifact_key(**identity) != key
    source = emit_candidate(trial)
    assert '"scf/cuda/df_shell_kernel.cuh"' in source
    assert "shell_packet<0,0,0,0,false>" in source
    assert "prepare_geometry" not in source


def test_profiles_remain_separate_and_conflicts_block_combination() -> None:
    profiles, rows = fixture()
    result = rank(profiles, rows)
    assert result["proposed_mapping"] == {"000": "000:rys:compact"}
    assert result["production_promoted"] is False
    for row in rows:
        if row["profile"] == "768" and ":rys:" in row["candidate"]:
            row["milliseconds"] = [3.0] * 5
    result = rank(profiles, rows)
    assert result["proposed_mapping"] == {}
    assert result["conflicts"]["000"] == {
        "384": "000:rys:compact",
        "768": "000:polynomial:compact",
    }


def test_explicit_high_angular_campaign_preserves_both_profiles() -> None:
    """A hot-class campaign must not silently discard classes outside the old seven."""
    profiles, rows = fixture()
    for payload in profiles.values():
        payload["classes"][0]["angular"] = [1, 1, 1]
    for row in rows:
        row["candidate"] = row["candidate"].replace("000:", "111:")
    result = rank_profiles(
        profiles,
        rows,
        baselines={"111": "111:polynomial:compact"},
        angular=((1, 1, 1),),
    )
    assert set(result["profiles"]) == {"384", "768"}
    assert result["proposed_mapping"] == {"111": "111:rys:compact"}
    rows[-1]["work"]["primitive_products"] += 1
    result = rank_profiles(
        profiles,
        rows,
        baselines={"111": "111:polynomial:compact"},
        angular=((1, 1, 1),),
    )
    assert result["profiles"]["768"]["111"]["rejections"][rows[-1]["candidate"]] == [
        "work domain differs"
    ]


@pytest.mark.parametrize(
    "fault", ["missing", "work", "numeric", "compile", "nan", "repeats"]
)
def test_bad_signature_rejects_whole_candidate(fault: typing.Any) -> None:
    profiles, rows = fixture()
    for row in rows[:]:
        if ":rys:" not in row["candidate"]:
            continue
        if fault == "missing":
            rows.remove(row)
        elif fault == "work":
            row["work"]["shell_tasks"] += 1
        elif fault == "numeric":
            row["numerical_passed"] = False
        elif fault == "compile":
            row["eligible"] = False
        elif fault == "nan":
            row["milliseconds"][0] = math.nan
        else:
            row["milliseconds"] = [1.0]
    assert rank(profiles, rows)["proposed_mapping"] == {"000": "000:polynomial:compact"}


def test_missing_baseline_cannot_select_a_winner() -> None:
    profiles, rows = fixture()
    rows = [r for r in rows if r["candidate"] != "000:polynomial:compact"]
    result = rank(profiles, rows)
    assert not result["proposed_mapping"]
    assert result["conflicts"]


def test_profile_frequency_validation_and_duplicate_rows() -> None:
    profiles, rows = fixture()
    with pytest.raises(ValueError, match="duplicate"):
        rank(profiles, rows + [rows[0]])
    profiles["384"]["classes"][0]["signatures"][0]["work"]["primitive_products"] += 1
    with pytest.raises(ValueError, match="primitive work"):
        read_profile(profiles["384"])


def test_runtime_preserves_scheduler_visibility(
    monkeypatch: typing.Any, tmp_path: typing.Any
) -> None:
    for value in ("", "0", "GPU-unique-token"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
        assert (
            _runtime_environment(tmp_path / "bin/nvcc")["CUDA_VISIBLE_DEVICES"] == value
        )


def test_manifests_require_complete_independent_qualification(
    tmp_path: typing.Any,
) -> None:
    """A partial numerical run cannot turn on either automatic production policy."""
    import copy
    import json

    from generativeqc_compiler.integral.df_tuning.manifest import (
        MANIFEST,
        load_manifest,
    )
    from generativeqc_compiler.integral.df_tuning.value_manifest import (
        VALUE_MANIFEST,
        load_value_manifest,
    )

    for source, load in (
        (MANIFEST, load_manifest),
        (VALUE_MANIFEST, load_value_manifest),
    ):
        original = json.loads(source.read_text())
        payload = copy.deepcopy(original)
        profile = payload["architectures"]["sm_120"]
        profile["qualified"] = True
        profile["provenance"] = {"candidate_report": "partial.json"}
        path = tmp_path / "partial.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="provenance|evidence"):
            load(path)


def test_value_manifest_is_target_driven_and_unknown_targets_are_generic(
    tmp_path: typing.Any,
) -> None:
    import json

    from generativeqc_compiler.integral.df_tuning.value_manifest import (
        load_value_manifest,
        resolve_value_profile,
    )
    from generativeqc_compiler.integral.df_value_candidates import VALUE_CLASSES

    kernels = {"".join(map(str, angular)): "generic" for angular in VALUE_CLASSES}
    payload = {
        "schema_version": 2,
        "architectures": {
            "sm_90": {
                "qualified": False,
                "raw_lanes": 1,
                "kernels": kernels,
                "provenance": {"candidate_report": "unit-test.json"},
            }
        },
    }
    path = tmp_path / "value-manifest.json"
    path.write_text(json.dumps(payload))
    loaded = load_value_manifest(path)

    sm90 = resolve_value_profile(loaded, "90")
    assert sm90["raw_lanes"] == 1
    assert set(sm90["kernels"].values()) == {"generic"}

    future = resolve_value_profile(loaded, "sm_130")
    assert future["qualified"] is False
    assert future["raw_lanes"] == 1
    assert set(future["kernels"].values()) == {"generic"}


def campaign_manifest() -> typing.Any:
    """Keep the already-promoted SSS choice in both synthetic comparison arms."""
    baseline = {
        "qualified": True,
        "kernels": [
            {"class": "000", "lowering": "rys", "schedule": "compact"},
            {"class": "001", "lowering": "polynomial", "schedule": "compact"},
        ],
        "provenance": dict.fromkeys(
            [
                "generator_sha256",
                "toolchain",
                "profile_sha256",
                "candidate_report",
                "endpoint_384",
                "endpoint_768",
                "sanitizer",
                "gradient_fixtures",
            ],
            "unit-test fixture",
        ),
    }
    candidate = copy.deepcopy(baseline)
    candidate["qualified"] = False
    candidate["kernels"][1]["lowering"] = "rys"
    candidate["baseline"] = baseline
    return {"schema_version": 1, "architectures": {"sm_120": candidate}}


@pytest.mark.parametrize("promoted", [False, True])
def test_compiled_campaign_selection_preserves_qualified_baseline(
    tmp_path: typing.Any, promoted: typing.Any
) -> None:
    """Promotion removes the comparison arm without changing candidate math."""
    import json
    import shutil
    import subprocess

    from generativeqc_compiler.integral.df_tuning.manifest import emit_policy

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    path = tmp_path / "manifest.json"
    manifest = campaign_manifest()
    if promoted:
        profile = manifest["architectures"]["sm_120"]
        del profile["baseline"]
        profile["qualified"] = True
    path.write_text(json.dumps(manifest))
    source = tmp_path / "policy.cpp"
    source.write_text(
        emit_policy(path)
        + """
using namespace generativeqc::scf::generated_df_shell;
static_assert(DfProductionPolicy<0,0,0>::select(120).rys);
static_assert(DfProductionPolicy<0,0,0>::select(120,true).rys);
static_assert(DfProductionPolicy<0,0,1>::select(120).qualified);
static_assert(DfProductionPolicy<0,0,1>::select(120,true).rys);
static_assert(!DfProductionPolicy<0,0,1>::select(80,true).available);
static_assert(!DfProductionPolicy<1,1,1>::select(120,true).available);
"""
        + f"static_assert(DfProductionPolicy<0,0,1>::select(120).rys == {str(promoted).lower()});\n"
        + f"static_assert(DfProductionPolicy<0,0,1>::select(120,true).qualified == {str(promoted).lower()});\n"
    )
    subprocess.run([compiler, "-std=c++20", "-fsyntax-only", str(source)], check=True)


@pytest.mark.parametrize("qualified", [False, True])
@pytest.mark.parametrize("target_qualified", [False, True])
def test_portable_lowering_is_available_without_target_registration(
    tmp_path: Path, qualified: bool, target_qualified: bool
) -> None:
    """Untuned devices share legal math while exact tuning and legacy keep priority."""
    import json
    import shutil
    import subprocess

    from generativeqc_compiler.integral.df_tuning.manifest import emit_policy

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    payload = campaign_manifest()
    portable = copy.deepcopy(payload["architectures"]["sm_120"]["baseline"])
    portable["qualified"] = qualified
    portable["kernels"][1]["lowering"] = "rys"
    payload["portable"] = portable
    # The exact profile intentionally differs from portable for the same class.
    payload["architectures"]["sm_120"] = {
        **copy.deepcopy(portable),
        "qualified": target_qualified,
        "kernels": [{"class": "000", "lowering": "polynomial", "schedule": "warp"}],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    source = tmp_path / "portable.cpp"
    source.write_text(
        emit_policy(path)
        + """
using namespace generativeqc::scf::generated_df_shell;
constexpr bool portable_targets() {
  for (unsigned target : {60u, 70u, 75u, 80u, 86u, 89u, 90u, 100u, 121u, 150u}) {
    const auto choice = DfProductionPolicy<0,0,0>::select(target);
    if (!choice.available || !choice.rys || choice.variant != 2) return false;
  }
  return true;
}
static_assert(portable_targets());
static_assert(!DfProductionPolicy<0,0,0>::select(0,true).available);
static_assert(!DfProductionPolicy<3,1,1>::select(80,true).available);
static_assert(!DfProductionPolicy<0,0,0>::select(120,true).rys);
static_assert(DfProductionPolicy<0,0,1>::select(120).rys);
"""
        + f"static_assert(DfProductionPolicy<0,0,0>::select(120).variant == {0 if target_qualified else 2});\n"
        + f"static_assert(DfProductionPolicy<0,0,0>::select(80).qualified == {str(qualified).lower()});\n"
    )
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-include",
            "initializer_list",
            "-fsyntax-only",
            str(source),
        ],
        check=True,
    )


@pytest.mark.parametrize("qualified", (False, True))
@pytest.mark.parametrize("target_qualified", (False, True))
def test_cuda_campaign_expectations_preserve_portable_qualification(
    tmp_path: Path, qualified: bool, target_qualified: bool
) -> None:
    """The device-test oracle must not let candidate-only rows shadow portable."""
    import json

    from generativeqc_compiler.integral.df_tuning.manifest import load_manifest

    payload = campaign_manifest()
    portable = copy.deepcopy(payload["architectures"]["sm_120"]["baseline"])
    portable["qualified"] = qualified
    portable["kernels"] = [{"class": "203", "lowering": "rys", "schedule": "compact"}]
    payload["portable"] = portable
    payload["architectures"]["sm_120"] = {
        **copy.deepcopy(portable),
        "qualified": target_qualified,
        "kernels": [{"class": "203", "lowering": "polynomial", "schedule": "warp"}],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    manifest = load_manifest(path)
    choices = runpy.run_path(
        str(Path(__file__).with_name("test_df_derivative_admission_cuda.py"))
    )["_expected_rys_choices"]
    assert choices(manifest, "sm_120", "auto") == {
        "203": qualified and not target_qualified
    }
    assert choices(manifest, "sm_120", "candidate") == {"203": False}
    assert choices(manifest, "sm_90", "auto") == {"203": qualified}


@pytest.mark.parametrize("portable", (False, True))
@pytest.mark.parametrize("promoted", (False, True))
def test_cuda_campaign_expectations_preserve_qualified_baselines(
    portable: bool, promoted: bool
) -> None:
    """Qualified exact baselines still override portable; candidates remain opt-in."""
    manifest = campaign_manifest()
    profile = manifest["architectures"]["sm_120"]
    if portable:
        manifest["portable"] = copy.deepcopy(profile["baseline"])
        manifest["portable"]["kernels"][1]["lowering"] = "rys"
    if promoted:
        del profile["baseline"]
        profile["qualified"] = True
    choices = runpy.run_path(
        str(Path(__file__).with_name("test_df_derivative_admission_cuda.py"))
    )["_expected_rys_choices"]
    assert choices(manifest, "sm_120", "auto") == {"000": True, "001": promoted}
    assert choices(manifest, "sm_120", "candidate") == {"000": True, "001": True}


@pytest.mark.parametrize("fault", ["math", "evidence", "baseline"])
def test_portable_profiles_keep_independent_qualification_gates(
    tmp_path: Path, fault: str
) -> None:
    """A generic target cannot bypass the same math/provenance gates as tuning."""
    import json

    from generativeqc_compiler.integral.df_tuning.manifest import load_manifest

    payload = campaign_manifest()
    payload["portable"] = payload["architectures"].pop("sm_120")
    profile = payload["portable"]
    if fault == "math":
        profile["kernels"][0]["class"] = "311"
    elif fault == "evidence":
        del profile["provenance"]["generator_sha256"]
    else:
        profile["baseline"]["qualified"] = False
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_manifest(path)


@pytest.mark.parametrize(
    "fault", ["baseline", "candidate", "nested", "evidence", "math"]
)
def test_campaign_baseline_requires_qualified_independent_evidence(
    tmp_path: typing.Any, fault: typing.Any
) -> None:
    import json

    from generativeqc_compiler.integral.df_tuning.manifest import load_manifest

    payload = campaign_manifest()
    candidate = payload["architectures"]["sm_120"]
    baseline = candidate["baseline"]
    if fault == "baseline":
        baseline["qualified"] = False
    elif fault == "candidate":
        candidate["qualified"] = True
    elif fault == "nested":
        baseline["baseline"] = copy.deepcopy(baseline)
    elif fault == "evidence":
        del baseline["provenance"]["endpoint_768"]
    else:
        baseline["kernels"][0]["class"] = "311"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_value_identity_and_profile_disagreements() -> None:
    """Class scoring retains both workloads and excludes incomplete/changed work."""
    import copy

    from generativeqc_compiler.integral.df_tuning.values import (
        DfValueTrial,
        enumerate_value_trials,
    )

    from tools.benchmark_df_values import rank_values

    trials = [t for t in enumerate_value_trials() if t.angular == (0, 0, 0)]
    assert len(enumerate_value_trials()) == 90
    with pytest.raises(ValueError):
        DfValueTrial((False, 0, 0), "rys", 4)
    groups = [
        {
            "profile": p,
            "angular": (0, 0, 0),
            "primitives": (1, 1, 1),
            "shell_frequency": 100,
            "sampled_shell_blocks": 8,
            "sampled_components": 8,
            "replicas": 1024,
            "measured_primitive_components": 8192,
        }
        for p in ("384", "768")
    ]
    rows = []
    for i, group in enumerate(groups):
        for t in trials:
            winner = (t.lowering, t.lanes) == (
                ("polynomial", 4) if i == 0 else ("rys", 4)
            )
            rows.append(
                {
                    **group,
                    "group": i,
                    "candidate": t.key,
                    "numerical_passed": True,
                    "milliseconds": [1 if winner else 3] * 5,
                }
            )
    compiled = [{"key": t.key, "eligible": True} for t in trials]
    ranked = rank_values(groups, rows, compiled)
    assert "000" in ranked["conflicts"]
    assert not ranked["production_promoted"]
    altered = copy.deepcopy(rows)
    for row in altered:
        if ":rys:" in row["candidate"]:
            row["measured_primitive_components"] -= 1
    ranked = rank_values(groups, altered, compiled)
    for p in ("384", "768"):
        assert not any(
            ":rys:" in k for k in ranked["profiles"][p]["000"]["estimated_class_ms"]
        )
    baseline = "raw_cartesian:000:generic:lanes1"
    missing = [r for r in rows if r["candidate"] != baseline]
    assert not rank_values(groups, missing, compiled)["proposed_mapping"]


@pytest.mark.parametrize("lanes", [True, 1.0, 4.0])
def test_value_profile_rejects_noninteger_lane_counts(
    tmp_path: Path, lanes: object
) -> None:
    import json

    from generativeqc_compiler.integral.df_tuning.value_manifest import (
        VALUE_MANIFEST,
        load_value_manifest,
    )

    payload = json.loads(VALUE_MANIFEST.read_text())
    payload["architectures"]["sm_120"]["raw_lanes"] = lanes
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schedule"):
        load_value_manifest(path)


def test_df_compile_batch_attaches_static_cost_and_rejects_zero_residency(
    tmp_path: Path,
) -> None:
    from dataclasses import dataclass

    from generativeqc_compiler.common.cuda_target import cuda_target_info
    from generativeqc_compiler.integral.df_tuning.batch import compile_batch
    from generativeqc_compiler.integral.ir import KernelConsumer

    @dataclass(frozen=True)
    class FakeResult:
        returncode: int
        timed_out: bool
        stdout: str
        stderr: str
        duration_seconds: float

    class FakeCompiler:
        target = cuda_target_info("sm_120")

        def compile(self, source: Path, obj: Path, **_kwargs: object) -> FakeResult:
            obj.write_bytes(b"obj")
            if "overreg" in source.name:
                ptx = (
                    "ptxas info    : Function properties for _Zdf_kernel\n"
                    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                    "ptxas info    : Used 260 registers, used 0 barriers, 0 bytes smem\n"
                )
            else:
                ptx = (
                    "ptxas info    : Function properties for _Zdf_kernel\n"
                    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                    "ptxas info    : Used 48 registers, used 0 barriers, 1024 bytes smem\n"
                )
            return FakeResult(0, False, "", ptx, 0.25)

    @dataclass(frozen=True)
    class FakeTrial:
        key: str
        symbol: str
        block_threads: int = 128

        def artifact_key(self, **_kwargs: object) -> str:
            return f"art:{self.key}"

    rows = compile_batch(
        (FakeTrial("ok", "ok_kernel"), FakeTrial("bad", "overreg_kernel")),
        lambda trial: f"// {trial.symbol}\n",
        directory=tmp_path,
        compiler=FakeCompiler(),
        includes=(),
        generator_sha256="0" * 64,
        toolchain="fake-nvcc",
        consumer=KernelConsumer.FOCK,
        kernel_name="_Zdf_kernel",
        jobs=1,
    )
    by_key = {row["key"]: row for row in rows}
    assert by_key["ok"]["eligible"] is True
    assert (
        by_key["ok"]["static_cost"]["schema"]
        == "generativeqc.compiler.cuda-static-cost.v1"
    )
    assert by_key["ok"]["static_cost"]["resident_blocks_per_sm_upper_bound"] > 0
    assert by_key["bad"]["eligible"] is False
    assert by_key["bad"]["static_cost"]["resident_blocks_per_sm_upper_bound"] == 0
    assert (
        "ptxas resources admit zero resident blocks per SM"
        in by_key["bad"]["rejections"]
    )
