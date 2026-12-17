"""Unit tests for .github/scripts/ci_run_ctest_shard.py."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/ci_run_ctest_shard.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_run_ctest_shard", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_partition_is_complete_disjoint_and_balanced() -> None:
    """Every test belongs to exactly one shard and heavy tests spread evenly."""
    mod = _load_module()
    names = [
        *mod.HEAVY_TEST_WEIGHTS_SECONDS.keys(),
        *(f"light_test_{i:03d}" for i in range(165)),
    ]
    buckets = mod.partition_tests(names, 3)

    assert len(buckets) == 3
    flattened = [name for bucket in buckets for name in bucket]
    assert len(flattened) == len(names)
    assert set(flattened) == set(names)

    loads = [
        sum(
            mod.HEAVY_TEST_WEIGHTS_SECONDS.get(name, mod.DEFAULT_TEST_WEIGHT_SECONDS)
            for name in bucket
        )
        for bucket in buckets
    ]
    # All 3 shards should stay within 15% of the ideal mean load.
    mean_load = sum(loads) / len(loads)
    assert max(loads) <= mean_load * 1.15
    assert min(loads) >= mean_load * 0.85
    # Each shard starts with its heaviest test to prevent late serial tails.
    for bucket in buckets:
        first_w = mod.HEAVY_TEST_WEIGHTS_SECONDS.get(
            bucket[0], mod.DEFAULT_TEST_WEIGHT_SECONDS
        )
        last_w = mod.HEAVY_TEST_WEIGHTS_SECONDS.get(
            bucket[-1], mod.DEFAULT_TEST_WEIGHT_SECONDS
        )
        assert first_w >= last_w


def test_exact_regex_matches_only_selected_names() -> None:
    """Regex escaping prevents prefix/substring collisions across CTest names."""
    mod = _load_module()
    regex = re.compile(mod.build_exact_regex(["foo_test", "bar+baz.test"]))
    assert regex.search("foo_test")
    assert regex.search("bar+baz.test")
    assert not regex.search("foo_test_extra")
    assert not regex.search("prefix_foo_test")
    assert not regex.search("bar+bazXtest")


def test_cli_unsharded_and_sharded_invocations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--shards 1 runs plain CTest; --shards 3 queries JSON inventory and filters."""
    mod = _load_module()
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "--show-only=json-v1" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "tests": [
                            {"name": "generativeqc_smooth_dlpno_sparse_scaling_tests"},
                            {"name": "generativeqc_dlpno_ccsd_t_heldout_tests"},
                            {"name": "unit_a"},
                            {"name": "unit_b"},
                        ]
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    assert mod.main(["--test-dir", str(tmp_path), "--shards", "1", "--shard", "1"]) == 0
    assert calls[-1] == [
        "ctest",
        "--test-dir",
        str(tmp_path),
        "--output-on-failure",
        "--parallel",
        "2",
    ]

    assert mod.main(["--test-dir", str(tmp_path), "--shards", "2", "--shard", "1"]) == 0
    assert "--tests-regex" in calls[-1]
    pattern = calls[-1][calls[-1].index("--tests-regex") + 1]
    assert re.search(pattern, "generativeqc_smooth_dlpno_sparse_scaling_tests")
    assert not re.search(pattern, "generativeqc_dlpno_ccsd_t_heldout_tests")
