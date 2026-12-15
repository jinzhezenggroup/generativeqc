"""Tests for persistent atomic ScheduleCache integrated into select_lowering_binding."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.common.lowering_selection import select_lowering_binding
from generativeqc_compiler.common.schedule_cache import (
    ScheduleCache,
    build_schedule_cache_key,
)
from test_joint_lowering import (
    COMPILATION,
    LIBRARY,
    TARGET,
    _cost,
    _offer,
    _request,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_schedule_cache_roundtrip_and_invalidation(tmp_path: Path) -> None:
    cache = ScheduleCache(tmp_path / "sched_cache")
    request = _request()
    strict = _offer(request, cost=_cost(request.precisions[0], kernel=100))
    mixed = _offer(
        request,
        LIBRARY,
        dtype="float32",
        cost=_cost(request.precisions[1], kernel=20, cast=10, audit=5, prepare=100),
    )

    # First call: cold cache -> miss + store
    first = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="nbf=256,naux=1024",
    )
    assert first.cache_hit is False
    assert first.selected.identity == mixed.identity
    assert cache.stats.misses == 1
    assert cache.stats.stores == 1
    assert cache.stats.hits == 0

    # Second call with identical key: cache hit!
    second = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="nbf=256,naux=1024",
    )
    assert second.cache_hit is True
    assert second.selected.identity == first.selected.identity
    assert second.fallbacks == first.fallbacks
    assert second.cache_identity == first.cache_identity
    assert cache.stats.hits == 1

    # Different shape bucket must NOT hit the previous entry!
    other_bucket = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="nbf=512,naux=2048",
    )
    assert other_bucket.cache_hit is False
    assert cache.stats.misses == 2
    assert cache.stats.stores == 2

    # Different replay count changes key and misses cleanly
    replays_1 = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=1,
        schedule_cache=cache,
        shape_bucket="nbf=256,naux=1024",
    )
    assert replays_1.cache_hit is False
    assert replays_1.selected.identity == strict.identity


def test_schedule_cache_fails_closed_on_corrupt_tampered_and_symlink_entries(
    tmp_path: Path,
) -> None:
    cache = ScheduleCache(tmp_path / "sched_cache")
    request = _request()
    strict = _offer(request, cost=_cost(request.precisions[0], kernel=100))
    mixed = _offer(
        request,
        LIBRARY,
        dtype="float32",
        cost=_cost(request.precisions[1], kernel=20, cast=10, audit=5, prepare=100),
    )

    select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="b1",
    )
    key = build_schedule_cache_key(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        shape_bucket="b1",
    )
    entry_path = cache.root / key.digest[:2] / f"{key.digest}.json"
    assert entry_path.is_file()

    # 1) Tamper entry field without updating entry_sha256 -> fail closed -> recompute
    raw = json.loads(entry_path.read_text(encoding="utf-8"))
    raw["selected_candidate_identity"] = "tampered-candidate"
    entry_path.write_text(json.dumps(raw), encoding="utf-8")

    recovered = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="b1",
        record_on_miss=False,
    )
    assert recovered.cache_hit is False
    assert recovered.selected.identity == mixed.identity
    assert cache.stats.rejected_corrupt >= 1

    # 2) Corrupt JSON -> fail closed -> recompute
    entry_path.write_text("{not valid json", encoding="utf-8")
    recovered2 = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        shape_bucket="b1",
        record_on_miss=False,
    )
    assert recovered2.cache_hit is False
    assert cache.stats.rejected_corrupt >= 2

    # 3) Symlink pointing outside cache -> ignored on get, refused on put
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    entry_path.unlink()
    entry_path.symlink_to(outside)
    assert cache.get(key) is None
    with pytest.raises(ValueError, match="symlink"):
        select_lowering_binding(
            request,
            TARGET,
            COMPILATION,
            (strict, mixed),
            expected_replays=50,
            schedule_cache=cache,
            shape_bucket="b1",
            record_on_miss=True,
        )


def test_schedule_cache_preserves_strict_fallback_invariant_on_hit(
    tmp_path: Path,
) -> None:
    cache = ScheduleCache(tmp_path / "sched_cache")
    request = _request()
    strict = _offer(request, cost=_cost(request.precisions[0], kernel=100))
    mixed = _offer(
        request,
        LIBRARY,
        dtype="float32",
        cost=_cost(request.precisions[1], kernel=20, cast=10, audit=5, prepare=100),
    )

    first = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
    )
    assert first.selected.identity == mixed.identity
    assert first.fallbacks == (strict,)

    # If strict candidate becomes unsupported, key changes (different candidate set)
    # and selection MUST fail closed instead of replaying a mixed-only binding!
    broken_strict = replace(
        strict, status="unsupported", reason="disabled", execution=None
    )
    with pytest.raises(
        ValueError, match="complete strict requested-precision candidate"
    ):
        select_lowering_binding(
            request,
            TARGET,
            COMPILATION,
            (broken_strict, mixed),
            expected_replays=50,
            schedule_cache=cache,
        )
