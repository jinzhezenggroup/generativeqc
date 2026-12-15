"""Deterministic, fail-closed persistent schedule cache for lowering bindings.

This module stores verified :class:`~generativeqc_compiler.common.lowering_selection.LoweringBinding`
decisions on disk keyed by semantic IR identity, target capabilities, shape
bucket, provider versions, and precision contract.  It performs **zero** GPU
probing, compilation, or network I/O and obeys all compiler-layer ownership
boundaries:

- Atomic writes (temporary file in the target directory + ``os.replace``) avoid
  torn JSON under concurrent processes.
- Strict fail-closed validation on read: missing files, symlinks, escaping
  paths, corrupt JSON, schema mismatches, key-digest mismatches, or tampered
  integrity hashes all return a clean miss rather than silently admitting a
  stale or unauthorized schedule.
- Cache entries never override admission legality or strict-precision fallback
  guarantees: :func:`~generativeqc_compiler.common.lowering_selection.select_lowering_binding`
  still verifies that the cached candidate is admitted among the current
  request's legal candidates before replaying it.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .provenance import canonical_hash

if TYPE_CHECKING:
    from .lowering_provider import LoweringCandidate, LoweringRequest
    from .specialization import CompilationIdentity, TargetCapabilities

_KEY_SCHEMA = "generativeqc.compiler.schedule-cache-key.v1"
_ENTRY_SCHEMA = "generativeqc.compiler.schedule-cache-entry.v1"
_MAX_ENTRY_BYTES = 128 << 10


def _nonempty_str(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True)
class ScheduleCacheKey:
    """Canonical composite key uniquely identifying a lowering schedule context."""

    scientific_hash: str
    semantic_identity: str
    backend: str
    target_identity: str
    shape_bucket: str
    expected_replays: int
    precision_signature: str
    provider_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _nonempty_str(self.scientific_hash, "scientific_hash")
        _nonempty_str(self.semantic_identity, "semantic_identity")
        _nonempty_str(self.backend, "backend")
        _nonempty_str(self.target_identity, "target_identity")
        _nonempty_str(self.shape_bucket, "shape_bucket")
        _nonempty_str(self.precision_signature, "precision_signature")
        if type(self.expected_replays) is not int or self.expected_replays < 1:
            raise ValueError("expected_replays must be a positive integer")
        pairs = tuple(
            sorted(
                (_nonempty_str(k, "provider"), _nonempty_str(v, "version"))
                for k, v in self.provider_versions
            )
        )
        object.__setattr__(self, "provider_versions", pairs)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": _KEY_SCHEMA,
            "scientific_hash": self.scientific_hash,
            "semantic_identity": self.semantic_identity,
            "backend": self.backend,
            "target_identity": self.target_identity,
            "shape_bucket": self.shape_bucket,
            "expected_replays": self.expected_replays,
            "precision_signature": self.precision_signature,
            "provider_versions": [list(pair) for pair in self.provider_versions],
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_payload())


def build_schedule_cache_key(
    request: LoweringRequest,
    target: TargetCapabilities,
    compilation: CompilationIdentity,
    candidates: Iterable[LoweringCandidate],
    *,
    expected_replays: int = 1,
    shape_bucket: str = "default",
) -> ScheduleCacheKey:
    """Derive a deterministic :class:`ScheduleCacheKey` from typed lowering inputs."""
    target_identity = canonical_hash(asdict(target))
    precision_signature = canonical_hash(
        {
            "dtype": request.dtype,
            "accumulation_dtype": request.accumulation_dtype,
            "input_dtypes": list(request.input_dtypes),
        }
    )
    provider_versions: dict[str, str] = {}
    for candidate in candidates:
        for provider in candidate.providers:
            if provider.version is not None:
                provider_versions[provider.name] = provider.version
    return ScheduleCacheKey(
        scientific_hash=compilation.scientific_hash,
        semantic_identity=request.semantic_identity,
        backend=request.backend,
        target_identity=target_identity,
        shape_bucket=shape_bucket,
        expected_replays=expected_replays,
        precision_signature=precision_signature,
        provider_versions=tuple(sorted(provider_versions.items())),
    )


@dataclass(frozen=True)
class ScheduleCacheEntry:
    """Immutable, integrity-checked cached schedule decision."""

    key_digest: str
    selected_candidate_identity: str
    fallback_identities: tuple[str, ...]
    binding_cache_identity: str
    expected_replays: int
    total_cost_ns: int | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _nonempty_str(self.key_digest, "key_digest")
        _nonempty_str(self.selected_candidate_identity, "selected_candidate_identity")
        _nonempty_str(self.binding_cache_identity, "binding_cache_identity")
        if type(self.expected_replays) is not int or self.expected_replays < 1:
            raise ValueError("expected_replays must be a positive integer")
        if self.total_cost_ns is not None and (
            type(self.total_cost_ns) is not int or self.total_cost_ns < 0
        ):
            raise ValueError("total_cost_ns must be a nonnegative integer or None")
        object.__setattr__(
            self,
            "fallback_identities",
            tuple(_nonempty_str(item, "fallback") for item in self.fallback_identities),
        )
        object.__setattr__(
            self,
            "metadata",
            tuple(
                sorted(
                    (_nonempty_str(k, "meta key"), _nonempty_str(v, "meta value"))
                    for k, v in self.metadata
                )
            ),
        )

    def _body_payload(self) -> dict[str, Any]:
        return {
            "schema": _ENTRY_SCHEMA,
            "key_digest": self.key_digest,
            "selected_candidate_identity": self.selected_candidate_identity,
            "fallback_identities": list(self.fallback_identities),
            "binding_cache_identity": self.binding_cache_identity,
            "expected_replays": self.expected_replays,
            "total_cost_ns": self.total_cost_ns,
            "metadata": [list(pair) for pair in self.metadata],
        }

    @property
    def entry_sha256(self) -> str:
        return canonical_hash(self._body_payload())

    def to_payload(self) -> dict[str, Any]:
        payload = self._body_payload()
        payload["entry_sha256"] = self.entry_sha256
        return payload

    @classmethod
    def from_payload(cls, payload: Any) -> ScheduleCacheEntry:
        if not isinstance(payload, Mapping):
            raise TypeError("schedule cache entry must be a JSON object")
        expected_keys = {
            "schema",
            "key_digest",
            "selected_candidate_identity",
            "fallback_identities",
            "binding_cache_identity",
            "expected_replays",
            "total_cost_ns",
            "metadata",
            "entry_sha256",
        }
        if set(payload) != expected_keys:
            raise ValueError("unexpected fields in schedule cache entry")
        if payload["schema"] != _ENTRY_SCHEMA:
            raise ValueError("unsupported schedule cache entry schema")
        raw_fallbacks = payload["fallback_identities"]
        raw_metadata = payload["metadata"]
        if not isinstance(raw_fallbacks, list) or not isinstance(raw_metadata, list):
            raise TypeError("invalid list field in schedule cache entry")
        meta_pairs: list[tuple[str, str]] = []
        for pair in raw_metadata:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid metadata pair in schedule cache entry")
            meta_pairs.append((pair[0], pair[1]))
        entry = cls(
            key_digest=payload["key_digest"],
            selected_candidate_identity=payload["selected_candidate_identity"],
            fallback_identities=tuple(raw_fallbacks),
            binding_cache_identity=payload["binding_cache_identity"],
            expected_replays=payload["expected_replays"],
            total_cost_ns=payload["total_cost_ns"],
            metadata=tuple(meta_pairs),
        )
        if payload["entry_sha256"] != entry.entry_sha256:
            raise ValueError("schedule cache entry integrity hash mismatch")
        return entry


@dataclass(frozen=True)
class ScheduleCacheStats:
    """In-process hit/miss counters for diagnostics and qualification."""

    hits: int
    misses: int
    stores: int
    rejected_corrupt: int


class ScheduleCache:
    """Atomic, fail-closed on-disk persistent schedule cache."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._hits = 0
        self._misses = 0
        self._stores = 0
        self._rejected_corrupt = 0

    @property
    def root(self) -> Path:
        return self._root

    @property
    def stats(self) -> ScheduleCacheStats:
        return ScheduleCacheStats(
            hits=self._hits,
            misses=self._misses,
            stores=self._stores,
            rejected_corrupt=self._rejected_corrupt,
        )

    def _entry_path(self, key_digest: str) -> Path:
        if len(key_digest) != 64 or any(
            c not in "0123456789abcdef" for c in key_digest
        ):
            raise ValueError("key_digest must be a 64-character lowercase hex SHA-256")
        shard = self._root / key_digest[:2]
        path = shard / f"{key_digest}.json"
        return path

    def get(self, key: ScheduleCacheKey) -> ScheduleCacheEntry | None:
        """Look up ``key`` fail-closed; corrupt or mismatched files return ``None``."""
        digest = key.digest
        path = self._entry_path(digest)
        if path.is_symlink() or not path.is_file():
            self._misses += 1
            return None
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(self._root):
                self._rejected_corrupt += 1
                self._misses += 1
                return None
            if resolved.stat().st_size > _MAX_ENTRY_BYTES:
                self._rejected_corrupt += 1
                self._misses += 1
                return None
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            entry = ScheduleCacheEntry.from_payload(payload)
            if entry.key_digest != digest:
                self._rejected_corrupt += 1
                self._misses += 1
                return None
        except (OSError, UnicodeDecodeError, ValueError, TypeError):
            self._rejected_corrupt += 1
            self._misses += 1
            return None
        self._hits += 1
        return entry

    def put(self, key: ScheduleCacheKey, entry: ScheduleCacheEntry) -> Path:
        """Atomically persist ``entry`` under ``key``."""
        digest = key.digest
        if entry.key_digest != digest:
            raise ValueError("schedule cache entry key_digest does not match key")
        path = self._entry_path(digest)
        if path.is_symlink():
            raise ValueError("refusing to overwrite symlinked schedule cache entry")
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(entry.to_payload(), indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{digest[:12]}.", suffix=".tmp", dir=str(path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        self._stores += 1
        return path
