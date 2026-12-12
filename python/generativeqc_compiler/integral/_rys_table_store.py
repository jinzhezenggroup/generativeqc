"""Compact IEEE-754 float64 table loader for fixed-root and DF Rys quadrature data.

Stores bulky numeric interpolation arrays in ``_rys_tables.json`` (little-endian
IEEE-754 binary64, zlib-compressed, base85-encoded with per-table SHA-256
integrity digests) instead of tens of thousands of Python float-literal lines.
This preserves exact bit-for-bit float64 values while cutting parser overhead
and repository source size by ~29k LOC.
"""

from __future__ import annotations

import array
import base64
import hashlib
import json
import sys
import zlib
from functools import lru_cache
from pathlib import Path

RYS_TABLES_PATH = Path(__file__).with_name("_rys_tables.json")

# Exposed for tools/run_codegen.py so Ninja depfiles invalidate whenever the
# binary64 table payload changes.
__codegen_data_dependencies__ = (RYS_TABLES_PATH,)


@lru_cache(maxsize=1)
def _load_store() -> dict[str, dict[str, object]]:
    """Read and validate the top-level Rys table archive."""
    payload = json.loads(RYS_TABLES_PATH.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != 1
        or payload.get("format") != "ieee754-le-f64-zlib-b85"
    ):
        raise ValueError(f"Unsupported Rys table archive format in {RYS_TABLES_PATH}")
    tables = payload.get("tables")
    if not isinstance(tables, dict):
        raise TypeError(f"Missing 'tables' mapping in {RYS_TABLES_PATH}")
    return tables


def _decode_entry(key: str) -> tuple[list[int], array.array[float]]:
    """Decode and integrity-check one float64 entry from ``_rys_tables.json``."""
    entry = _load_store()[key]
    shape = entry["shape"]
    if not isinstance(shape, list) or not all(
        isinstance(dim, int) and dim > 0 for dim in shape
    ):
        raise ValueError(f"Invalid shape metadata for Rys table {key!r}")
    expected_count = 1
    for dim in shape:
        expected_count *= dim

    raw = zlib.decompress(base64.b85decode(str(entry["data_b85"]).encode("ascii")))
    if len(raw) != expected_count * 8:
        raise ValueError(
            f"Decoded byte length mismatch for Rys table {key!r}: "
            f"expected {expected_count * 8}, got {len(raw)}"
        )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for Rys table {key!r}: "
            f"expected {entry['sha256']}, got {digest}"
        )

    values: array.array[float] = array.array("d")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return shape, values


def load_float_tuple(key: str) -> tuple[float, ...]:
    """Load a 1-D tuple of exact IEEE-754 float64 coefficients."""
    shape, values = _decode_entry(key)
    if len(shape) != 1:
        raise ValueError(f"Expected 1-D Rys table for {key!r}, got shape {shape!r}")
    return tuple(values)


def load_float_matrix(key: str) -> tuple[tuple[float, ...], ...]:
    """Load a 2-D tuple-of-tuples of exact IEEE-754 float64 coefficients."""
    shape, values = _decode_entry(key)
    if len(shape) != 2:
        raise ValueError(f"Expected 2-D Rys table for {key!r}, got shape {shape!r}")
    rows, cols = shape
    flat = tuple(values)
    return tuple(flat[row * cols : (row + 1) * cols] for row in range(rows))
