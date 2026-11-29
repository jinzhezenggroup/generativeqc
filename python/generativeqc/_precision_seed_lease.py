"""Selected-library transport for precision seed-lease byte admission."""

from __future__ import annotations

import ctypes as ct
from typing import Any

UINT64_MAX = (1 << 64) - 1
_LEASE_POLICY = "generativeqc_internal_precision_seed_lease_bytes_fit_v1"


def require_precision_seed_lease_policy(library: Any) -> Any:
    """Require native ownership of bounded precision seed-history admission."""
    query = getattr(library, _LEASE_POLICY, None)
    if query is None:
        raise NotImplementedError(
            "native library lacks required precision seed-lease byte policy"
        )
    query.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint64]
    query.restype = ct.c_int32
    return query


def precision_seed_lease_bytes_fit(
    library: Any, required_bytes: int, optional_bytes: int, maximum_bytes: int
) -> bool:
    """Ask the selected native owner whether optional seed bytes may be retained."""
    values = (required_bytes, optional_bytes, maximum_bytes)
    if any(
        type(value) is not int or value < 0 or value > UINT64_MAX for value in values
    ):
        raise ValueError(
            "precision seed-lease byte counts must be nonnegative uint64 values"
        )
    result = require_precision_seed_lease_policy(library)(*values)
    if result not in (0, 1):
        raise RuntimeError(
            "native precision seed-lease policy returned an invalid decision"
        )
    return bool(result)
