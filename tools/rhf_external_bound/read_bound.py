"""Read an independent RHF sign check before the original C report is destroyed."""

from __future__ import annotations

import ctypes as ct
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def check_record(
    fields: Sequence[float],
    summary: Mapping[str, Any],
    nmo: int,
    nocc: int,
) -> dict[str, Any]:
    if len(fields) != 15 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in fields
    ):
        raise ValueError("Invalid external audit fields")
    (
        outcome,
        dim,
        work,
        cap,
        pivot,
        skew,
        recon,
        rounding,
        lower,
        total,
        searched,
        actions,
        ritz,
        norm,
        status,
    ) = fields
    if (
        not summary["has_primary_external_stability"]
        or summary["primary_external_stability_status"] != status
        or status != 3
        or summary["primary_external_lowest_eigenvalue"] != ritz
        or ritz <= 0
        or norm < 0
    ):
        raise ValueError("Mismatched external search")
    if (
        type(nmo) is not int
        or type(nocc) is not int
        or not 0 < nocc < nmo <= 1024
        or total != nocc * (nmo - nocc)
        or total != dim
        or dim > 8192
        or not 0 < searched <= min(actions, total)
        or any(int(v) != v for v in [work, searched, actions])
    ):
        raise ValueError("Incomplete orbital space")
    if (
        outcome != 6
        or pivot
        or not 24 * dim * dim <= work <= cap
        or cap != 1 << 30
        or not 0 <= skew <= 1e-9
        or recon < 0
        or rounding < dim * skew
        or not 0 < lower <= ritz + norm
        or lower != 1e-4 - rounding - recon
    ):
        raise ValueError("No positive external bound")
    return {
        "original_status": status,
        "ritz": ritz,
        "residual": norm,
        "full_dimension": dim,
        "workspace_bytes": work,
        "lower": lower,
        "fields": list(fields),
    }


def read_bound(
    library: ct.CDLL,
    report: Any,
    summary: Mapping[str, Any],
    nmo: int,
    nocc: int,
) -> dict[str, Any]:
    if not report:
        raise ValueError("Missing report")
    query = library.generativeqc_f12_focal_report_get_rhf_bound_v1
    query.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_double)]
    query.restype = ct.c_int
    data = (ct.c_double * 15)()
    if query(report, len(data), data) != 0:
        raise ValueError("Bound unavailable")
    return check_record(list(data), summary, nmo, nocc)
