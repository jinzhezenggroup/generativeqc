"""Measure the real Python selection decoder and native host copy on qz CPU."""

import ctypes
import json
import os
from pathlib import Path
import platform
from statistics import median, quantiles
import sys
from time import perf_counter_ns

from generativeqc.ks_diagnostics import _execution_selection


def main():
    library = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    query = library.generativeqc_internal_calculation_get_ks_execution_selection_v1
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    query.restype = ctypes.c_int
    handle = ctypes.c_void_p(1)
    ready = _execution_selection(library, handle, None)
    assert ready["compact_range_df_eligible"] is True
    assert ready["full_range_storage"] == ready["erf_storage"] == 2
    elapsed = []
    for _ in range(2000):
        _execution_selection(library, handle, None)
    for _ in range(25000):
        start = perf_counter_ns()
        _execution_selection(library, handle, None)
        elapsed.append(perf_counter_ns() - start)
    quantile = quantiles(elapsed, n=100, method="inclusive")
    print(json.dumps(dict(
        host=platform.node(), python=platform.python_version(), affinity=sorted(os.sched_getaffinity(0)),
        source_revision=sys.argv[2], payload_fields=len(ready), payload_bytes=len(ready) * 8,
        measurements=len(elapsed), median_ns=median(elapsed), p95_ns=quantile[94], p99_ns=quantile[98],
        max_observed_ns=max(elapsed), includes="timer, ctypes allocation and native copy, Python dict decoding",
        bound_kind="observed warm host ceiling on qz CPU",
    ), indent=2))


if __name__ == "__main__":
    main()
