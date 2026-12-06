"""Join native steady-clock progress to the Nsight session timeline."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import sys


MS = 1_000_000


@dataclass
class Span:
    start: int
    end: int
    name: str
    correlation: int = 0


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def length(intervals):
    return sum(end - start for start, end in merged(intervals)) / MS


def complement(outer, occupied):
    unoccupied = []
    for start, end in outer:
        cursor = start
        for left, right in occupied:
            if left >= end:
                break
            if right <= cursor:
                continue
            if left > cursor:
                unoccupied.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            unoccupied.append((cursor, end))
    return unoccupied


def nested(spans, start, end):
    return [span for span in spans if span.start < end and span.end > start]


def activity(spans, windows, *, report_names=True):
    starts = Counter()
    times = defaultdict(list)
    for start, end in windows:
        for span in nested(spans, start, end):
            starts[span.name] += int(start <= span.start < end)
            times[span.name].append((max(start, span.start), min(end, span.end)))
    result = {
        "intervals": sorted(interval for group in times.values() for interval in group),
        "count": starts.total(),
    }
    if report_names:
        result["names"] = {
            name: {"launches": starts[name], "busy_ms": length(group)}
            for name, group in sorted(times.items(), key=lambda entry: -length(entry[1]))
        }
    return result


def timings(windows, kernels, transfers=(), *, report_names=True):
    windows = merged(windows)
    compute = activity(kernels, windows, report_names=report_names)
    memory = activity(transfers, windows, report_names=report_names)
    compute_spans = compute.pop("intervals")
    memory_spans = memory.pop("intervals")
    idle = complement(windows, merged(compute_spans + memory_spans))
    return {
        "wall_ms": length(windows),
        "kernel_busy_ms": length(compute_spans),
        "kernel_launches": compute["count"],
        "transfer_busy_ms": length(memory_spans),
        "gpu_idle_ms": length(idle),
        "longest_idle_ms": sorted(((end - start) / MS for start, end in idle), reverse=True)[:5],
        **({"kernels": compute["names"], "transfers": memory["names"]} if report_names else {}),
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def progress(path, clock_offset):
    rows = read_jsonl(path)
    starts, ends, values = {}, {}, defaultdict(dict)
    for row in rows:
        identifier = row["id"]
        if row["event"] == "BEGIN":
            starts[identifier] = row
        elif row["event"] == "END":
            ends[identifier] = row
        elif row["event"] == "VALUE":
            values[identifier][row["key"]] = row["value"]
    if starts.keys() != ends.keys():
        raise ValueError(f"{path} contains unfinished spans")
    spans = {
        idx: Span(begin["time_ns"] - clock_offset, ends[idx]["time_ns"] - clock_offset,
                  begin["name"])
        for idx, begin in starts.items()
    }
    return spans, {idx: row["parent"] for idx, row in starts.items()}, values


def within(span):
    return [(span.start, span.end)]


def read_activity(db):
    # The report has no NVTX rows. The native trace timestamps are Linux
    # steady_clock; verify the PosixMonotonic -> SyncNs -> SessionNs mapping.
    clocks = db.execute("""
        select a.clockName,b.clockName,s.rateRatio,s.sourceTimestamp,s.targetTimestamp
        from TIME_SYNCHRONIZATION s
        join TIME_DOMAIN a on a.timeDomainUuid=s.sourceTimeDomainUuid
        join TIME_DOMAIN b on b.timeDomainUuid=s.targetTimeDomainUuid
    """).fetchall()
    if ("PosixMonotonic", "SyncNs", 1.0, 0, 0) not in clocks:
        raise ValueError("no monotonic-to-Nsight clock mapping")
    (clock_offset,) = db.execute("select systemClockNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    if ("SyncNs", "SessionNs", 1.0, clock_offset, 0) not in clocks:
        raise ValueError("session offset is inconsistent")
    kernels = [
        Span(*r) for r in db.execute(
            "select start,end,value,correlationId from CUPTI_ACTIVITY_KIND_KERNEL "
            "join StringIds on shortName=id order by start")
    ]
    runtime = [
        Span(*r) for r in db.execute(
            "select start,end,value,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME "
            "join StringIds on nameId=id order by start")
    ]
    transfers = [
        Span(start, end, kind, correlation)
        for kind in ("MEMSET", "MEMCPY")
        for start, end, correlation in db.execute(
            f"select start,end,correlationId from CUPTI_ACTIVITY_KIND_{kind} order by start")
    ]
    osrt = [
        Span(*r) for r in db.execute(
            "select start,end,value from OSRT_API join StringIds on nameId=id order by start")
    ]
    return clock_offset, kernels, runtime, transfers, osrt


def by_name(spans, name, *, after=0):
    return [identifier for identifier, span in spans.items()
            if span.name == name and span.start >= after]


def span_names(spans, indexes):
    return [(spans[idx].start, spans[idx].end) for idx in indexes]


def condensed(spans, windows, predicate):
    data = activity([span for span in spans if predicate(span.name)], windows)
    return {
        "calls": data["count"], "wall_ms": length(data["intervals"]),
        "names": data["names"],
    }


def kernel_accounting(scope, kernels, runtime, groups):
    """Use an envelope for per-kernel-class wall when no native subspan exists."""
    calls = {event.correlation: event for event in runtime}
    rows = {}
    for group, predicate in groups.items():
        subset = [k for k in kernels if any(left <= k.start < right for left, right in scope)
                  and predicate(k.name)]
        launched = [calls[k.correlation].start for k in subset if k.correlation in calls]
        data = timings(scope, subset)
        rows[group] = {
            "kernel_busy_ms": data["kernel_busy_ms"],
            "kernel_launches": data["kernel_launches"], "kernels": data["kernels"],
            "dispatch_to_completion_ms": (
                (max(k.end for k in subset) - min(launched)) / MS if launched else None
            ),
        }
    return rows


def reduce_case(path):
    item = path / "result"
    record, = read_jsonl(item / "results.jsonl")
    (trace,) = item.glob("trace-*.jsonl")
    trace_rows = read_jsonl(trace)
    if any(not r["valid"] or r["dropped_regions"] or r["dropped_tiles"] for r in trace_rows):
        raise ValueError(f"{path} contains invalid or truncated traces")
    with sqlite3.connect(path / "d9.sqlite") as db:
        offset, kernels, runtime, transfers, osrt = read_activity(db)
        file_lookups = db.execute("""
            select startedAt,endedAt,eventType from OSRT_FILE_ACCESS_EVENTS
        """).fetchall()
    (progress_log,) = item.glob("progress-*.jsonl")
    spans, parents, values = progress(progress_log, offset)
    (prepare,) = by_name(spans, "batch_prepare")
    (execute,) = by_name(spans, "batch_execute")
    (destroy,) = by_name(spans, "batch_destroy")
    (force,) = by_name(spans, "stationary_force")
    (oe_force,) = by_name(spans, "one_electron_stationary_pair")
    if not (0 < spans[prepare].start < spans[execute].start < spans[force].start and
            spans[force].end < spans[destroy].end):
        raise ValueError("invalid timeline")

    def descendants(parent, choices):
        return [idx for idx, current in spans.items()
                if current.name in choices and spans[parent].start <= current.start
                and current.end <= spans[parent].end]

    def span_row(indexes):
        return timings(span_names(spans, indexes), kernels, transfers)

    def work_row(windows):
        return timings(windows, kernels, transfers)

    iterations = by_name(spans, "ks_iteration")
    if len(iterations) != record["fock_builds"]:
        raise ValueError(f"{path} has a different physical Fock census")
    mid_number = (len(iterations) + 1) // 2
    mid = iterations[mid_number - 1]
    (mid_xc,) = descendants(mid, {"ks_xc"})
    (mid_xc_shared,) = descendants(mid, {"cuda_ks_xc_shared"})
    (mid_jk,) = descendants(mid, {"ks_jk"})
    (mid_j,) = descendants(mid, {"ri_j"})
    mid_k, mid_lr = descendants(mid, {"ri_k", "ri_k_occupied"})
    scf_xc = within(spans[mid_xc_shared])
    kernel_rows = kernel_accounting(
        scf_xc, kernels, runtime,
        {
            "AO values and gradients": lambda n: n.startswith("ao_radial_kernel_4"),
            "Density and gradient": lambda n: any(word in n for word in
                ("density_product", "density_features", "density_factor")),
            "Functional": lambda n: "evaluate_points" in n,
            "Potential panels and matrix assembly": lambda n: "potential" in n and "symmetr" not in n,
            "Dedicated matrix symmetry": lambda n: "potential" in n and "symmetr" in n,
            "Point reductions": lambda n: "xc_totals" in n,
            "Other XC kernels": lambda n: not any(word in n for word in
                ("ao_radial_kernel_4", "density_product", "density_features", "density_factor",
                 "evaluate_points", "potential", "xc_totals")),
        },
    )
    if sum(r["kernel_launches"] for r in kernel_rows.values()) != span_row([mid_xc_shared])[
        "kernel_launches"
    ]:
        raise ValueError("mid-XC kernel categories overlap or omit work")
    scf_parts = {
        "J + K + erf": span_row([mid_jk]), "J": span_row([mid_j]),
        "K full": span_row([mid_k]), "K erf": span_row([mid_lr]),
        "XC": span_row([mid_xc]), "XC compute owner": span_row([mid_xc_shared]),
        "AO values and gradients": span_row(descendants(mid_xc_shared, {"xc_ao"})),
        "Density and gradient": span_row(descendants(mid_xc_shared,
            {"xc_matrix_projection", "xc_occupied_projection", "xc_density_features"})),
        "Functional": span_row(descendants(mid_xc_shared, {"xc_points"})),
        "Potential including in-tile XC reductions": span_row(descendants(mid_xc_shared,
            {"xc_potential"})),
        "DIIS / diagonalization / assembly residual": work_row(complement(
            within(spans[mid]), merged(span_names(spans, [mid_jk, mid_xc])))),
    }
    xc_calls = {
        "CUDA stream/device sync": condensed(runtime, scf_xc,
            lambda n: n.startswith(("cudaStreamSynchronize", "cudaDeviceSynchronize"))),
        "CUDA event sync used by tracing": condensed(runtime, scf_xc,
            lambda n: n.startswith("cudaEventSynchronize")),
        "CUDA allocation and release": condensed(runtime, scf_xc,
            lambda n: n.startswith(("cudaMalloc", "cudaFree"))),
        "CUDA event setup or destroy": condensed(runtime, scf_xc,
            lambda n: n.startswith(("cudaEventCreate", "cudaEventDestroy"))),
        "OS runtime blocking calls": condensed(osrt, scf_xc,
            lambda n: n.startswith(("futex", "poll", "pthread_cond_wait", "sem_wait"))),
    }
    traces_xc = [r["counters"] for r in trace_rows if r["operation"] == "cuda_ks_xc_shared"]
    if any(not row["xc_point_ao_visits"] for row in traces_xc):
        raise ValueError("missing XC work count")
    prep = within(spans[prepare])
    prep_parts = {
        "One-electron setup": span_row(descendants(prepare, {"one_electron"})),
        "Shell/basis source setup": span_row(descendants(prepare, {"source_setup"})),
        "DF metric and eigensolve": span_row(descendants(prepare, {"metric_factorization"})),
        "Raw integral generation": span_row(descendants(prepare, {"raw_three_center_generation"})),
        "Whitening/projection": span_row(descendants(prepare,
            {"resident_metric_eigen_projection", "resident_metric_transform"})),
        "SCF active AO discovery and selection": span_row(descendants(prepare,
            {"cuda_xc_ao_discovery"})),
        "Initial guess / initial state": span_row(descendants(prepare, {"cuda_ks_initial_state"})),
    }
    prep_residual = complement(prep, merged(span_names(spans, descendants(prepare, {
        "one_electron", "source_setup", "metric_factorization", "raw_three_center_generation",
        "resident_metric_eigen_projection", "resident_metric_transform", "cuda_xc_ao_discovery",
        "cuda_ks_initial_state",
    }))))
    prep_parts["Other setup / uncategorized host wall"] = work_row(prep_residual)
    prep_kernels = kernel_accounting(prep, kernels, runtime, {
        "Grid construction / partition / weights": lambda n: n.startswith(
            ("atomic_points_kernel", "distances_kernel", "partition_kernel", "normalize_kernel")),
        "Metric integrals": lambda n: n == "build_cuda_df_metric_source_kernel",
    })
    prep_file_windows = [
        (max(start, spans[prepare].start), min(end, spans[prepare].end))
        for start, end, _ in file_lookups if start < spans[prepare].end and end > spans[prepare].start
    ]
    full_kf, full_jf, erf_f = descendants(force, {"force_response"})
    one_electron_children = [idx for idx in spans if parents[idx] == oe_force]
    force_parts = {
        "Full-range J+K": span_row([full_kf, full_jf]), "Full-range K": span_row([full_kf]),
        "Full-range J": span_row([full_jf]), "erf K": span_row([erf_f]),
        "One-electron bridge": span_row([oe_force]),
        **{spans[idx].name: span_row([idx]) for idx in one_electron_children},
        "Wall outside DF and one-electron bridge": work_row(complement(
            within(spans[force]), merged(span_names(spans, [full_kf, full_jf, erf_f, oe_force])))),
    }
    # XC force uses its own asynchronous grid stream. Some outstanding kernels
    # overlap later host spans, including the one-electron bridge.
    force_kernels = kernel_accounting(within(spans[force]), kernels, runtime, {
        "XC higher-derivative AO": lambda n: n.startswith("ao_radial_kernel_10"),
        "XC density jets / functional / geometric response": lambda n: n.startswith((
            "audit_contraction", "cooperative_feature_kernel", "stationary_evaluate_points",
            "generativeqc_native_shared", "geometry_cooperative_kernel", "geometry_reduce")),
        "Nuclear or one-electron derivative kernels": lambda n: n in {
            "implicit_nucleus_cooperative_gradient", "nucleus_pairs", "one_electron_derivative",
            "transport_source",
        },
    })
    if not kernel_rows["AO values and gradients"]["kernel_launches"]:
        raise ValueError("Nsight AO kernels fail to line up with the native mid-SCF scope")
    (stationary_trace,) = [r for r in trace_rows if r["operation"] == "stationary_force"]
    return {
        "id": record["id"], "level": record["level"], "grid_points": record["grid_points"],
        "scf_tile": record["tile_points"], "force_tile": stationary_trace["counters"]["grid_tile_points"],
        "fock_builds": record["fock_builds"], "middle_build": mid_number,
        "clock_offset_ns": offset, "native_nvtx": any(r["nvtx"] for r in trace_rows),
        "endpoint": work_row([(spans[prepare].start, spans[destroy].end)]),
        "preparation": span_row([prepare]), "solve_including_force": span_row([execute]),
        "SCF_and_pre_force": work_row([(spans[execute].start, spans[force].start)]),
        "force": span_row([force]), "cleanup": span_row([destroy]),
        "mid_fock": span_row([mid]), "mid_fock_parts": scf_parts,
        "mid_XC_kernels": kernel_rows, "mid_XC_host": xc_calls,
        "xc_counters_per_build": traces_xc,
        "force_parts": force_parts, "force_kernels": force_kernels,
        "prepare_parts": prep_parts, "prepare_kernels": prep_kernels,
        "prepare_visible_file_calls": len(prep_file_windows),
        "prepare_visible_file_wall_ms": length(prep_file_windows),
        "result_timing": record["timing"],
    }


if __name__ == "__main__":
    capture = Path(sys.argv[1])
    output = Path(sys.argv[2])
    rows = [reduce_case(capture / f"L{level}-{frame}")
            for level in (3, 5) for frame in (9, 103)]
    output.write_text(json.dumps(rows, indent=2) + "\n")
