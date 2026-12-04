"""Resident ABI appended to the verified #146 generated translation unit.

No generated-source replacement or second mathematical lowering: this module
wraps the complete TU produced by
:func:`generativeqc_compiler.tensor.cuda_emit.emit_cuda` and appends span-based
upload/run/download entry points around the same ``Context`` owner.

The ordinary ``tensor_run`` performs explicit H2D/D2H staging copies at every
call — device-resident iteration cannot use it.  *resident_run* therefore
inlines the generated kernel launch sequence directly: the same mutex guard,
begin/end events, per-section timers, gemm contractions, error-memset and
arithmetic-error readback, but *without* the input/output staging copies.
Inputs are uploaded once through ``resident_upload``; outputs are downloaded
on demand through ``resident_download``.  Every kernel, coefficient, tensor
offset, alignment and error boundary is identical to the ordinary path — only
the per-call transfers are removed.

Physical spans are the plan's pinned materialized step offsets, emitted to
match exactly one named slot.  ``extension`` may add plan-specific tables and
kernels; when it defines ``generativeqc_resident_post_run`` the action runs after a
*successful* evaluation.
"""

import typing

from generativeqc_compiler.tensor.cuda_dtype import scalar_type, symmetry_tolerance
from generativeqc_compiler.tensor.cuda_emit import (
    _arithmetic_error_expression,
    emit_cuda,
)
from generativeqc_compiler.tensor.cuda_emit import _launch as _emit_launch
from generativeqc_compiler.tensor.cuda_plan import aligned as _aligned_bytes


def _emit_dag_launches(plan: typing.Any, prefix: str) -> tuple[str, bool]:
    """Schedule emitted steps onto up to 4 CUDA streams with exact RAW/WAR/WAW
    and cuBLAS hazard tracking so CUDA Graph capture builds a parallel DAG.

    Returns ``(launch_cpp, has_dag_lanes)``. When ``has_dag_lanes`` is False,
    all steps stay on ``ctx.stream`` with no event overhead.
    """
    n_lanes = 4
    n_events = (
        256  # events 0..3 reserved for fork/join; 4..255 ring for cross-lane edges
    )
    group_leader: dict[int, tuple[int, ...]] = {}
    skipped: set[int] = set()
    for group in plan.executable_reduction_groups:
        group_leader[group.steps[0]] = tuple(group.steps)
        skipped.update(group.steps[1:])

    emitted: list[int] = []
    for i, step in enumerate(plan.steps):
        if (
            i in skipped
            or step.virtual
            or step.node.op in ("input", "constant")
            or not step.node.spec.size
        ):
            continue
        emitted.append(i)

    if len(emitted) < 16:
        return "".join(
            _emit_launch(plan, i, prefix) for i in range(len(plan.steps))
        ), False

    # Compute exact materialized boundary reads for every step (walking virtuals).
    boundary: list[frozenset[int]] = []
    for i, step in enumerate(plan.steps):
        if not step.virtual:
            boundary.append(frozenset((i,)))
        else:
            acc: set[int] = set()
            for child in step.inputs:
                acc.update(boundary[child])
            boundary.append(frozenset(acc))

    def _span(idx: int) -> tuple[int, int] | None:
        s = plan.steps[idx]
        if not s.node.spec.size:
            return None
        sz = _aligned_bytes(s.node.spec.size * s.node.spec.itemsize)
        return (s.offset, s.offset + sz)

    def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    write_spans: dict[int, tuple[tuple[int, int], ...]] = {}
    read_spans: dict[int, tuple[tuple[int, int], ...]] = {}
    uses_cublas: dict[int, bool] = {}
    for i in emitted:
        members = group_leader.get(i, (i,))
        ws = []
        rs_set: set[tuple[int, int]] = set()
        for m in members:
            sp = _span(m)
            if sp is not None:
                ws.append(sp)
            for child in plan.steps[m].inputs:
                for b in boundary[child]:
                    bsp = _span(b)
                    if bsp is not None:
                        rs_set.add(bsp)
        write_spans[i] = tuple(ws)
        read_spans[i] = tuple(rs_set)
        uses_cublas[i] = any(plan.steps[m].gemm != "none" for m in members)

    # Greedy earliest-ready lane assignment + exact vector-clock transitive reduction.
    lane_of: dict[int, int] = {}
    lane_load = [0] * n_lanes
    step_finish: dict[int, int] = {}
    # Vector clock per lane: clock[lane][src_lane] = latest emitted ordinal on src_lane
    # guaranteed complete before next op on `lane`.
    lane_clock: list[list[int]] = [[-1] * n_lanes for _ in range(n_lanes)]
    step_clock: dict[int, list[int]] = {}
    # Cross-lane waits required before step i: list of predecessor step indices j.
    waits_before: dict[int, list[int]] = {}
    needs_event: set[int] = set()

    # Keep per-lane ordered history of emitted steps to find tightest hazards quickly.
    lane_steps: list[list[int]] = [[] for _ in range(n_lanes)]
    ord_of: dict[int, int] = {i: idx for idx, i in enumerate(emitted)}

    for idx, i in enumerate(emitted):
        wi = write_spans[i]
        ri = read_spans[i]
        # Find the latest hazard predecessor on each lane.
        latest_on_lane = [-1] * n_lanes
        for lane in range(n_lanes):
            for j in reversed(lane_steps[lane]):
                if uses_cublas[i] and uses_cublas[j]:
                    latest_on_lane[lane] = j
                    break
                wj = write_spans[j]
                rj = read_spans[j]
                if (
                    any(_overlaps(a, b) for a in wi for b in wj)
                    or any(_overlaps(a, b) for a in wi for b in rj)
                    or any(_overlaps(a, b) for a in wj for b in ri)
                ):
                    latest_on_lane[lane] = j
                    break

        if uses_cublas[i]:
            chosen = 0
        else:
            # Pick lane minimizing earliest start time (tie-break: lane with latest hazard
            # predecessor so zero cross-lane event is needed).
            best_score = None
            chosen = 0
            for lane in range(n_lanes):
                parent_ready = max(
                    (
                        step_finish[j]
                        for src, j in enumerate(latest_on_lane)
                        if j >= 0 and src != lane
                    ),
                    default=0,
                )
                start_t = max(lane_load[lane], parent_ready)
                cross_cnt = sum(
                    1
                    for src, j in enumerate(latest_on_lane)
                    if j >= 0 and src != lane and ord_of[j] > lane_clock[lane][src]
                )
                score = (start_t, cross_cnt, lane_load[lane], lane)
                if best_score is None or score < best_score:
                    best_score = score
                    chosen = lane

        waits: list[int] = []
        clk = lane_clock[chosen]
        for src, j in enumerate(latest_on_lane):
            if j >= 0 and src != chosen and ord_of[j] > clk[src]:
                waits.append(j)
                needs_event.add(j)
                jclk = step_clock[j]
                for k in range(n_lanes):
                    clk[k] = max(clk[k], jclk[k])

        waits_before[i] = waits
        lane_of[i] = chosen
        lane_steps[chosen].append(i)
        clk[chosen] = idx
        step_clock[i] = list(clk)
        cost = 3 if uses_cublas[i] else 1
        start_t = max(
            [lane_load[chosen], *(step_finish[j] for j in latest_on_lane if j >= 0)]
        )
        lane_load[chosen] = start_t + cost
        step_finish[i] = start_t + cost

    if len(set(lane_of.values())) <= 1:
        return "".join(
            _emit_launch(plan, i, prefix) for i in range(len(plan.steps))
        ), False

    # Exact live-interval event-slot allocation (4..255): a slot is never reused
    # until its final cross-lane consumer has emitted cudaStreamWaitEvent.
    last_waiter: dict[int, int] = {}
    for idx, i in enumerate(emitted):
        for j in waits_before[i]:
            last_waiter[j] = idx
    from collections import deque

    free_slots = deque(range(4, n_events))
    event_slot: dict[int, int] = {}
    max_live_events = 0
    for idx, i in enumerate(emitted):
        for j in waits_before[i]:
            if last_waiter[j] == idx:
                free_slots.append(event_slot[j])
        if i in needs_event:
            if not free_slots:
                # Conservative fallback to single-stream if an extreme graph
                # exceeds 252 simultaneously live cross-lane dependencies.
                return "".join(
                    _emit_launch(plan, k, prefix) for k in range(len(plan.steps))
                ), False
            event_slot[i] = free_slots.popleft()
            live = (n_events - 4) - len(free_slots)
            max_live_events = max(max_live_events, live)

    parts: list[str] = [
        (
            "if (use_dag) {\n"
            "    cuda_check(cudaEventRecord(dag_events[0], lanes[0]));\n"
            "    for (int _s = 1; _s < 4; ++_s)\n"
            "        cuda_check(cudaStreamWaitEvent(lanes[_s], dag_events[0], 0));\n"
            "}\n"
        )
    ]
    for i in emitted:
        lane = lane_of[i]
        for j in waits_before[i]:
            parts.append(
                f"if (use_dag) cuda_check(cudaStreamWaitEvent(lanes[{lane}], dag_events[{event_slot[j]}], 0));\n"
            )
        stream_expr = "ctx.stream" if uses_cublas[i] else f"lanes[{lane}]"
        parts.append(_emit_launch(plan, i, prefix, stream_expr=stream_expr))
        parts.append("\n")
        if i in event_slot:
            parts.append(
                f"if (use_dag) cuda_check(cudaEventRecord(dag_events[{event_slot[i]}], lanes[{lane}]));\n"
            )
    parts.append(
        "if (use_dag) {\n"
        "    for (int _s = 1; _s < 4; ++_s) {\n"
        "        cuda_check(cudaEventRecord(dag_events[_s], lanes[_s]));\n"
        "        cuda_check(cudaStreamWaitEvent(lanes[0], dag_events[_s], 0));\n"
        "    }\n"
        "}\n"
    )
    return "".join(parts), True


def _flat_parts(permuted_axes: typing.Any, shape: typing.Any) -> typing.Any:
    """Row-major flat index of a symmetry partner — same arithmetic as the
    ordinary interpreter's C-order symmetry verification."""
    strides = []
    for axis in range(len(shape)):
        tail = 1
        for extent in shape[axis + 1 :]:
            tail *= extent
        strides.append(tail)
    terms = []
    for axis in range(len(shape)):
        terms.append(
            f"((z) / {max(1, strides[axis])}LL % {max(1, shape[axis])}LL)"
            f" * {max(1, strides[permuted_axes[axis]])}LL"
        )
    return " + ".join(terms)


def _validation_body(plan: typing.Any) -> typing.Any:
    """Emit input finiteness/symmetry validation kernels, coalescing plain
    (symmetry-free) inputs of each dtype into one batched validation kernel
    to avoid launching dozens of tiny per-input validation kernels."""
    validations, calls = [], []
    plain_spans: dict[str, list[tuple[int, int, int]]] = {
        "float32": [],
        "float64": [],
        "bool": [],
    }
    for slot, i in enumerate(plan.inputs):
        step = plan.steps[i]
        node = step.node
        if node.spec.dtype == "int64" or not node.spec.size:
            continue
        if node.spec.dtype == "bool":
            plain_spans["bool"].append((step.offset, node.spec.size, i + 1))
            continue
        if not node.spec.symmetries and node.spec.dtype in ("float32", "float64"):
            plain_spans[node.spec.dtype].append((step.offset, node.spec.size, i + 1))
            continue
        ty = scalar_type(node.spec.dtype).ctype
        atol, rtol = symmetry_tolerance(node.spec.dtype)
        comparisons = []
        for symmetry in node.spec.symmetries:
            partner = _flat_parts(symmetry.permutation, node.spec.shape)
            comparisons.append(
                f"double peer = values[{partner}]; if (!isfinite(peer) || "
                f"fabs(value - ({symmetry.sign}) * peer) > {atol} + "
                f"{rtol} * fabs(peer)) atomicCAS(error, 0, {i + 1});"
            )
        body = "".join(f"{{{c}}}" for c in comparisons)
        validations.append(f"""
__global__ void resident_validate_{slot}(unsigned char* p, int* error) {{
    auto* values = reinterpret_cast<const {ty}*>(p + {step.offset});
    for (int z = int(blockIdx.x) * blockDim.x + threadIdx.x; z < {node.spec.size};
         z += int(blockDim.x) * gridDim.x) {{
        double value = values[z];
        if (!isfinite(value)) atomicCAS(error, 0, {i + 1});
        {body}
    }}
}}
""")
        calls.append(
            f"resident_validate_{slot}<<<generativeqc_tensor::blocks({node.spec.size}, 128),"
            f"128,0,ctx.stream>>>(p,ctx.error); cuda_check(cudaGetLastError());"
        )
    for dtype, spans in plain_spans.items():
        if not spans:
            continue
        total = sum(sz for _, sz, _ in spans)
        if dtype == "bool":
            ty, check = (
                "unsigned char",
                "if (values[local] > 1) atomicCAS(error, 0, code);",
            )
        else:
            ty, check = (
                scalar_type(dtype).ctype,
                "if (!isfinite(values[local])) atomicCAS(error, 0, code);",
            )
        # Build cumulative boundaries for binary search across coalesced inputs
        cum = 0
        entries = []
        for off, sz, code in spans:
            entries.append((cum, cum + sz, off, code))
            cum += sz
        n = len(entries)
        ends = ", ".join(f"{e}LL" for _, e, _, _ in entries)
        offs = ", ".join(f"{o}ULL" for _, _, o, _ in entries)
        codes = ", ".join(str(c) for _, _, _, c in entries)
        validations.append(f"""
__global__ void resident_validate_plain_{dtype}(unsigned char* p, int* error) {{
    static const long long ends[{n}] = {{ {ends} }};
    static const unsigned long long offs[{n}] = {{ {offs} }};
    static const int codes[{n}] = {{ {codes} }};
    for (long long z = (long long)blockIdx.x * blockDim.x + threadIdx.x; z < {total}LL;
         z += (long long)blockDim.x * gridDim.x) {{
        int lo = 0, hi = {n - 1};
        while (lo < hi) {{
            int mid = (lo + hi) >> 1;
            if (z < ends[mid]) hi = mid; else lo = mid + 1;
        }}
        const long long base = lo ? ends[lo - 1] : 0LL;
        const long long local = z - base;
        const auto* values = reinterpret_cast<const {ty}*>(p + offs[lo]);
        const int code = codes[lo];
        {check}
    }}
}}
""")
        calls.append(
            f"resident_validate_plain_{dtype}<<<generativeqc_tensor::blocks({total}LL, 256),"
            f"256,0,ctx.stream>>>(p,ctx.error); cuda_check(cudaGetLastError());"
        )
    return "".join(validations), calls


def resident_source(
    plan: typing.Any,
    *,
    prefix: typing.Any = "",
    extension: typing.Any = "",
    embed_static_data: bool = True,
) -> typing.Any:
    """Append the resident ABI to the verified ordinary TU.

    ``prefix`` must match the value used to compile the ordinary artifact.
    ``extension`` supplies optional plan-specific tables/kernels.  If it
    defines ``generativeqc_resident_post_run``, that action runs after every
    *successful* evaluation.
    """
    for _, i in plan.outputs:
        step = plan.steps[i]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident outputs must be materialized and pinned"
                " for the full plan lifetime"
            )
    for i in plan.inputs:
        step = plan.steps[i]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident inputs must be pinned for the full plan lifetime"
            )
    base = emit_cuda(plan, symbol_prefix=prefix, embed_static_data=embed_static_data)
    validations, _vc = _validation_body(plan)

    inputs = [plan.steps[i] for i in plan.inputs]
    outputs = [plan.steps[i] for _, i in plan.outputs]

    def span_rows(steps: typing.Any) -> typing.Any:
        return ", ".join(
            f"{{{s.offset}ULL,{s.node.spec.size * s.node.spec.itemsize}ULL}}"
            for s in steps
        )

    # The ordinary ``tensor_run`` performs H2D/D2H copies around the launch
    # sequence.  Resident execution skips those copies by inlining the
    # generated kernels directly, reusing the same section-timer/metrics
    # pattern.  When capturing a CUDA Graph without profiling, independent
    # hazard-free steps fan out across up to 4 internal streams so the
    # captured graph executes as a parallel hardware DAG.
    launches, has_dag = _emit_dag_launches(plan, prefix)
    validation_block = ""
    if _vc:
        validation_block = (
            "ctx.section(profile, metrics.input_ms, [&] {\n"
            + "".join(f"    {call}\n" for call in _vc)
            + "});"
        )
    dag_preamble = (
        "const bool use_dag = (dag_streams != nullptr && dag_events != nullptr);\n"
        "    cudaStream_t lanes[4] = {\n"
        "        ctx.stream,\n"
        "        use_dag ? dag_streams[0] : ctx.stream,\n"
        "        use_dag ? dag_streams[1] : ctx.stream,\n"
        "        use_dag ? dag_streams[2] : ctx.stream,\n"
        "    };\n"
        "    (void)lanes;\n"
        "    (void)use_dag;"
        if has_dag
        else "(void)dag_streams; (void)dag_events;"
    )

    if extension and "__GENERATIVEQC_RESIDENT_POST_RUN_DECL__" in extension:
        post_run = (
            "int status = generativeqc_resident_post_run(pointer, profile, result, error, size);"
            "\n    if (status) return status;"
        )
    else:
        post_run = ""

    error_expression = _arithmetic_error_expression(
        plan,
        'std::string(\n                arithmetic_error < 0 ? "tensor division by zero at step "\n                                     : "non-finite tensor at step ")\n                + std::to_string(std::abs(arithmetic_error) - 1)',
    )
    return f"""{base}

#include "cuda_graph_context.cuh"
#include "cuda_resident.cuh"
{validations}
namespace generativeqc_resident {{
static const Span resident_inputs[] = {{ {span_rows(inputs)} }};
static const Span resident_outputs[] = {{ {span_rows(outputs)} }};
static void resident_launch_steps(Context& ctx, unsigned char* p, int profile, Metrics& metrics,
                                  const cudaStream_t* dag_streams, const cudaEvent_t* dag_events) {{
    {dag_preamble}
    cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
    {validation_block}
    {launches}
    (void)ctx;
    (void)p;
    (void)profile;
    (void)metrics;
}}
}}  // namespace generativeqc_resident

{extension}
extern "C" const char* resident_plan_identity() {{
    return "{plan.identity}:resident-abi-v1";
}}
extern "C" int resident_abi() {{ return 1; }}
extern "C" int resident_upload(void* pointer, size_t slot, const void* host, size_t bytes,
                               char* error, size_t size) {{
    return generativeqc_resident::transfer(pointer, generativeqc_resident::resident_inputs,
                                     {len(inputs)}, slot, const_cast<void*>(host), bytes,
                                     true, error, size);
}}
extern "C" int resident_upload_device(void* pointer, size_t slot, const void* source,
                                      size_t bytes, void* ready, char* error, size_t size) {{
    return generativeqc_resident::upload_device(pointer, generativeqc_resident::resident_inputs,
                                               {len(inputs)}, slot, source, bytes, ready, error, size);
}}
extern "C" int resident_run(void* pointer, int profile, Metrics* result, char* error,
                            size_t size) {{
    if (!pointer || !result) {{
        generativeqc_tensor::error_text(error, size, "null resident argument"); return 1;
    }}
    auto& ctx = *static_cast<Context*>(pointer);
    std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
    if (!lock.owns_lock()) {{
        generativeqc_tensor::error_text(error, size, "resident plan is busy"); return 1;
    }}
    // The prepared owner may belong to a different visible device than its
    // caller. Keep selection active through the catch's stream drain as well.
    generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
    if (device_guard.status() != cudaSuccess) {{
        error_text(error, size, cudaGetErrorString(device_guard.status())); return 1;
    }}
    try {{
        ctx.check_device();
        if (!ctx.static_ready)
            throw std::runtime_error("tensor static data is not initialized");
        Metrics metrics;
        metrics.owned_device_bytes = ctx.metrics.owned_device_bytes;
        metrics.provider_retained_bytes = ctx.metrics.provider_retained_bytes;
        metrics.prepare_device_delta = ctx.metrics.prepare_device_delta;
        auto* p = ctx.arena;
        cuda_check(cudaEventRecord(ctx.begin, ctx.stream));
        generativeqc_resident::resident_launch_steps(ctx, p, profile, metrics, nullptr, nullptr);
        int arithmetic_error = 0;
        cuda_check(cudaMemcpyAsync(&arithmetic_error, ctx.error, sizeof(int),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        cuda_check(cudaEventRecord(ctx.end, ctx.stream));
        cuda_check(cudaEventSynchronize(ctx.end));
        float elapsed = 0;
        cuda_check(cudaEventElapsedTime(&elapsed, ctx.begin, ctx.end));
        metrics.device_ms = elapsed;
        metrics.observed_device_delta = std::max(ctx.metrics.prepare_device_delta,
                                                  ctx.device_delta());
        *result = metrics;
        if (arithmetic_error)
            throw std::runtime_error({error_expression});
        (void)ctx;
        {post_run}
        return 0;
    }} catch (const std::exception& e) {{
        cudaStreamSynchronize(ctx.stream);
        generativeqc_tensor::error_text(error, size, e.what()); return 1;
    }}
}}
extern "C" int resident_run_graph(void* pointer, int profile, Metrics* result,
                                  generativeqc::runtime::GraphMetrics* graph_result,
                                  char* graph_reason, size_t graph_reason_size,
                                  char* error, size_t size) {{
    if (!pointer || !result) {{
        generativeqc_tensor::error_text(error, size, "null resident argument"); return 1;
    }}
    auto& ctx = *static_cast<GraphContext*>(static_cast<Context*>(pointer));
    std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
    if (!lock.owns_lock()) {{
        generativeqc_tensor::error_text(error, size, "resident plan is busy"); return 1;
    }}
    generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
    if (device_guard.status() != cudaSuccess) {{
        error_text(error, size, cudaGetErrorString(device_guard.status())); return 1;
    }}
    try {{
        ctx.check_device();
        if (!ctx.static_ready)
            throw std::runtime_error("tensor static data is not initialized");
        Metrics metrics;
        metrics.owned_device_bytes = ctx.metrics.owned_device_bytes;
        metrics.provider_retained_bytes = ctx.metrics.provider_retained_bytes;
        metrics.prepare_device_delta = ctx.metrics.prepare_device_delta;
        auto* p = ctx.arena;
        cuda_check(cudaEventRecord(ctx.begin, ctx.stream));
        const cudaStream_t* dag_s = (!profile && ctx.graph_enabled && ctx.dag_ready) ? ctx.dag_streams : nullptr;
        const cudaEvent_t* dag_e = dag_s ? ctx.dag_events : nullptr;
        ctx.submit_region(profile, [&] {{
            generativeqc_resident::resident_launch_steps(ctx, p, profile, metrics, dag_s, dag_e);
        }});
        int arithmetic_error = 0;
        cuda_check(cudaMemcpyAsync(&arithmetic_error, ctx.error, sizeof(int),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        cuda_check(cudaEventRecord(ctx.end, ctx.stream));
        cuda_check(cudaEventSynchronize(ctx.end));
        float elapsed = 0;
        cuda_check(cudaEventElapsedTime(&elapsed, ctx.begin, ctx.end));
        metrics.device_ms = elapsed;
        // Mode 3 is steady-state CUDA Graph replay (no new device allocations
        // can occur inside a replayed graph), so skip the ~0.6 ms
        // cudaMemGetInfo() driver ioctl on hot non-profiled replays.
        metrics.observed_device_delta =
            (ctx.graph.metrics.mode == 3 && !profile)
                ? ctx.metrics.prepare_device_delta
                : std::max(ctx.metrics.prepare_device_delta, ctx.device_delta());
        *result = metrics;
        if (graph_result) *graph_result = ctx.graph.metrics;
        error_text(graph_reason, graph_reason_size, ctx.graph.reason.c_str());
        if (arithmetic_error)
            throw std::runtime_error({error_expression});
        (void)ctx;
        {post_run}
        return 0;
    }} catch (const std::exception& e) {{
        cudaStreamSynchronize(ctx.stream);
        generativeqc_tensor::error_text(error, size, e.what()); return 1;
    }}
}}
extern "C" int resident_download(void* pointer, size_t slot, void* host, size_t bytes,
                                 char* error, size_t size) {{
    return generativeqc_resident::transfer(pointer, generativeqc_resident::resident_outputs,
                                     {len(outputs)}, slot, host, bytes,
                                     false, error, size);
}}
"""
