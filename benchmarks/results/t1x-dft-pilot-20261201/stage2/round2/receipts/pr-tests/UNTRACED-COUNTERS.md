# Native selection readback on ordinary calls

The Addendum 12 demonstration used a per-call CUDA and progress trace wrapper.
The ordinary worker at `8619baf3` omitted all the selection fields below.
The native KS diagnostic already exposed an SCF tile size and a radial
route label. Neither reached the old record, and the radial label did
not identify the submitted Direct kernel or exact-DF replay.
[Addendum 12 demonstration](../packed-retained-modes/RESULTS.md)

| Count | Host fact now read by the ordinary worker |
| --- | --- |
| A, by radial owner | The prepared owner's executed storage enum and its compact-policy selection bit. An exact erf correction has no fitted erf storage enum. This distinguishes compact packing from an upstream streamed promotion. |
| B | The occupied spectral response returns the panel width after ledger or allocation retreat, and its compact-capacity selection bit. The report classifies a width above the incumbent 64 columns as engagement. |
| C | The actual SCF layout and stationary force tile, compact eligibility, force match and SCF descent below 8,192. The host counts the bound indexed FP64 provider on the physical XC submissions. It also reports eligible force tiles below 8,192. |
| DF exact erf | The fitted response-refusal decision, submitted exact erf actions and those that used the GPU-resident source lease. A call that used replay for only some actions is counted separately. |
| Direct geometry-only erf | The Direct dispatcher marks the action after the geometry-only Rys launch succeeds. Mixed and fully geometry-only calls are counted separately. |
| Occupied XC | The host counts provisional occupied-XC builds at submission. Fixed-density warm energy rebase counts separately and the report checks that physical XC builds plus rebases equal the worker's physical Fock count. |

The source is the eager device-fused path. The primary and radial owner
readback is in `src/dft/cuda_ks.cpp:3035–3050` at the A head and the
published fit selection is in `src/scf/fock_prepared.cpp:867`. The radial
submission is in `src/dft/cuda_ks.cpp:3751–3796` and the geometry launch
and completion bit are in `src/scf/cuda/direct_jk.cpp:2091–2106`.
At the B head, `src/scf/cuda/df_gradient_bridge.cu:1739,1827,1838` sizes
and retries the panel. The stationary host carries the final width in
`src/dft/cuda_stationary_controller.cpp:734` and
`src/methods/dft_method.cpp:3224–3228`. At the C head, the actual SCF
tile and descent are in `src/dft/cuda_ks.cpp:3035–3044`, the executed
provider and provisional counters in `src/dft/cuda_ks.cpp:3916–3956`,
the rebase increment in `src/dft/cuda_ks.cpp:3663–3665`, and the executed
force tile in `src/methods/dft_method.cpp:3218–3223`.

The optional selections use the existing scalar and batch diagnostic
readers and a versioned private copy-out. The worker copies that field
and the radial label in `describe()`, after `engine_interval`. The
registered eager, device-fused worker schedule can supply the native
readback. Opt-in captured or chunked schedules leave it unavailable.
For a B-parked build, the panel remains at the incumbent selection and
the optional B width is absent. Missing execution readback and failed
calls appear by ID. They contribute neither an engagement nor an observed
non-engagement.
[Worker](../../../../stream/dft_stream.py) ·
[Selection decoder](../../../../stream/ks_execution_readback.py) ·
[Report driver](../../notebook-prep/final-route-report.py)

## Trace behavior

`runtime::cuda_trace::trace_counter` calls the host progress hook and
tests the thread-local active trace pointer. With both trace destinations
unset it does no counter accumulation or device synchronization.
`TraceOperation` returns before allocating state or issuing any CUDA
calls in that case. An explicitly set progress destination activates
instrumentation even if the CUDA trace destination is empty. Active
regions may record events and synchronize outside capture. See
`src/runtime/cuda_component_trace.cpp:106–146,249–325` and
`src/runtime/df_progress_trace.hpp:60–68`.

The diagnostic census used in attribution is a separate effect of
enabling tracing. The Direct MD-J predicate requires a null census in
`src/scf/cuda/direct_jk.cpp:1940–1945`. The attribution plan records
added census atomics. The new execution readback uses existing prepared
objects, bound launches and plain host counters. It adds no device
kernel, fence, event or synchronization. Both trace destinations stay
unset for the final measurement and its counts come from the original
records.
[Attribution plan](../../../round2-design/PLAN-s2r2.md)

## CPU demonstration

The host fixture projects the archived four fitted tune calls at each
grid into the new worker schema. The ordinary report path recovered all
shared Addendum 12 counts. Each level has four observed calls, 49
physical Fock and indexed XC builds, 25 provisional occupied-XC builds
and zero warm energy rebases. Separate synthetic rows exercise exact
replay, Direct geometry-only Rys, a compact tile descent, a warm rebase,
unavailable selection metadata and a failed endpoint. The fixture checks
the report, schema and inventory logic. The final-master gate worker is
the device check of native field population.
[Fixture program](check-worker-readback.py) · [Report output](worker-host-fixture.json) ·
[qz command receipt](pilot-readback.txt)
