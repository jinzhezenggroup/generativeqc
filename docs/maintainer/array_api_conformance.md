# Array API conformance gate

The experimental public namespace `generativeqc.experimental.array_api` targets
Array API **2025.12**, with CPU eager execution, all thirteen standard dtypes and
both optional `linalg` and `fft` extensions. This is not a claim that the bounded
TensorIR compiler or native chemistry backends implement the entire standard.
See the [user contract](../user/experimental_array_api.md) and
[dispatch/ownership boundary](../developer/array_api_frontend.md).

## Reproduce qualification

`manifests/array_api_conformance.json` owns the suite/spec revisions and settings.
Use a clean upstream checkout with its specification submodule initialized:

```bash
git clone https://github.com/data-apis/array-api-tests.git /tmp/array-api-tests
git -C /tmp/array-api-tests checkout 6c0b59f9ecd654f0c356614f2e421c9993f676d2
git -C /tmp/array-api-tests submodule update --init
python -m pip install 'generativeqc[test,array-api-test]'
python tools/check_array_api_conformance.py /tmp/array-api-tests \
  --report /tmp/array-api-eager.json
PYTHONPATH=python python -m pytest -q tests/python/test_array_api*.py \
  tests/python/test_experimental_array_api.py
```

For an uninstalled source checkout, install NumPy >=2.1.3, array-api-compat >=1.15.0,
typing-extensions >=4.0
and the dependencies in the `test`/`array-api-test` extras without building the
chemistry library. Native compiler tests additionally require a C++ compiler
and sccache/ccache. The runner supplies the source `PYTHONPATH`. No GPU is used
by the eager gate or default local tests.

The optional `--report` uses `pytest-json-report` from the `array-api-test`
extra. The JSON receipt records the suite/spec pins, source revision and dirty
state in `python/`, `manifests/`, and `tools/`, dependency versions, and outcome
counts by upstream test module. CI retains one receipt per Python version.
The report does not treat a missing or skipped category as conformant.

The runner verifies both source revisions and clean tracked files, checks the
standard operation inventory against the pinned core and extension stubs,
selects 2025.12, runs 100 deterministic Hypothesis examples per property, removes
environment-based dtype/test exclusions, and supplies empty skip/xfail files.
There are no library-specific skips or expected failures; upstream tests may
skip conditions they cannot exercise, and `-rs` reports their reasons. No
extension, dtype or data-dependent-shape category is disabled. CI tests the
minimum NumPy release on Python 3.11 and current NumPy on Python 3.13.

## Acceptance boundary

An eager change must pass the complete upstream gate and local scientific
boundary regressions. Independent upstream value, shape, dtype, object protocol,
IEEE special-case and signature tests are the acceptance reference. NumPy and
array-api-compat are production eager dependencies, not conformance oracles.

Changes must also preserve exact scientific constants, finite compiled-domain
checks, TensorSpec identities, autodiff admission, and no implicit foreign-device
transfers. Eager support for integers, complex values, dynamic shapes or new
functions cannot authorize unsupported TensorIR/native lowering. Unsupported
capture raises instead of executing eager work during tracing.

## Compiler and autodiff gate

`tests/python/test_array_api_native_autodiff.py` qualifies native CPU forward,
combined energy/gradient, JVP and snapshot VJP. It disables reference execution
and AD entry points and checks analytic nonlinear derivatives, independently
contracted RHF Fock matrices, finite differences, cache reuse, domain separation
and fail-before-toolchain resource gates. This is separate from eager conformance.

CUDA planner/source and missing-toolchain tests need no GPU. Real-device tests
require `GENERATIVEQC_ARRAY_API_CUDA_TEST=1` inside a finite Slurm job on an
allowed node, preserving assigned device visibility. They are separate from
the CPU qualification claim.

Use `tests/python/test_array_api_native_cuda.py` for native float32/float64
joins and their first-order adjoints. Add
`GENERATIVEQC_ARRAY_API_DLPACK_TEST=1` with CuPy installed for the resident
same-device DLPack handoff gate (writer/receiver/resident stream ordering,
producer lifetime, exact layout/type rejection, and no host input staging).
Set `GENERATIVEQC_TENSOR_ARCH` to the allocated device's architecture when
running that gate.

`tests/python/test_array_api_linalg_capture.py` independently checks compiled
diagonal, trace and outer products (including first-order adjoints) with
`array-api-strict` and NumPy references; the same Slurm flag enables CUDA.
The host scientific suite uses pinned `array-api-strict==2.6.1`; its retained
pytest result records pass, skip and xfail outcomes by test node ID. Read
`capabilities()["standard_operation_matrix"]` for eager-only/unsupported entries
and per-operation capture/backend/AD qualifications. A false backend
qualification is not a claim that no Cartesian combination can lower.

## Endpoint timing

Run `PYTHONPATH=python python benchmarks/array_api_tensor_endpoint.py` for a
materializing native CPU TensorIR example. To measure the CUDA version, run the
same command through a finite Slurm allocation with `--backend cuda --cuda-arch`
set to the allocated target. Use `--output` for a raw JSON receipt outside
`benchmarks/results/`.

The receipt separates a fresh trace/bind, backend optimization, the actual JIT
compile/link call, an artifact-cold public call, and in-owner prepared public
calls. Cold includes planning, binding, device staging if applicable, execution
and publication; it uses an empty artifact directory without flushing the
compiler cache. Its instrumented subphases are not additive to cold. This
endpoint uses JIT, not AOT, and reports semantic work alongside NumPy-checked
values. It is not a speedup comparison or a substitute for measuring a complete
scientific method endpoint.
