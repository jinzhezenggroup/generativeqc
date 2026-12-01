# Decision: Keep public CUDA TensorIR JIT explicit and host-staged

Status: implemented
Date: 2026-12-02

## Decision

The public extension checks a strict-FP64, dense pointwise/reduction domain and
uses the canonical `TensorPlan`, CUDA emitter, artifact cache and `PreparedCuda`
owner. It does not call the Array API tracing or molecular runtime, introduce a
second compiler/executor, or become a dependency of built-in AOT methods (#2227).
The explicit `sm_120` target is also available to the device-free capability
query, which reports both the plan identity and the exact emitted source hash.
The local artifact key separately binds the compiler, generated source, static
data, architecture and dependency provenance. Runtime preparation binds a
visible device ordinal and an owned stream only on first execution.

Automatic device discovery during inspection, accepting foreign streams or
device arrays, and admitting the entire experimental CUDA backend would make
the public contract harder to qualify. Instead, admission fails closed and
`close()` releases the complete resident owner without invalidating the local
artifact. Use a trusted cache; artifacts are not portable plugins.

## Evidence

Slurm job 13025 on node3 (RTX 5090, NVIDIA driver 580.95.05, NVCC 13.0.88,
sccache 0.16.0) passed `test_slurm_public_cuda_primal_adjoint_and_artifact_replay`
and the existing FP32/FP64 Array API primal/derivative cases. The public
forward/adjoint gate uses the closed-form value and derivative of
`sum(exp(-x*x))`, tests non-contiguous host input, cache-hit replay without
compilation, changed coefficients/identity and explicit close. A separate
device-free run passed 22 tests with 7 opt-in GPU skips. The cache replay
still probes the configured toolchain for identity. No performance claim or
additional public architecture/precision qualification is made.
