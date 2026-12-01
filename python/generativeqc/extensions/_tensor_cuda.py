"""Admission and lifetime for the public, explicit TensorIR CUDA extension."""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from generativeqc_compiler.common.cuda_runtime import CudaArtifact
    from generativeqc_compiler.tensor import Program
    from generativeqc_compiler.tensor.cuda_plan import TensorPlan

_OPERATIONS = frozenset(
    {"input", "constant", "add", "multiply", "exp", "reduce", "broadcast"}
)


def plan_public_cuda(
    program: Program,
    cuda_arch: str | None,
    *,
    max_bytes: int,
    max_work: int,
    max_nodes: int,
) -> tuple[TensorPlan, dict[str, int]]:
    """Apply public-domain restrictions before invoking the canonical planner."""
    from generativeqc_compiler.common.cuda_target import cuda_target_info
    from generativeqc_compiler.tensor.cuda_plan import plan_cuda
    from generativeqc_compiler.tensor.types import checked_size

    if cuda_arch != "sm_120":
        raise ValueError("public CUDA TensorIR JIT requires cuda_arch='sm_120'")
    checked_size(max_nodes, "max_nodes")
    checked_size(max_work, "max_work")
    checked_size(max_bytes, "max_bytes")
    if "precision_execution" in program.provenance:
        raise ValueError("public CUDA TensorIR requires the default strict FP64 policy")
    if len(program.live_nodes) > max_nodes:
        raise ValueError("CUDA program exceeds node budget")
    for node in program.live_nodes:
        if node.op not in _OPERATIONS:
            raise ValueError(f"unsupported public CUDA TensorIR operation: {node.op}")
        if node.spec.dtype != "float64" or 0 in node.spec.shape:
            raise ValueError(
                "public CUDA TensorIR requires dense nonempty FP64 tensors"
            )
    plan = plan_cuda(program, cuda_target_info(cuda_arch), max_bytes=max_bytes)
    node_count = len(plan.program.live_nodes)
    work = plan.estimated_flops + sum(step.node.spec.size for step in plan.steps)
    if node_count > max_nodes or work > max_work:
        raise ValueError("CUDA program exceeds planned node or work budget")
    return plan, {
        "node_count": node_count,
        "estimated_work": work,
        "device_bytes": plan.device_bytes,
        "host_bytes": plan.host_bytes,
        "peak_bytes": plan.peak_bytes,
    }


def describe_public_cuda_source(plan: TensorPlan) -> str:
    """Hash the canonical, external-static-data source used by the CUDA JIT."""
    from generativeqc_compiler.common.provenance import canonical_hash
    from generativeqc_compiler.tensor.cuda_emit import emit_cuda

    return canonical_hash(emit_cuda(plan, embed_static_data=False))


def build_public_cuda(
    plan: TensorPlan,
    resources: dict[str, int],
    *,
    compiler: str | Path | None,
    cache: Path,
    compile_timeout: float,
    device: int,
) -> _CudaTensorProgram:
    """Build or replay a verified artifact without creating a CUDA context."""
    from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generativeqc_compiler.common.provenance import find_nvcc
    from generativeqc_compiler.tensor.cuda_execute import compile_cuda

    # These global NVCC overrides could replace the fixed arithmetic or target
    # switches of the qualified public slice (even if recorded in the key).
    if any(
        os.environ.get(name) for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
    ):
        raise ValueError("public CUDA TensorIR disallows NVCC flag overrides")
    nvcc = find_nvcc() if compiler is None else shutil.which(str(compiler))
    if nvcc is None:
        raise RuntimeError("target='cuda' requires an available NVCC toolchain")
    adapter = CudaCompilerAdapter(Path(nvcc).absolute(), plan.target, compile_timeout)
    artifact = compile_cuda(plan, adapter, cache)
    return _CudaTensorProgram(plan, artifact, resources, device)


class _CudaTensorProgram:
    """Prepare a native stream on first execution, never during compilation."""

    def __init__(
        self,
        plan: TensorPlan,
        artifact: CudaArtifact,
        resources: dict[str, int],
        device: int,
    ) -> None:
        self.identity = plan.identity
        self.cuda_arch = plan.target.architecture
        self.artifact = artifact
        self.resources = resources
        self._plan = plan
        self.device = device
        self._prepared: Any = None
        self._closed = False
        self._lock = threading.Lock()

    def execute(self, feeds: Any) -> Any:
        from generativeqc_compiler.tensor.cuda_execute import PreparedCuda

        from generativeqc._cuda_runtime import preload_cuda_runtime_libraries

        with self._lock:
            if self._closed:
                raise RuntimeError("compiled CUDA tensor program is closed")
            if self._prepared is None:
                preload_cuda_runtime_libraries()
                self._prepared = PreparedCuda(
                    self._plan, self.artifact, device=self.device
                )
            return self._prepared.execute(feeds).outputs

    def close(self) -> None:
        with self._lock:
            if self._prepared is not None:
                self._prepared.close()
                self._prepared = None
            self._closed = True
