"""Offline Array API -> TensorIR -> CUDA / CPU / WASM / WebGPU AOT compiler pipeline for MLIPs."""

from __future__ import annotations

from generative_compiler.mlip.array_api_trace import (
    ArrayApiTracer as ArrayApiTracer,
)
from generative_compiler.mlip.array_api_trace import (
    TracedMlipProgram as TracedMlipProgram,
)
from generative_compiler.mlip.array_api_trace import (
    build_edge_energy_and_grad_program as build_edge_energy_and_grad_program,
)
from generative_compiler.mlip.array_api_trace import (
    build_energy_and_forces_program as build_energy_and_forces_program,
)
from generative_compiler.mlip.array_api_trace import (
    build_hvp_program as build_hvp_program,
)
from generative_compiler.mlip.cuda_export import (
    MlipCudaArtifact as MlipCudaArtifact,
)
from generative_compiler.mlip.cuda_export import (
    compile_mlip_cuda_bundle as compile_mlip_cuda_bundle,
)
from generative_compiler.mlip.cuda_export import (
    export_dpa4c_cuda as export_dpa4c_cuda,
)
from generative_compiler.mlip.cuda_export import (
    export_mlip_cuda as export_mlip_cuda,
)
from generative_compiler.mlip.spec import (
    EdgeGraphInputs as EdgeGraphInputs,
)
from generative_compiler.mlip.spec import (
    MlipModelSpec as MlipModelSpec,
)
from generative_compiler.mlip.spec import (
    list_mlip_frontends as list_mlip_frontends,
)
from generative_compiler.mlip.spec import (
    load_and_trace_mlip as load_and_trace_mlip,
)
from generative_compiler.mlip.spec import (
    register_mlip_frontend as register_mlip_frontend,
)
from generative_compiler.mlip.spec import (
    trace_edge_mlip as trace_edge_mlip,
)
from generative_compiler.mlip.wasm_export import (
    Dpa4WasmArtifact as Dpa4WasmArtifact,
)
from generative_compiler.mlip.wasm_export import (
    MlipWasmArtifact as MlipWasmArtifact,
)
from generative_compiler.mlip.wasm_export import (
    compile_dpa4_wasm_bundle as compile_dpa4_wasm_bundle,
)
from generative_compiler.mlip.wasm_export import (
    compile_mlip_wasm_bundle as compile_mlip_wasm_bundle,
)
from generative_compiler.mlip.wasm_export import (
    export_traced_mlip_bundle as export_traced_mlip_bundle,
)

from .frontends.deepmd import (
    LoadedDpa4Model as LoadedDpa4Model,
)
from .frontends.deepmd import (
    export_dpa3_checkpoint as export_dpa3_checkpoint,
)
from .frontends.deepmd import (
    export_dpa4_checkpoint as export_dpa4_checkpoint,
)
from .frontends.deepmd import (
    load_dpa3_dpmodel as load_dpa3_dpmodel,
)
from .frontends.deepmd import (
    load_dpa4_dpmodel as load_dpa4_dpmodel,
)
from .frontends.deepmd import (
    trace_dpa3_model as trace_dpa3_model,
)
from .frontends.deepmd import (
    trace_dpa4_model as trace_dpa4_model,
)
from .frontends.deepmd import (
    trace_dpa4c_model as trace_dpa4c_model,
)
