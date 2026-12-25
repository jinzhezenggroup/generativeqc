"""Development TensorIR: typed equations, CPU execution, replay, and AD.

Integral operators remain in generativeqc_compiler.integral.  This package supplies primitive
JVP/VJP rules, demand-driven derivative programs, packed-layout adjoints, and
plans for the existing CUDA lowering path; it supplies no CCSD method or
complete solver.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from generativeqc_compiler.common.layout import DenseLayout
from generativeqc_compiler.common.materialization import MaterializationRuleRequest

from .ad_program import (
    GENERATION_VERSION,
    JVPProgram,
    VJPProgram,
    linearize,
    transpose_program,
)
from .affine_passes import (
    AFFINE_BASELINE_POLICY,
    AFFINE_SCHEDULE_PASSES,
    AFFINE_STANDARD_CUDA_POLICY,
    AFFINE_STANDARD_HOST_POLICY,
    AffineArenaPlan,
    AffineArenaSlot,
    AffineProgramSchedule,
    AffineSchedulePolicy,
    AffineTargetConfig,
    AoAdjointTileGroup,
    AoAdjointTileSpec,
    CooperativeReductionSpec,
    EpilogueSplitSpec,
    MatrixTileSpec,
    plan_affine_schedule,
)
from .batch_schedule import (
    BATCH_SCHEDULE_SCHEMA,
    BatchScheduleIR,
    RaggedStepSchedule,
    analyze_batch_schedule,
)
from .complex_lowering import (
    combine_complex_outputs,
    lower_complex_to_real,
    split_complex_feeds,
)
from .complexity import (
    ComplexityEntry,
    ComplexityMonomial,
    ComplexityReport,
    NodeComplexity,
    analyze_complexity,
    node_complexity,
    reassociate_einsums,
)
from .domain_ir import (
    BlockSparseSpec,
    RaggedAxisSpec,
    block_sparse_from_ao_grid_layout,
    block_sparse_from_screened_pairs,
    csr_offsets_from_sorted_groups,
    ragged_axis_from_segment_sizes,
)
from .fusion import (
    FUSIBLE_ELEMENTWISE_OPS,
    ElementwiseFusionPlan,
    FusedElementwiseGroup,
    plan_elementwise_fusion,
)
from .indexed_layout import IndexedTensorLayout
from .ir import (
    PRIMITIVES,
    Node,
    add,
    atan2,
    broadcast,
    cast,
    compare,
    complex_compose,
    conjugate,
    constant,
    cos,
    cubic_spline_1d,
    divide,
    einsum,
    exp,
    gather,
    grouped_einsum,
    imag_part,
    indexed_gather,
    input_tensor,
    log,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    power,
    real_part,
    reduce_sum,
    reshape,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    sqrt,
    stop_gradient,
    tanh,
    transpose,
    where,
)
from .materialization import (
    MaterializationDecision,
    MaterializationFootprint,
    MaterializationPlan,
    materialization_footprint,
    plan_materializations,
)
from .optimize import PASSES, optimize, prepare_for_backend, rewrite
from .precision import (
    CastBoundary,
    PrecisionDirective,
    PrecisionSchedule,
    ValuePrecision,
    conservative_precision_variants,
    describe_precision,
    lower_precision,
)
from .program import Program
from .scf import (
    SCF_TENSOR_VERSION,
    density_program,
    diis_extrapolation_program,
    diis_gram_program,
    diis_new_row_program,
    energy_program,
    fock_composition_program,
    hf_force_program,
    weighted_density_program,
)
from .types import Index, IndexSpace, Symmetry, TensorSpec

if TYPE_CHECKING:
    from .autodiff import (
        AD_PRIMITIVES,
        AD_RULE_VERSION,
        AD_RULES,
        DotTestResult,
        JVPResult,
        VJPResult,
        capabilities,
        dot_test,
        jvp,
        vjp,
    )
    from .interpreter import Execution, execute
    from .packing import PackedLayout


# Keep compiler/codegen-only imports dependency-light.  NumPy-backed reference
# execution, AD, and packing remain available through the public
# package API but load only when a caller actually asks for them.
_LAZY_EXPORTS = {
    "AD_PRIMITIVES": ("autodiff", "AD_PRIMITIVES"),
    "AD_RULE_VERSION": ("autodiff", "AD_RULE_VERSION"),
    "AD_RULES": ("autodiff", "AD_RULES"),
    "DotTestResult": ("autodiff", "DotTestResult"),
    "JVPResult": ("autodiff", "JVPResult"),
    "VJPResult": ("autodiff", "VJPResult"),
    "capabilities": ("autodiff", "capabilities"),
    "dot_test": ("autodiff", "dot_test"),
    "jvp": ("autodiff", "jvp"),
    "vjp": ("autodiff", "vjp"),
    "Execution": ("interpreter", "Execution"),
    "execute": ("interpreter", "execute"),
    "PackedLayout": ("packing", "PackedLayout"),
    "compile_dynamic_program": ("dynamic_compile", "compile_dynamic_program"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value


__all__ = [
    "AD_PRIMITIVES",
    "AD_RULES",
    "AD_RULE_VERSION",
    "AFFINE_BASELINE_POLICY",
    "AFFINE_SCHEDULE_PASSES",
    "AFFINE_STANDARD_CUDA_POLICY",
    "AFFINE_STANDARD_HOST_POLICY",
    "BATCH_SCHEDULE_SCHEMA",
    "FUSIBLE_ELEMENTWISE_OPS",
    "GENERATION_VERSION",
    "PASSES",
    "PRIMITIVES",
    "SCF_TENSOR_VERSION",
    "AffineArenaPlan",
    "AffineArenaSlot",
    "AffineProgramSchedule",
    "AffineSchedulePolicy",
    "AffineTargetConfig",
    "AoAdjointTileGroup",
    "AoAdjointTileSpec",
    "BatchScheduleIR",
    "BlockSparseSpec",
    "CastBoundary",
    "ComplexityEntry",
    "ComplexityMonomial",
    "ComplexityReport",
    "CooperativeReductionSpec",
    "DenseLayout",
    "DotTestResult",
    "ElementwiseFusionPlan",
    "EpilogueSplitSpec",
    "Execution",
    "FusedElementwiseGroup",
    "Index",
    "IndexSpace",
    "IndexedTensorLayout",
    "JVPProgram",
    "JVPResult",
    "MaterializationDecision",
    "MaterializationFootprint",
    "MaterializationPlan",
    "MaterializationRuleRequest",
    "MatrixTileSpec",
    "Node",
    "NodeComplexity",
    "PackedLayout",
    "PrecisionDirective",
    "PrecisionSchedule",
    "Program",
    "RaggedAxisSpec",
    "RaggedStepSchedule",
    "Symmetry",
    "TensorSpec",
    "VJPProgram",
    "VJPResult",
    "ValuePrecision",
    "add",
    "analyze_batch_schedule",
    "analyze_complexity",
    "atan2",
    "block_sparse_from_ao_grid_layout",
    "block_sparse_from_screened_pairs",
    "broadcast",
    "capabilities",
    "cast",
    "combine_complex_outputs",
    "compare",
    "compile_dynamic_program",
    "complex_compose",
    "conjugate",
    "conservative_precision_variants",
    "constant",
    "cos",
    "csr_offsets_from_sorted_groups",
    "cubic_spline_1d",
    "density_program",
    "describe_precision",
    "diis_extrapolation_program",
    "diis_gram_program",
    "diis_new_row_program",
    "divide",
    "dot_test",
    "einsum",
    "energy_program",
    "execute",
    "exp",
    "fock_composition_program",
    "gather",
    "grouped_einsum",
    "hf_force_program",
    "imag_part",
    "indexed_gather",
    "input_tensor",
    "jvp",
    "linearize",
    "log",
    "logical_and",
    "logical_not",
    "logical_or",
    "lower_complex_to_real",
    "lower_precision",
    "materialization_footprint",
    "multiply",
    "node_complexity",
    "optimize",
    "plan_affine_schedule",
    "plan_elementwise_fusion",
    "plan_materializations",
    "power",
    "prepare_for_backend",
    "ragged_axis_from_segment_sizes",
    "real_part",
    "reassociate_einsums",
    "reduce_sum",
    "reshape",
    "rewrite",
    "runtime_cartesian_scatter_add",
    "runtime_cartesian_select",
    "runtime_indexed_max",
    "runtime_indexed_scatter_add",
    "runtime_indexed_select",
    "runtime_segment_broadcast",
    "runtime_segment_sum",
    "scaled_bilinear",
    "scatter_add",
    "segment_sum",
    "sin",
    "slice_tensor",
    "split_complex_feeds",
    "sqrt",
    "stop_gradient",
    "tanh",
    "transpose",
    "transpose_program",
    "vjp",
    "weighted_density_program",
    "where",
]
