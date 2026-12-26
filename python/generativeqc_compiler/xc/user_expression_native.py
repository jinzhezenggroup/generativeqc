"""Scalar emission and artifact compilation; execution has a separate owner."""

from __future__ import annotations

from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.native_runtime import compile_runtime
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.common.source_cache import cache_source
from generativeqc_compiler.dft.xc_point_cuda import (
    emit_automatic_point_kernel,
    emit_device_point_value,
    emit_point_traversal,
    emit_stationary_point_kernel,
)
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .user_expression import require_physical_domain
from .user_expression_program import MAX_POINTS, UserExpressionProgram

if TYPE_CHECKING:
    from generativeqc_compiler.common.cuda_runtime import CudaArtifact

MAX_SOURCE_BYTES = 262144
RUNTIME_HEADER = "src/dft/xc_user_expression_point.hpp"
KS_RUNTIME_HEADERS = (
    "src/dft/xc_user_expression_ks_point.hpp",
    "src/dft/semilocal_point_value.hpp",
)


def _scalar_body(program: UserExpressionProgram) -> list[str]:
    """Emit the same ordered derivative rows for point and molecular consumers."""
    graph, roots = program.scalar_graph()
    graph, roots = graph.lower_rational_powers(roots)
    emitter = ScalarCEmitter(
        graph,
        {key: f"rho[{i}]" for i, key in enumerate(program.features)},
        coalesce_branches=True,
    )
    emitter.emit(roots)
    # A reciprocal or other downstream operation may hide an overflow. The
    # bounded nonpolynomial grammar checks every reachable FP64 intermediate.
    checks = []
    if program.expression.language == "semilocal":
        checks = [
            f"    if (!std::isfinite({emitter.names[index]})) "
            "{ values[0] = std::numeric_limits<double>::quiet_NaN(); return; }"
            for index in graph.topological_order(roots)
            if graph.nodes[index].operation not in ("constant", "variable")
        ]
    return [
        *emitter.lines,
        *checks,
        *(
            f"    values[{row}] = {emitter.reference(root)};"
            for row, root in enumerate(roots)
        ),
    ]


def emit_native(program: UserExpressionProgram) -> tuple[str, dict]:
    """Emit canonical scalar roots into the independently owned point runtime."""
    if type(program) is not UserExpressionProgram:
        raise TypeError("native expression requires UserExpressionProgram")
    lines = [
        "// Generated user XC scalar program; no Libxc or SCF admission.",
        '#include "xc_user_expression_point.hpp"',
        'extern "C" int xc_user_expression(const double* input, size_t input_count, double* output, size_t output_count, size_t npoint) noexcept {',
        f"  return generativeqc::dft::user_expression::points<{len(program.features)}, {len(program.outputs)}, {MAX_POINTS}>(",
        "      input, input_count, output, output_count, npoint,",
        "      [](const double* rho, double* values) noexcept {",
        *_scalar_body(program),
        "  });",
        "}",
        "",
    ]
    source = "\n".join(lines)
    if len(source.encode()) > MAX_SOURCE_BYTES:
        raise ValueError("native expression exceeds source budget")
    header = asset_path(RUNTIME_HEADER).read_text(encoding="utf-8")
    return source, {
        "schema": "generativeqc.xc-expression-native.v3",
        "program": program.to_payload(),
        "source_sha256": sha256(source.encode()).hexdigest(),
        "runtime_headers": {RUNTIME_HEADER: sha256(header.encode()).hexdigest()},
        "max_source_bytes": MAX_SOURCE_BYTES,
    }


def _validate_molecular_program(program: UserExpressionProgram) -> None:
    """A molecular formula must have vacuum energy zero and finite derivatives."""
    graph, roots = program.scalar_graph()
    if program.expression.language == "semilocal":
        require_physical_domain(graph, roots, program.features)
    vacuum = dict.fromkeys(program.features, 0.0)
    if graph.evaluate(roots[0], vacuum) != 0.0:
        raise ValueError("molecular user XC energy density must vanish at vacuum")
    if not all(isfinite(graph.evaluate(root, vacuum)) for root in roots[1:]):
        raise ValueError("molecular user XC derivatives must be finite at vacuum")


def _lda_response_source(program: UserExpressionProgram) -> list[str]:
    """Emit ordered, nonsingular order-two rho derivatives for the native owner."""
    if program.order != 2 or program.expression.ingredients != ("rho",):
        raise ValueError("molecular XC response requires order-two LDA")
    if program.expression.language != "polynomial":
        raise ValueError(
            "molecular XC response requires a smooth bounded LDA polynomial"
        )
    graph, roots = program.scalar_graph()
    require_physical_domain(graph, roots, program.features)
    _validate_molecular_program(program)
    return [
        'extern "C" bool xc_user_expression_lda_response_v1(',
        "    const double rho[2], double output[6]) noexcept {",
        "  if (!rho || !output || !std::isfinite(rho[0]) || !std::isfinite(rho[1]) ||",
        "      rho[0] < 0.0 || rho[1] < 0.0) return false;",
        "  double values[6]{};",
        *_scalar_body(program),
        "  for (unsigned row = 0; row != 6; ++row)",
        "    if (!std::isfinite(values[row])) return false;",
        "  for (unsigned row = 0; row != 6; ++row) output[row] = values[row];",
        "  return true;",
        "}",
    ]


def compile_ks_point(
    program: UserExpressionProgram,
    *,
    compiler: CppCompilerAdapter,
    cache: str | Path,
    response: UserExpressionProgram | None = None,
) -> CudaArtifact:
    """Build an explicit CPU point artifact with an optional LDA response leaf."""
    if type(program) is not UserExpressionProgram or program.order != 1:
        raise TypeError("KS requires an order-one user-expression program")
    if not isinstance(compiler, CppCompilerAdapter):
        raise TypeError("KS requires a C++ compiler adapter")
    _validate_molecular_program(program)
    if (
        response is not None
        and response.expression.identity != program.expression.identity
    ):
        raise ValueError(
            "molecular XC response expression identity differs from the SCF point"
        )
    response_source = _lda_response_source(response) if response is not None else []
    mask = {2: 1, 5: 7, 7: 15}[len(program.features)]
    source = "\n".join(
        [
            '#include "xc_user_expression_ks_point.hpp"',
            'extern "C" const char* xc_user_expression_identity_v1() noexcept {',
            f'  return "{program.expression.identity}";',
            "}",
            f'extern "C" unsigned xc_user_expression_ingredients_v1() noexcept {{ return {mask}; }}',
            'extern "C" generativeqc::dft::SemilocalPointValue',
            "xc_user_expression_point_v1(const double rho[2], const double (&gradient)[2][3],",
            "                            const double tau[2]) noexcept {",
            f"  return generativeqc::dft::user_expression::ks_point<{mask}>(",
            "      rho, gradient, tau, [](const double* rho, double* values) noexcept {",
            *_scalar_body(program),
            "  });",
            "}",
            *response_source,
            "",
        ]
    )
    if len(source.encode()) > MAX_SOURCE_BYTES:
        raise ValueError("KS expression exceeds source budget")
    cache = Path(cache).resolve()
    headers = {
        Path(name).name: asset_path(name).read_text(encoding="utf-8")
        for name in KS_RUNTIME_HEADERS
    }
    source_hash = sha256(source.encode()).hexdigest()
    header_hashes = {
        name: sha256(text.encode()).hexdigest() for name, text in headers.items()
    }
    directory = cache / "source" / canonical_hash((source_hash, header_hashes))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "xc_user_expression_ks_v1.cpp"
    cache_source(path, source)
    for name, text in headers.items():
        cache_source(directory / name, text)
    artifact = compile_runtime(
        compiler,
        cache,
        path,
        headers=tuple(directory / name for name in headers),
        options=("-ffp-contract=off",),
    )
    identity = artifact.metadata["identity"]
    if identity["source"] != source_hash or identity["headers"] != header_hashes:
        raise ValueError("KS source/header identity mismatch")
    if file_hash(artifact.library) != artifact.metadata["binary_sha256"]:
        raise ValueError("KS binary identity mismatch")
    return artifact


def compile_ks_cuda_point(
    program: UserExpressionProgram, *, compiler: CudaCompilerAdapter, cache: str | Path
) -> CudaArtifact:
    """Explicitly build a strict-FP64 semilocal producer for borrowed native tiles."""
    if type(program) is not UserExpressionProgram or program.order != 1:
        raise TypeError("CUDA KS requires an order-one user-expression program")
    if not isinstance(compiler, CudaCompilerAdapter):
        raise TypeError("CUDA user XC requires a CUDA compiler adapter")
    _validate_molecular_program(program)
    expression = program.expression.identity
    architecture = compiler.target.architecture
    mask, terms = {2: (1, 1), 5: (7, 4), 7: (15, 5)}[len(program.features)]
    evaluator = "\n".join(
        [
            "struct Point {",
            "  __device__ static DevicePointValue physical_point(I, const double rho[2],",
            "      const double (&gradient)[2][3], const double tau[2], double, double) {",
            f"    const auto value = user_expression::ks_point<{mask}>(rho, gradient, tau,",
            "        [](const double* rho, double* values) {",
            *_scalar_body(program),
            "        });",
            "    DevicePointValue result;",
            "    result.energy = value.energy;",
            "    for (unsigned spin = 0; spin < 2; ++spin) {",
            "      result.rho[spin] = value.rho[spin];",
            "      result.kinetic[spin] = value.kinetic[spin];",
            "      for (unsigned axis = 0; axis < 3; ++axis)",
            "        result.gradient[spin][axis] = value.gradient[spin][axis];",
            "    }",
            "    result.valid = isfinite(value.energy);",
            "    return result;",
            "  }",
            "};",
        ]
    )
    source = "\n".join(
        [
            '#include "dft/cuda_xc_point_program.hpp"',
            '#include "dft/xc_user_expression_ks_abi.hpp"',
            '#include "dft/xc_user_expression_ks_point.hpp"',
            "#include <limits>",
            "#include <stdexcept>",
            "namespace generativeqc::dft { namespace {",
            "using I = std::int64_t;",
            emit_device_point_value(shared=True),
            "__device__ inline double finite(double value, int* error, int code) {",
            "  if (!isfinite(value)) atomicCAS(error, 0, code + 1);",
            "  return value;",
            "}",
            evaluator,
            emit_point_traversal(),
            emit_automatic_point_kernel(),
            emit_stationary_point_kernel(),
            f'''
void launch(cudaStream_t stream, const double* features, const double* weights,
            std::size_t count, std::size_t spins, double* coefficients,
            double* totals, int* error, std::uint32_t functional,
            double exchange_scale, double correlation_scale, const double* delta) {{
  if (functional != user_expression::kFunctionalCode || delta ||
      (spins != 1 && spins != 2) || count > std::numeric_limits<int>::max() ||
      exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("incompatible user CUDA XC point binding");
  if (!count) return;
  automatic_evaluate_points<{terms}, false, Point><<<(count + 127) / 128, 128, 0, stream>>>(
      features, weights, count, spins, coefficients, totals, error,
      functional, exchange_scale, correlation_scale, count);
}}
void launch_stationary(cudaStream_t stream, const double* features, std::size_t count,
                        std::size_t spins, DevicePointValue* output, int* error,
                        const int* producer_error) {{
  if ((spins != 1 && spins != 2) || !count || !features || !output || !error ||
      count > std::numeric_limits<int>::max())
    throw std::invalid_argument("incompatible user CUDA XC stationary tile");
  stationary_evaluate_points<{terms}, Point><<<(count + 127) / 128, 128, 0, stream>>>(
      features, count, output, error, producer_error);
}}
}}
extern "C" const CudaXcPointProgram* xc_user_expression_cuda_point_v1() noexcept {{
  static const CudaXcPointProgram program{{
    "user-expression CUDA semilocal", "{expression}", "@source_identity@",
    user_expression::kFunctionalCode, {mask}, user_expression::kDomainVersion, {terms},
    launch, nullptr, {{}}, "{expression}", nullptr, launch_stationary}};
  return &program;
}}
extern "C" const char* xc_user_expression_cuda_target_v1() noexcept {{ return "{architecture}"; }}
}}
''',
        ]
    )
    if len(source.encode()) > MAX_SOURCE_BYTES:
        raise ValueError("CUDA KS expression exceeds source budget")
    inputs = (
        *KS_RUNTIME_HEADERS,
        "src/dft/xc_user_expression_ks_abi.hpp",
        "src/dft/cuda_xc_point_program.hpp",
        "src/dft/cuda_xc_point_value.hpp",
        "src/dft/xc_capabilities.hpp",
    )
    headers = {
        name.removeprefix("src/"): asset_path(name).read_text(encoding="utf-8")
        for name in inputs
    }
    header_hashes = {
        name: sha256(text.encode()).hexdigest() for name, text in headers.items()
    }
    source = source.replace(
        "@source_identity@", canonical_hash((source, header_hashes))
    )
    source_hash = sha256(source.encode()).hexdigest()
    cache = Path(cache).resolve()
    directory = cache / "source" / canonical_hash((source_hash, header_hashes))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "xc_user_expression_cuda_v1.cu"
    cache_source(path, source)
    for name, text in headers.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        cache_source(directory / name, text)
    artifact = compile_runtime(
        compiler,
        cache,
        path,
        headers=tuple(directory / name for name in headers),
        options=(
            "--fmad=false",
            "--expt-relaxed-constexpr",
            "--cudart=shared",
            f"-I{directory}",
        ),
    )
    identity = artifact.metadata["identity"]
    if identity["source"] != source_hash or identity["headers"] != header_hashes:
        raise ValueError("CUDA KS source/header identity mismatch")
    return artifact


def compile_native(
    program: UserExpressionProgram, *, compiler: CppCompilerAdapter, cache: str | Path
) -> CudaArtifact:
    """Compile and verify an artifact without loading a native library.

    Stage the checked runtime header beside generated source so compiler artifact
    identity uses the same relative header name for checkout and installed use.
    A stale or altered staged source/header is rejected, never silently repaired.
    """
    if not isinstance(compiler, CppCompilerAdapter):
        raise TypeError("native expression requires CppCompilerAdapter")
    source, metadata = emit_native(program)
    header = asset_path(RUNTIME_HEADER).read_text(encoding="utf-8")
    if (
        sha256(header.encode()).hexdigest()
        != metadata["runtime_headers"][RUNTIME_HEADER]
    ):
        raise ValueError("native expression runtime header changed during preparation")
    cache = Path(cache).resolve()
    directory = cache / "source" / canonical_hash(metadata)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "xc_user_expression.cpp"
    staged_header = directory / "xc_user_expression_point.hpp"
    cache_source(path, source)
    cache_source(staged_header, header)
    artifact = compile_runtime(
        compiler, cache, path, headers=(staged_header,), options=("-ffp-contract=off",)
    )
    identity = artifact.metadata["identity"]
    if identity["source"] != metadata["source_sha256"] or identity["headers"] != {
        staged_header.name: metadata["runtime_headers"][RUNTIME_HEADER]
    }:
        raise ValueError("native expression source/header identity mismatch")
    if file_hash(artifact.library) != artifact.metadata["binary_sha256"]:
        raise ValueError("native expression binary identity mismatch")
    return artifact
