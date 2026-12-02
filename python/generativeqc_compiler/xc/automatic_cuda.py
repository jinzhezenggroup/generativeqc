"""Bind automatic point mathematics to the existing CUDA tile traversal.

These are compiler products, not backend admission, installed AOT bundles or a
new cache owner. Native preparation must bind lifetime, target and resource facts
before accepting their launchers. Ordinary execution never invokes this emitter
or NVCC; qualification probes may compile its products explicitly.
"""

from dataclasses import dataclass

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft.xc_point_cuda import (
    emit_automatic_point_kernel,
    emit_device_point_value,
    emit_equal_spin_point_selector,
    emit_point_traversal,
    emit_stationary_point_kernel,
)

from .automatic_point import (
    AUTOMATIC_POINT_LAYOUTS,
    AutomaticPointSource,
    emit_automatic_point,
)
from .automatic_semilocal import automatic_functional_code
from .density_work import DENSITY_WORK_DOMAIN, DENSITY_WORK_DOMAIN_VERSION
from .libxc_work import LIBXC_WORK_DOMAIN, LIBXC_WORK_DOMAIN_VERSION


@dataclass(frozen=True)
class AutomaticCudaPointProvider:
    """Static provider plus the shared physical-spin/channel-major tile ABI."""

    point: AutomaticPointSource
    provider_name: str
    feature_terms: int
    source: str
    restricted: AutomaticPointSource
    # A parameter registration can be energy-only. An execution key binds its
    # shared worker independently of the unchanged canonical science identity.
    stationary_launcher: bool = True
    executable_identity: str | None = None

    def __post_init__(self) -> None:
        """Reject stale or relabeled workers before constructing a descriptor."""
        expected_spin = "unpolarized" if self.feature_terms == 1 else "polarized"
        expected_features = ("rho",) if self.feature_terms == 1 else self.point.features
        expected_domain = (
            DENSITY_WORK_DOMAIN if self.feature_terms == 1 else LIBXC_WORK_DOMAIN
        )
        expected_version = (
            DENSITY_WORK_DOMAIN_VERSION
            if self.feature_terms == 1
            else LIBXC_WORK_DOMAIN_VERSION
        )
        if (
            self.point.backend != "cuda"
            or self.point.spin != "polarized"
            or self.point.ingredient_mask
            != AUTOMATIC_POINT_LAYOUTS.get(self.point.features)
            or self.point.domain != expected_domain
            or self.point.domain_version != expected_version
            or self.point.ingredient_mask != {1: 1, 4: 7, 5: 15}.get(self.feature_terms)
            or self.point.outputs
            != ((), *((index,) for index in range(len(self.point.features))))
            or self.restricted.backend != "cuda"
            or self.restricted.spin != expected_spin
            or self.restricted.features != expected_features
            or self.restricted.name != self.point.name
            or self.restricted.domain != self.point.domain
            or self.restricted.domain_version != self.point.domain_version
            or self.restricted.ingredient_mask != self.point.ingredient_mask
            or self.feature_terms != {2: 1, 5: 4, 7: 5}.get(len(self.point.features))
            or self.restricted.outputs
            != ((), *((index,) for index in range(len(expected_features))))
        ):
            raise ValueError("incompatible automatic CUDA restricted layout binding")

    @property
    def expression_identity(self) -> str:
        """Bind both explicit spin contracts within the unchanged native ABI."""
        return canonical_hash(
            {
                "schema": "generativeqc.automatic-cuda-point-mathematics.v1",
                "polarized": self.point.mathematical_contract,
                "restricted": self.restricted.mathematical_contract,
            }
        )

    @property
    def namespace(self) -> str:
        """Isolate programs in sharded AOT units without duplicate definitions."""
        return f"generativeqc::dft::cuda_xc_detail::{self.provider_name}"

    @property
    def source_identity(self) -> str:
        """Bind exact traversal, mathematical source and feature layout bytes."""
        return canonical_hash(
            {
                "schema": "generativeqc.automatic-cuda-point-provider.v3",
                "point": self.point.source_identity,
                "restricted": self.restricted.source_identity,
                "provider": self.provider_name,
                "feature_terms": self.feature_terms,
                "source": self.source,
                "stationary_launcher": self.stationary_launcher,
                "executable_identity": self.executable_identity,
            }
        )


def emit_automatic_cuda_provider(name: str) -> AutomaticCudaPointProvider:
    """Emit a static E/vxc provider using the incumbent CUDA point traversal.

    Density-only RKS uses the canonical unpolarized work Graph, while UKS always
    uses polarized roots even for equal densities. Other ingredient families
    retain their existing differentiated equal-spin continuation. The provider
    has no response/fxc entry. Scaling is rejected
    rather than silently reinterpreting an imported immutable point program.
    Host callers validate tile/spin dimensions before submitting either kernel.
    """
    point = emit_automatic_point(name, backend="cuda")
    density_only = point.features == ("rho_a", "rho_b")
    restricted = emit_automatic_point(
        name,
        backend="cuda",
        spin="unpolarized" if density_only else "polarized",
        equal_spin=not density_only,
    )
    feature_terms = {2: 1, 5: 4, 7: 5}[len(point.features)]
    provider_name = f"{point.function_name}_provider"
    code = automatic_functional_code(point.name)
    source = "\n".join(
        (
            '#include "tensor/cuda_runtime.cuh"',
            '#include "dft/cuda_xc_point_program.hpp"',
            "#include <cstdlib>",
            "#include <cstring>",
            "#include <limits>",
            "#include <stdexcept>",
            f"namespace generativeqc::dft::cuda_xc_detail::{provider_name} {{",
            "using generativeqc_tensor::I;",
            "using generativeqc_tensor::finite;",
            emit_device_point_value(shared=True),
            point.source,
            restricted.source,
            _emit_adapter(provider_name, point.function_name),
            _emit_adapter(f"{provider_name}_equal_spin", restricted.function_name),
            emit_point_traversal(),
            emit_automatic_point_kernel(),
            emit_stationary_point_kernel(),
            emit_equal_spin_point_selector(),
            _emit_launchers(
                code, feature_terms, provider_name, density_only=density_only
            ),
            "}  // namespace",
            "",
        )
    )
    return AutomaticCudaPointProvider(
        point, provider_name, feature_terms, source, restricted
    )


def _emit_adapter(provider_name: str, function_name: str) -> str:
    """Apply the same scaling contract to both canonical and restricted bodies."""
    return f"""
struct {provider_name} {{
  __device__ static DevicePointValue physical_point(
      I, const double rho[2], const double (&gradient)[2][3],
      const double tau[2], double exchange_scale, double correlation_scale) {{
    if (exchange_scale != 1.0 || correlation_scale != 1.0) {{
      DevicePointValue invalid;
      invalid.valid = false;
      return invalid;
    }}
    return {function_name}(rho, gradient, tau);
  }}
}};
"""


def emit_range_cuda_provider(
    identifier: str,
    code: int,
    mask: int,
    version: int,
    science: str,
    function: str,
    *,
    stationary: bool,
) -> str:
    """Launch the shared host-range variational body on physical spin features.

    The traversal embeds RKS as paired physical spins. There is no separately
    differentiated equal-spin or unpolarized point for these recipes.
    """
    feature_terms = {7: 4, 15: 5}[mask]
    provider = f"range_{code:x}_point_provider"
    source = "\n".join(
        (
            '#include "tensor/cuda_runtime.cuh"',
            '#include "dft/cuda_xc_point_program.hpp"',
            "#include <limits>",
            "#include <stdexcept>",
            f"namespace generativeqc::dft::cuda_xc_detail::{provider} {{",
            "using generativeqc_tensor::I;",
            "using generativeqc_tensor::finite;",
            emit_device_point_value(shared=True),
            function,
            _emit_adapter(provider, f"host_range_{code:x}"),
            emit_point_traversal(),
            emit_automatic_point_kernel(),
            emit_stationary_point_kernel() if stationary else "",
            _emit_launchers(
                code,
                feature_terms,
                provider,
                density_only=False,
                equal_spin_specialization=False,
                stationary=stationary,
            ),
            "}  // namespace",
        )
    )
    identity = canonical_hash({"source": source, "science": science})
    return (
        source
        + f"""
namespace generativeqc::dft::cuda_xc_detail::{provider} {{
const CudaXcPointProgram program{{
    "{identifier}", "{science}", "{identity}", 0x{code:x}U, {mask}U, {version}U,
    {feature_terms}, &launch, &launch_batch, {{}}, "{science}", nullptr,
    {"&launch_stationary" if stationary else "nullptr"}}};
}}
"""
    )


def emit_automatic_launch_validation(code: int, feature_terms: int) -> str:
    """Keep registration/shape validation common to specialized and shared workers."""
    return f"""
void validate_launch(std::size_t count, std::size_t spins, std::uint32_t functional,
                     double exchange_scale, double correlation_scale) {{
  if (functional != 0x{code:x}U || (spins != 1 && spins != 2) ||
      count > std::size_t{{std::numeric_limits<I>::max()}} /
                  std::max(std::size_t{{3}}, spins * {feature_terms}) ||
      exchange_scale != 1.0 || correlation_scale != 1.0)
    throw std::invalid_argument("incompatible automatic CUDA XC point binding");
}}
"""


def _emit_stationary_launcher(
    feature_terms: int, provider_name: str, *, density_only: bool
) -> str:
    """Preserve the full physical-spin differential of literal force providers."""
    restricted = (
        f"""  if (spins == 1) {{
    stationary_evaluate_points<{feature_terms}, {provider_name}_equal_spin>
        <<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
            features, count, output, error, producer_error);
    return;
  }}
"""
        if density_only
        else ""
    )
    return f"""
void launch_stationary(cudaStream_t stream, const double* features, std::size_t count,
                      std::size_t spins, DevicePointValue* output, int* error,
                      const int* producer_error) {{
  if ((spins != 1 && spins != 2) || !features || !output || !error || !count ||
      count > std::size_t{{std::numeric_limits<I>::max()}} / 10)
    throw std::invalid_argument("incompatible automatic stationary point tile");
  // Preserve the force contract: U1 for density-only RKS, P2 otherwise.
  // Equal-spin SCF scheduling must not silently change this point differential.
{restricted}  stationary_evaluate_points<{feature_terms}, {provider_name}>
      <<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
          features, count, output, error, producer_error);
}}
"""


def _emit_launchers(
    code: int,
    feature_terms: int,
    provider_name: str,
    *,
    density_only: bool,
    equal_spin_specialization: bool = True,
    stationary: bool = True,
) -> str:
    """CSE selection may not switch density-only RKS back to P2 worker floors."""
    selector = "spins == 1" if density_only else "use_equal_spin_points(spins)"
    validate_selector = (
        "  (void)use_equal_spin_points(spins);\n" if density_only else ""
    )

    def equal_spin_branch(batch: bool, points: str) -> str:
        if not equal_spin_specialization:
            return ""
        return f"""{validate_selector}  if ({selector}) {{
    automatic_evaluate_points<{feature_terms}, {str(batch).lower()}, {provider_name}_equal_spin>
        <<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
            features, weights, count, spins, coefficients, totals, error,
            functional, exchange_scale, correlation_scale, {points});
    return;
  }}
"""

    return (
        emit_automatic_launch_validation(code, feature_terms)
        + (
            _emit_stationary_launcher(
                feature_terms, provider_name, density_only=density_only
            )
            if stationary
            else ""
        )
        + f"""
void launch(cudaStream_t stream, const double* features, const double* weights,
            std::size_t count, std::size_t spins, double* coefficients,
            double* totals, int* error, std::uint32_t functional,
            double exchange_scale, double correlation_scale, const double* delta) {{
  validate_launch(count, spins, functional, exchange_scale, correlation_scale);
  if (delta) throw std::invalid_argument("automatic CUDA XC response is unavailable");
  if (!count) return;
{equal_spin_branch(False, "count")}  automatic_evaluate_points<{feature_terms}, false, {provider_name}>
      <<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
          features, weights, count, spins, coefficients, totals, error,
          functional, exchange_scale, correlation_scale, count);
}}
void launch_batch(cudaStream_t stream, const double* features, const double* weights,
                  std::size_t count, std::size_t spins, double* coefficients,
                  double* totals, int* error, std::uint32_t functional,
                  double exchange_scale, double correlation_scale, std::size_t tile_points) {{
  validate_launch(count, spins, functional, exchange_scale, correlation_scale);
  if (!tile_points || tile_points > std::size_t{{std::numeric_limits<I>::max()}})
    throw std::invalid_argument("invalid automatic CUDA XC point tile size");
  if (!count) return;
{equal_spin_branch(True, "tile_points")}  automatic_evaluate_points<{feature_terms}, true, {provider_name}>
      <<<generativeqc_tensor::blocks(count, 128), 128, 0, stream>>>(
          features, weights, count, spins, coefficients, totals, error,
          functional, exchange_scale, correlation_scale, tile_points);
}}
"""
    )


def emit_automatic_cuda_descriptor(provider: AutomaticCudaPointProvider) -> str:
    """Emit immutable library-owned identities and executable, not public, facts."""
    point = provider.point
    code = automatic_functional_code(point.name)
    restricted_identity = (
        f'"{provider.restricted.expression_identity}"'
        if provider.restricted.spin == "unpolarized"
        else "nullptr"
    )
    executable = (
        f'"{provider.executable_identity}"'
        if provider.executable_identity is not None
        else "nullptr"
    )
    return f"""
namespace {provider.namespace} {{
const CudaXcPointProgram program{{
    "{point.name}", "{provider.expression_identity}", "{provider.source_identity}",
    0x{code:x}U, {point.ingredient_mask}U, {point.domain_version}U,
    {provider.feature_terms}, &launch, &launch_batch, {{}},
    "{point.expression_identity}", {restricted_identity},
    {"&launch_stationary" if provider.stationary_launcher else "nullptr"},
    {executable}, {executable}}};
}}
"""
