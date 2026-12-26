"""Lower the existing MD radial source to bounded cooperative Direct forces.

The compact MD-J owner supplies stage dependencies and scalar arithmetic.
CUDA lanes publish disjoint stage buffers, then the existing relative-gradient
consumer reads the same spatial roots. The DAG lowering remains an independent
compiler reference; no derivative or screening equations are replaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from .direct_density_gradient_cuda import emit_density_direct_force_support
from .md_j_engine_cuda import (
    cooperative_md_radial_workspace,
    emit_cooperative_md_radial_support,
)
from .shell_class import build_coulomb_derivative_algebra


@dataclass(frozen=True, slots=True)
class CooperativeCoulombSchedule:
    """Packed DAG instructions, level boundaries, leaves and spatial outputs.

    An instruction packs two 16-bit operands and a two-bit opcode. Operands
    address constants/leaves for those opcodes, otherwise prior DAG values.
    Root mappings pack x/y/z degrees in three nibbles and the value index above
    them. Bounds are checked before emission, never truncated by the backend.
    """

    instructions: tuple[int, ...]
    levels: tuple[int, ...]
    constants: tuple[float, ...]
    variables: tuple[str, ...]
    roots: tuple[int, ...]


@cache
def build_cooperative_coulomb_schedule() -> CooperativeCoulombSchedule:
    """Schedule the authoritative degree-eight spatial DAG for order 6/7 forces."""
    algebra = build_coulomb_derivative_algebra(8)
    graph = algebra.graph
    order = graph.topological_order(tuple(root for _, root in algebra.roots))
    depths: dict[int, int] = {}
    for identifier in order:
        depths[identifier] = max(
            (depths[argument] + 1 for argument in graph.nodes[identifier].arguments),
            default=0,
        )
    order.sort(key=lambda identifier: (depths[identifier], identifier))
    index = {identifier: position for position, identifier in enumerate(order)}
    variables = ("rho", "difference_x", "difference_y", "difference_z") + tuple(
        f"boys_{n}" for n in range(9)
    )
    constants: list[float] = []
    instructions: list[int] = []
    levels = [0]
    previous_depth = 0
    for identifier in order:
        node = graph.nodes[identifier]
        if depths[identifier] != previous_depth:
            levels.append(len(instructions))
            previous_depth = depths[identifier]
        if node.operation == "constant":
            opcode, first, second = 0, len(constants), 0
            if node.payload is None:
                raise ValueError("cooperative DAG constant is missing its value")
            constants.append(float(node.payload))
        elif node.operation == "variable":
            opcode, first, second = 1, variables.index(str(node.payload)), 0
        elif node.operation in ("multiply", "add"):
            opcode = 2 if node.operation == "multiply" else 3
            first, second = (index[argument] for argument in node.arguments)
        else:
            raise ValueError(f"unsupported cooperative DAG operation: {node.operation}")
        if not 0 <= first < 65536 or not 0 <= second < 65536:
            raise ValueError("cooperative DAG operand exceeds packed instruction")
        instructions.append(first | (second << 16) | (opcode << 32))
    levels.append(len(instructions))
    if len(instructions) >= 4096:
        raise ValueError("cooperative DAG exceeds packed spatial output mapping")
    roots = tuple(
        x | (y << 4) | (z << 8) | (index[root.identifier] << 12)
        for (x, y, z), root in algebra.roots
    )
    return CooperativeCoulombSchedule(
        tuple(instructions), tuple(levels), tuple(constants), variables, roots
    )


def emit_cooperative_direct_force_support() -> str:
    """Emit bounded shared execution; only order-six/seven s/p/d tasks are admitted."""
    prefix = """
#if defined(__CUDACC__)
namespace generativeqc::scf::cuda_execution {
"""
    prefix += emit_cooperative_md_radial_support()
    prefix += f"""
struct CooperativeDirectPairDerivativeRecurrence {{
  DirectRelativePairDerivativeRecurrence recurrence;
  double radial[{cooperative_md_radial_workspace(8)}], boys[9], rho;
  double bra_inv_p, primitive_prefactor;
  Vec3<double> difference;
  double warp_sums[8];
}};
static_assert(sizeof(CooperativeDirectPairDerivativeRecurrence) <= (44U << 10));
"""
    return (
        prefix
        + _CONSUMER
        + emit_density_direct_force_support(
            emit_cooperative_primitive_traversal, emit_cooperative_force_scatter()
        )
        + "\n}  // namespace generativeqc::scf::cuda_execution\n#endif\n"
    )


def emit_cooperative_primitive_traversal(
    contraction: str, *, bra_projection: str = "", ket_projection: str = ""
) -> str:
    """Reuse one Gaussian/Hermite/Boys/Coulomb lowering for both contractions.

    Projection fragments execute after the corresponding shared pair is
    published. They must retire their shared output before returning control
    to the next common preparation. No consumer redefines recurrence algebra.
    """
    return (
        _PRIMITIVE_TRAVERSAL.replace("@CONTRACTION@", contraction)
        .replace("@BRA_PROJECTION@", bra_projection)
        .replace("@KET_PROJECTION@", ket_projection)
    )


def emit_cooperative_force_scatter() -> str:
    """Publish independent nuclear centers with the existing source signs."""
    return _FORCE_SCATTER


_PRIMITIVE_TRAVERSAL = r"""  auto& recurrence = shared.recurrence;
  const auto bra_begin = batch.shell_pair_primitive_offsets[first_pair];
  const auto ket_begin = batch.shell_pair_primitive_offsets[second_pair];
  const auto nb = batch.shell_primitive_offsets[sj + 1] - batch.shell_primitive_offsets[sj];
  const auto nd = batch.shell_primitive_offsets[sl + 1] - batch.shell_primitive_offsets[sl];
  for (auto bra = bra_begin; bra < batch.shell_pair_primitive_offsets[first_pair + 1]; ++bra) {
    const auto& cached = batch.shell_primitive_pairs[bra];
    const auto a = batch.shell_primitive_offsets[si] + (bra - bra_begin) / nb;
    const auto b = batch.shell_primitive_offsets[sj] + (bra - bra_begin) % nb;
    if (threadIdx.x == 0U) {
      recurrence.p = cached.exponent_sum;
      const double inv_p = 1.0 / recurrence.p;
      shared.bra_inv_p = inv_p;
      recurrence.coefficients[0] = batch.primitive_coefficients[a];
      recurrence.coefficients[1] = batch.primitive_coefficients[b];
      recurrence.product_scales[0] = batch.primitive_exponents[a] * inv_p;
      recurrence.product_scales[1] = batch.primitive_exponents[b] * inv_p;
      recurrence.first_product = cached.product_center;
      if (work) atomicAdd(&work->bra_preparations, 1ULL);
    }
    if (threadIdx.x < 3U) {
      prepare_direct_relative_pair(cached,
          batch.primitive_exponents[a], batch.primitive_exponents[b],
          atom_position<double>(batch, atoms[0], -1),
          atom_position<double>(batch, atoms[1], -1), recurrence.bra, li, lj, threadIdx.x);
    }
    __syncthreads();@BRA_PROJECTION@
    for (auto ket = ket_begin; ket < batch.shell_pair_primitive_offsets[second_pair + 1]; ++ket) {
      const auto& cached_ket = batch.shell_primitive_pairs[ket];
      const auto c = batch.shell_primitive_offsets[sk] + (ket - ket_begin) / nd;
      const auto d = batch.shell_primitive_offsets[sl] + (ket - ket_begin) % nd;
      if (threadIdx.x == 0U) {
        recurrence.q = cached_ket.exponent_sum;
        const double inv_q = 1.0 / recurrence.q;
        recurrence.coefficients[2] = batch.primitive_coefficients[c];
        recurrence.coefficients[3] = batch.primitive_coefficients[d];
        recurrence.product_scales[2] = batch.primitive_exponents[c] * inv_q;
        recurrence.product_scales[3] = batch.primitive_exponents[d] * inv_q;
        for (unsigned center = 0; center + 1U < centers; ++center) {
          const auto atom = unique_atoms[center];
          recurrence.response_scales[center][0] =
              double(atoms[0] == atom) - double(atoms[1] == atom);
          recurrence.response_scales[center][1] =
              double(atoms[2] == atom) - double(atoms[3] == atom);
          recurrence.response_scales[center][2] =
              recurrence.product_scales[0] * double(atoms[0] == atom) +
              recurrence.product_scales[1] * double(atoms[1] == atom) -
              recurrence.product_scales[2] * double(atoms[2] == atom) -
              recurrence.product_scales[3] * double(atoms[3] == atom);
        }
        const auto product = recurrence.first_product;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        const double inv_sqrt_pq = rsqrt(recurrence.p + recurrence.q);
#else
        const double inv_sqrt_pq = 1.0 / sqrt(recurrence.p + recurrence.q);
#endif
        shared.rho = recurrence.p * recurrence.q * (inv_sqrt_pq * inv_sqrt_pq);
        // Hoist the CTA-uniform primitive quartet prefactor (2*pi^(5/2) / (p*q*sqrt(p+q)))
        // once on lane 0 instead of recomputing pow/sqrt/div across all threads and slots.
        shared.primitive_prefactor =
            (recurrence.coefficients[0] * recurrence.coefficients[1]) *
            (recurrence.coefficients[2] * recurrence.coefficients[3]) *
            34.986836655249725694 * shared.bra_inv_p * inv_q * inv_sqrt_pq;
        shared.difference = {product.x - cached_ket.product_center.x,
            product.y - cached_ket.product_center.y, product.z - cached_ket.product_center.z};
        const double boys_arg = shared.rho * distance_squared(product, cached_ket.product_center);
        if (li + lj + lk + ll == 6U)
          boys_values<7, double, true>(boys_arg, shared.boys);
        else
          boys_values<8, double, true>(boys_arg, shared.boys);
        if (work) {
          atomicAdd(&work->coulomb_preparations, 1ULL);
          atomicAdd(&work->ket_preparations, 1ULL);
        }
      }
      if (threadIdx.x < 3U)
        prepare_direct_relative_pair(cached_ket,
            batch.primitive_exponents[c], batch.primitive_exponents[d],
            atom_position<double>(batch, atoms[2], -1),
            atom_position<double>(batch, atoms[3], -1), recurrence.ket, lk, ll, threadIdx.x);
      __syncthreads();
@KET_PROJECTION@      if (li + lj + lk + ll == 6U)
        fill_cooperative_direct_coulomb<7U>(shared);
      else
        fill_cooperative_direct_coulomb<8U>(shared);
@CONTRACTION@
      __syncthreads();
    }
  }"""

_COMPONENT_CONTRACTION = r"""      for (unsigned slot = 0; slot < Slots; ++slot) {
        if (!admitted[slot]) continue;
        const double prefactor = ao_coefficients[slot] * shared.primitive_prefactor;
        double responses[3][3]{};
        contract_direct_relative_response_basis(direct_ao_angular(batch, ao_begin + i[slot]),
            direct_ao_angular(batch, ao_begin + j[slot]), direct_ao_angular(batch, ao_begin + k[slot]),
            direct_ao_angular(batch, ao_begin + l[slot]), recurrence, responses);
        for (unsigned center = 0; center + 1U < centers; ++center) {
          const auto* scales = recurrence.response_scales[center];
          for (unsigned axis = 0; axis < 3U; ++axis) {
            const double derivative = prefactor * (scales[0] * responses[0][axis] +
                scales[1] * responses[1][axis] + scales[2] * responses[2][axis]);
            for (unsigned source = 0; source < Sources; ++source)
              gradients[center][source][axis] += weights[slot][source] * derivative;
            if (checked_derivatives) {
              const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
              checked_derivatives[(ordinal * 4 + center) * 3 + axis] += derivative;
            }
          }
        }
        if (work) atomicAdd(&work->component_contractions, 1ULL);
      }"""

_FORCE_SCATTER = r"""  const std::size_t stride = std::size_t(batch.total_atoms) * 3;
  for (unsigned source = 0; source < Sources; ++source) {
    double total[3]{};
    for (unsigned center = 0; center + 1U < centers; ++center)
      for (unsigned axis = 0; axis < 3U; ++axis) {
        const double value = reduce_cooperative_direct_force(
            gradients[center][source][axis], shared.warp_sums);
        if (threadIdx.x == 0U) {
          total[axis] += value;
          if (value != 0.0)
            atomicAdd(forces + source * stride + std::int64_t(unique_atoms[center]) * 3 + axis, -value);
        }
      }
    if (threadIdx.x == 0U)
      for (unsigned axis = 0; axis < 3U; ++axis)
        if (total[axis] != 0.0)
          atomicAdd(forces + source * stride + std::int64_t(unique_atoms[centers - 1U]) * 3 + axis,
                    total[axis]);
  }"""

_COMPONENT_CONSUMER = r"""
/** Reuse the MD-J compiler's bounded stages and the caller's unchanged Boys
 * ladder. A total-order-six force needs spatial degree seven; order seven
 * needs degree eight. Publish every required root before the consumer runs. */
template <unsigned Degree>
__device__ inline void fill_cooperative_direct_coulomb(
    CooperativeDirectPairDerivativeRecurrence& shared) {
  static_assert(Degree == 7U || Degree == 8U);
  const auto* values = cooperative_md_radial<Degree>(
      shared.rho, shared.difference, shared.boys, shared.radial);
  const auto* roots = Degree == 7U ? kCooperativeMdRadialRoots7 : kCooperativeMdRadialRoots8;
  constexpr unsigned Roots = (Degree + 1U) * (Degree + 2U) * (Degree + 3U) / 6U;
  for (unsigned root = threadIdx.x; root < Roots; root += blockDim.x) {
    const unsigned mapping = __ldg(roots + root);
    shared.recurrence.coulomb.at(0, mapping & 15U, (mapping >> 4) & 15U,
                               (mapping >> 8) & 15U) = values[root];
  }
  __syncthreads();
}

/** All eight complete warps participate; scratch is retired before reuse.
 * Only CTA lane zero owns the returned sum and the global force scatter. */
__device__ inline double reduce_cooperative_direct_force(double value, double* scratch) {
  const unsigned lane = threadIdx.x % 32U, warp = threadIdx.x / 32U;
  for (unsigned offset = 16; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffffU, value, offset);
  if (lane == 0U) scratch[warp] = value;
  __syncthreads();
  value = threadIdx.x < blockDim.x / 32U ? scratch[lane] : 0.0;
  if (warp == 0U)
    for (unsigned offset = 16; offset; offset /= 2)
      value += __shfl_down_sync(0xffffffffU, value, offset);
  __syncthreads();
  return value;
}

/** One CTA owns a complete order-six/seven s/p/d shell quartet. Each lane
 * holds at most three density weights and accumulates weighted atom gradients,
 * never a private Coulomb recurrence or an array of raw component gradients.
 * Missing cache/schedule/basis preconditions are rejected by the launcher.
 * checked_derivatives is qualification-only; production passes nullptr. */
template <bool Unrestricted, DirectForceOutputMode Mode>
__device__ inline void contract_cooperative_direct_pair_force(
    DeviceBatch batch, const ActiveShellQuartetTile& task, double screening_tolerance,
    const double* schwarz_bounds, const double* density, const std::uint8_t* active,
    double* forces, double coulomb_coefficient, double exchange_coefficient,
    CooperativeDirectPairDerivativeRecurrence& shared,
    MaterializedDirectPairWork* work = nullptr, double* checked_derivatives = nullptr) {
  constexpr unsigned Slots = 3, Sources = DirectForceSources<Mode>::count;
  const auto first_pair = task.first_pair, second_pair = task.second_pair;
  const auto system = batch.shell_pair_systems[first_pair];
  if ((active && !active[system]) ||
      (coulomb_coefficient == 0.0 && exchange_coefficient == 0.0)) return;
  const auto si = batch.shell_pair_first[first_pair], sj = batch.shell_pair_second[first_pair];
  const auto sk = batch.shell_pair_first[second_pair], sl = batch.shell_pair_second[second_pair];
  const std::int32_t atoms[4] = {batch.shell_atoms[si], batch.shell_atoms[sj],
                               batch.shell_atoms[sk], batch.shell_atoms[sl]};
  std::int32_t unique_atoms[4];
  const unsigned centers = direct_force_unique_center_atoms(atoms, unique_atoms);
  if (centers <= 1U) return;
  const auto li = batch.shell_angular[si], lj = batch.shell_angular[sj];
  const auto lk = batch.shell_angular[sk], ll = batch.shell_angular[sl];
  const std::size_t n = batch.direct_nbf, physical = std::size_t(system) * n * n;
  const std::size_t spin = 2 * physical, ao_begin = std::size_t(system) * n;
  const auto first_count = shell_ao_pair_count(batch, first_pair);
  const auto second_count = shell_ao_pair_count(batch, second_pair);
  const auto count = first_pair == second_pair ? first_count * (first_count + 1) / 2
                                              : first_count * second_count;
  std::size_t i[Slots]{}, j[Slots]{}, k[Slots]{}, l[Slots]{};
  bool admitted[Slots]{};
  double ao_coefficients[Slots]{};
  double weights[Slots][Sources]{}, gradients[3][Sources][3]{};
  bool any_admitted = false;
  for (unsigned slot = 0; slot < Slots; ++slot) {
    const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
    if (ordinal >= count || !decode_direct_tile_ao_ordinal(batch, task, ordinal,
        first_count, second_count, ao_begin, n, i[slot], j[slot], k[slot], l[slot]) ||
        !direct_ao_quartet_survives_schwarz(schwarz_bounds, physical, n,
            i[slot], j[slot], k[slot], l[slot], screening_tolerance)) continue;
    for (unsigned source = 0; source < Sources; ++source) {
      const auto coefficients = DirectForceSources<Mode>::coefficients(
          source, coulomb_coefficient, exchange_coefficient);
      weights[slot][source] = direct_force_density_coefficient_scaled<Unrestricted>(
          n, physical, spin, density, i[slot], j[slot], k[slot], l[slot],
          coefficients.coulomb, coefficients.exchange, batch.direct_force_seed);
      admitted[slot] |= weights[slot][source] != 0.0;
    }
    if (admitted[slot]) {
      ao_coefficients[slot] = batch.direct_ao_coefficients[ao_begin + i[slot]] *
          batch.direct_ao_coefficients[ao_begin + j[slot]] *
          batch.direct_ao_coefficients[ao_begin + k[slot]] *
          batch.direct_ao_coefficients[ao_begin + l[slot]];
    }
    any_admitted |= admitted[slot];
  }
  if (!__syncthreads_or(any_admitted)) return;
  auto* diagnostic = direct_force_task_work(batch, task);
  if (diagnostic) {
    if (threadIdx.x == 0U) {
      atomicAdd(&diagnostic->executed_shells, 1ULL);
      profile_direct_force_primitive_products(batch, diagnostic, first_pair, second_pair);
    }
    unsigned components = 0;
    for (unsigned slot = 0; slot < Slots; ++slot) components += admitted[slot];
    if (components) atomicAdd(&diagnostic->executed_components,
                               static_cast<unsigned long long>(components));
    if (!work) work = &diagnostic->recurrence;
  }
@TRAVERSAL@
  for (unsigned slot = 0; slot < Slots; ++slot) {
    if (!admitted[slot]) continue;
    if (checked_derivatives) {
      const std::size_t ordinal = slot * detail::kDirectQuartetTileSize + threadIdx.x;
      for (unsigned axis = 0; axis < 3U; ++axis) {
        double sum = 0.0;
        for (unsigned center = 0; center + 1U < centers; ++center)
          sum += checked_derivatives[(ordinal * 4 + center) * 3 + axis];
        checked_derivatives[(ordinal * 4 + centers - 1U) * 3 + axis] = -sum;
      }
    }
    if (work) atomicAdd(&work->published_components, 1ULL);
  }
@FORCE_SCATTER@
}
"""

_CONSUMER = _COMPONENT_CONSUMER.replace(
    "@TRAVERSAL@", emit_cooperative_primitive_traversal(_COMPONENT_CONTRACTION)
).replace("@FORCE_SCATTER@", emit_cooperative_force_scatter())
