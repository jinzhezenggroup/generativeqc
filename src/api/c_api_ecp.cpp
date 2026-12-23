#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "core/periodic_cell.hpp"
#include "generated_ecp_ao.cuh"
#include "integrals/ecp.hpp"
#include "integrals/ecp_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"

extern "C" {
generativeqc_status generativeqc_system_create_ecp(generativeqc_context* context,
                                                   const generativeqc_system_descriptor* descriptor,
                                                   const int32_t* core_electrons,
                                                   const generativeqc_ecp_term* terms,
                                                   size_t term_count,
                                                   generativeqc_system** system) {
  if (system) *system = nullptr;
  if (!context || !descriptor || !system || !core_electrons || !terms || term_count == 0)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!descriptor->atoms || !descriptor->atom_count || !descriptor->shells ||
      !descriptor->shell_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  // The nested system constructor and error detail share this context lock.
  std::lock_guard<std::recursive_mutex> context_lock(context->mutex);
  try {
    // The handle only owns metadata. Consumers enforce their own workspace and
    // indexing limits when they know which CPU or CUDA operation will run.
    std::vector<generativeqc::core::EcpTerm> owned;
    if (term_count > owned.max_size())
      throw std::invalid_argument("ECP term count exceeds native storage extent");
    std::int64_t removed = 0;
    std::vector<bool> local(descriptor->atom_count, false), present(descriptor->atom_count, false);
    for (unsigned a = 0; a < descriptor->atom_count; ++a) {
      if (core_electrons[a] < 0 || core_electrons[a] >= descriptor->atoms[a].atomic_number)
        throw std::invalid_argument("ECP core count must leave positive effective ionic charge");
      removed += core_electrons[a];
    }
    owned.reserve(term_count);
    for (std::size_t i = 0; i < term_count; ++i) {
      const auto& t = terms[i];
      if (t.atom_index >= descriptor->atom_count || core_electrons[t.atom_index] == 0 ||
          t.channel < -1 || t.channel > generativeqc::generated::ecp_max_projector_angular ||
          t.power > 4 || !std::isfinite(t.exponent) || t.exponent <= 0 ||
          !std::isfinite(t.coefficient))
        throw std::invalid_argument("unsupported or invalid scalar Gaussian ECP term");
      local[t.atom_index] = local[t.atom_index] || t.channel == -1;
      present[t.atom_index] = true;
      owned.push_back({t.atom_index, t.channel, t.power, t.exponent, t.coefficient});
    }
    for (unsigned a = 0; a < descriptor->atom_count; ++a)
      if ((core_electrons[a] != 0) != present[a] || (present[a] && !local[a]))
        throw std::invalid_argument("every ECP core count requires a local potential");
    generativeqc::core::System probe;
    probe.basis_representation =
        (descriptor->struct_size >= sizeof(generativeqc_system_descriptor) &&
         descriptor->basis_representation == GENERATIVEQC_BASIS_SPHERICAL)
            ? generativeqc::core::kSphericalBasis
            : generativeqc::core::kCartesianBasis;
    probe.atoms.reserve(descriptor->atom_count);
    for (unsigned a = 0; a < descriptor->atom_count; ++a) {
      const auto& atom = descriptor->atoms[a];
      probe.atoms.push_back({atom.atomic_number, {atom.x, atom.y, atom.z}, core_electrons[a]});
    }
    probe.ecp_terms = owned;
    // Orbital ECP handles stay bounded at l<=4 (g) to match generativeqc_system_create;
    // l<=6 (h/i) small-core Br/I ECP quadrature is admitted internally on RI-space (OBS+CABS).
    const unsigned max_orbital_angular =
        generativeqc::integrals::is_qualified_small_core_mdf_ecp_system(probe)
            ? std::min(4U, generativeqc::generated::ecp_max_orbital_angular)
            : std::min(3U, generativeqc::generated::ecp_max_orbital_angular);
    for (unsigned s = 0; s < descriptor->shell_count; ++s)
      if (descriptor->shells[s].angular_momentum > max_orbital_angular)
        throw std::invalid_argument(
            max_orbital_angular == 4U
                ? "scalar ECP execution supports orbital s/p/d/f/g shells for spherical "
                  "small-core Br/I ECPs"
                : "scalar ECP execution currently supports orbital s/p/d/f shells");
    const auto adjusted_charge = static_cast<std::int64_t>(descriptor->charge) + removed;
    if (adjusted_charge < std::numeric_limits<int32_t>::min() ||
        adjusted_charge > std::numeric_limits<int32_t>::max())
      throw std::invalid_argument("ECP electron bookkeeping overflows native charge range");
    auto adjusted = *descriptor;
    adjusted.charge = static_cast<int32_t>(adjusted_charge);
    generativeqc_system* created = nullptr;
    const auto status = generativeqc_system_create(context, &adjusted, &created);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::unique_ptr<generativeqc_system> candidate(created);
    candidate->data.charge = descriptor->charge;
    for (unsigned a = 0; a < descriptor->atom_count; ++a)
      candidate->data.atoms[a].ecp_core = core_electrons[a];
    candidate->data.ecp_terms = std::move(owned);
    *system = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_system_ecp_integrals(generativeqc_context* context,
                                                      const generativeqc_system* system,
                                                      uint32_t radial_points, uint32_t polar_points,
                                                      int32_t derivatives, double* output,
                                                      size_t output_count) {
  if (!context || !system || !output || (derivatives != 0 && derivatives != 1) ||
      system->f12_auxiliary)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> context_lock(context->mutex);
  try {
    if (context->state.executed_backend == GENERATIVEQC_BACKEND_CUDA) {
      const auto status = generativeqc::integrals::validate_ecp_cuda_grid(
          radial_points, polar_points, context->last_detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    using generativeqc::runtime::checked_add;
    using generativeqc::runtime::checked_multiply;
    const auto nao = generativeqc::molecule::ao_count(system->data);
    std::size_t matrix = 0, panels = 0, count = 0;
    if ((derivatives && !checked_multiply(3, system->data.atoms.size(), panels)) ||
        !checked_add(panels, 1, panels) || !checked_multiply(panels, 2, panels) ||
        !checked_multiply(nao, nao, matrix) || !checked_multiply(matrix, panels, count) ||
        output_count != count)
      throw std::invalid_argument("ECP output buffer size mismatch or overflow");
    generativeqc::integrals::EcpData result;
    if (context->state.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
        !system->data.ecp_terms.empty()) {
      const auto status = generativeqc::integrals::ecp_integrals_cuda(
          context->state.device_id, system->data, radial_points, polar_points, derivatives != 0,
          result, context->last_detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    } else {
      result = generativeqc::integrals::ecp_integrals(system->data, radial_points, polar_points,
                                                      derivatives != 0);
    }
    auto cursor = std::copy(result.local.begin(), result.local.end(), output);
    cursor = std::copy(result.local_derivative.begin(), result.local_derivative.end(), cursor);
    cursor = std::copy(result.nonlocal.begin(), result.nonlocal.end(), cursor);
    std::copy(result.nonlocal_derivative.begin(), result.nonlocal_derivative.end(), cursor);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_system_create_periodic_ecp_v1(
    generativeqc_context* context, const generativeqc_periodic_system_descriptor_v1* descriptor,
    const int32_t* core_electrons, const generativeqc_ecp_term* terms, size_t term_count,
    generativeqc_system** system) {
  if (system) *system = nullptr;
  if (!context || !descriptor || !system) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (descriptor->abi_version != GENERATIVEQC_ABI_VERSION ||
      descriptor->struct_size != sizeof(generativeqc_periodic_system_descriptor_v1)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (!descriptor->system) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::uint8_t byte : descriptor->reserved) {
    if (byte != 0u) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::array<bool, 3> pbc{false, false, false};
  for (std::size_t axis = 0; axis < 3u; ++axis) {
    if (descriptor->pbc[axis] > 1u) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    pbc[axis] = descriptor->pbc[axis] != 0u;
  }
  if (!(pbc[0] && pbc[1] && pbc[2])) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    context->last_detail =
        "partial or non-periodic boundary conditions are not supported; 3-D "
        "periodicity (pbc={1, 1, 1}) is required";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  std::array<double, 9> lattice{};
  for (std::size_t idx = 0; idx < 9u; ++idx) lattice[idx] = descriptor->lattice[idx];
  generativeqc::core::PeriodicCell validated_cell;
  std::string cell_error;
  if (!generativeqc::core::PeriodicCell::create(lattice, pbc, validated_cell, cell_error)) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    context->last_detail = std::move(cell_error);
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  generativeqc_system* created = nullptr;
  const generativeqc_status status = generativeqc_system_create_ecp(
      context, descriptor->system, core_electrons, terms, term_count, &created);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  created->data.periodic.enabled = true;
  created->data.periodic.pbc = pbc;
  created->data.periodic.lattice = lattice;
  *system = created;
  return GENERATIVEQC_STATUS_SUCCESS;
}
}
