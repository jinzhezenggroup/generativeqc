#include <cstddef>
#include <memory>
#include <utility>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/native_method_inputs.hpp"
#include "api/provider_initialization_lifetime.hpp"
#include "core/periodic_cell.hpp"
#include "generativeqc/generativeqc.h"
#include "integrals/external_electrostatics.hpp"
#include "molecule/basis.hpp"
#include "runtime/context.hpp"

extern "C" {

generativeqc_status generativeqc_context_create(const generativeqc_context_descriptor* descriptor,
                                                generativeqc_context** context) {
  if (context == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *context = nullptr;
  if (descriptor == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (descriptor->abi_version != GENERATIVEQC_ABI_VERSION ||
      descriptor->struct_size < sizeof(generativeqc_context_descriptor)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  try {
    auto candidate = std::make_unique<generativeqc_context>();
    candidate->state.device_id = descriptor->device_id;
    candidate->state.requested_backend = generativeqc::api::native_backend(descriptor->backend);
    const generativeqc_status status =
        generativeqc::runtime::initialize_context(candidate->state, candidate->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *context = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

void generativeqc_context_destroy(generativeqc_context* context) {
  if (!context) return;
  // Do not destroy the mutex while its guard is alive.
  {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    if (generativeqc::api::close_provider_initialization_context(context) !=
        GENERATIVEQC_STATUS_SUCCESS)
      return;
    if (context->provider_initialization_calculation) {
      context->last_detail = "destroy the retained explicit calculation before its context";
      return;
    }
  }
  delete context;
}

const char* generativeqc_context_get_last_detail(const generativeqc_context* context) {
  if (context == nullptr) return "invalid context";
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  // Failure storage belongs to the context and is only replaced on failure.
  // Successful operations and queries must preserve every borrowed pointer.
  return context->last_detail.c_str();
}

const char* generativeqc_context_last_error(const generativeqc_context* context) {
  return generativeqc_context_get_last_detail(context);
}

static generativeqc_status create_system_impl(generativeqc_context* context,
                                              const generativeqc_system_descriptor* descriptor,
                                              generativeqc_system** system,
                                              bool correlation_auxiliary, bool ks_auxiliary = false,
                                              bool scf_auxiliary = false,
                                              bool f12_auxiliary = false) {
  if (context == nullptr || system == nullptr || descriptor == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *system = nullptr;
  if (descriptor->abi_version != GENERATIVEQC_ABI_VERSION ||
      descriptor->struct_size < offsetof(generativeqc_system_descriptor, basis_representation)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->atoms == nullptr || descriptor->atom_count == 0) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const bool atom_only = descriptor->shell_count == 0 && descriptor->primitive_count == 0;
  if (!atom_only && (descriptor->shells == nullptr || descriptor->primitives == nullptr ||
                     descriptor->shell_count == 0 || descriptor->primitive_count == 0)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (atom_only && (descriptor->shells != nullptr || descriptor->primitives != nullptr)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  std::lock_guard<std::recursive_mutex> context_lock(context->mutex);
  try {
    auto candidate = std::make_unique<generativeqc_system>();
    candidate->correlation_auxiliary = correlation_auxiliary;
    candidate->ks_auxiliary = ks_auxiliary;
    candidate->scf_auxiliary = scf_auxiliary;
    candidate->f12_auxiliary = f12_auxiliary;
    candidate->data.charge = descriptor->charge;
    candidate->data.multiplicity = descriptor->multiplicity;
    candidate->data.basis_representation = generativeqc::api::native_basis_representation(
        descriptor->struct_size >= sizeof(generativeqc_system_descriptor)
            ? descriptor->basis_representation
            : GENERATIVEQC_BASIS_CARTESIAN);
    candidate->data.atoms.reserve(descriptor->atom_count);
    for (std::uint32_t i = 0; i < descriptor->atom_count; ++i) {
      const generativeqc_atom& atom = descriptor->atoms[i];
      candidate->data.atoms.push_back({atom.atomic_number, {atom.x, atom.y, atom.z}});
    }
    candidate->data.shells.reserve(descriptor->shell_count);
    for (std::uint32_t i = 0; i < descriptor->shell_count; ++i) {
      const generativeqc_shell& shell = descriptor->shells[i];
      const unsigned max_l =
          f12_auxiliary ? 6U : ((scf_auxiliary || correlation_auxiliary) ? 5U : 4U);
      if (context->state.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
          shell.angular_momentum > max_l) {
        context->last_detail =
            f12_auxiliary           ? "CUDA F12 auxiliary/CABS shells support l<=6"
            : scf_auxiliary         ? "CUDA SCF source-only auxiliary shells support l<=5"
            : correlation_auxiliary ? "CUDA correlation source-only auxiliary shells "
                                      "support l<=5"
            : ks_auxiliary          ? "CUDA source-only auxiliary shells support "
                                      "l<=4"
                                    : "CUDA orbital metadata supports l<=4; "
                                      "execution requires a qualified operator "
                                      "route";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      if (shell.primitive_count == 0 || shell.primitive_offset > descriptor->primitive_count ||
          shell.primitive_count > descriptor->primitive_count - shell.primitive_offset) {
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      generativeqc::core::Shell native_shell;
      native_shell.atom_index = shell.atom_index;
      native_shell.angular_momentum = shell.angular_momentum;
      native_shell.primitives.reserve(shell.primitive_count);
      for (std::uint32_t p = 0; p < shell.primitive_count; ++p) {
        const generativeqc_primitive& primitive =
            descriptor->primitives[shell.primitive_offset + p];
        native_shell.primitives.push_back({primitive.exponent, primitive.coefficient});
      }
      candidate->data.shells.push_back(std::move(native_shell));
    }
    const unsigned max_l =
        f12_auxiliary ? 6U : ((scf_auxiliary || correlation_auxiliary) ? 5U : 4U);
    const generativeqc_status status = generativeqc::molecule::validate_and_normalize(
        candidate->data, context->last_detail, max_l);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *system = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_system_create(generativeqc_context* context,
                                               const generativeqc_system_descriptor* descriptor,
                                               generativeqc_system** system) {
  return create_system_impl(context, descriptor, system, false);
}

generativeqc_status generativeqc_system_create_periodic_v1(
    generativeqc_context* context, const generativeqc_periodic_system_descriptor_v1* descriptor,
    generativeqc_system** system) {
  if (context == nullptr || system == nullptr || descriptor == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *system = nullptr;
  if (descriptor->abi_version != GENERATIVEQC_ABI_VERSION ||
      descriptor->struct_size != sizeof(generativeqc_periodic_system_descriptor_v1)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->system == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (std::uint8_t byte : descriptor->reserved) {
    if (byte != 0u) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  std::array<bool, 3> pbc{false, false, false};
  for (std::size_t axis = 0; axis < 3u; ++axis) {
    if (descriptor->pbc[axis] > 1u) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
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
  for (std::size_t idx = 0; idx < 9u; ++idx) {
    lattice[idx] = descriptor->lattice[idx];
  }
  generativeqc::core::PeriodicCell validated_cell;
  std::string cell_error;
  if (!generativeqc::core::PeriodicCell::create(lattice, pbc, validated_cell, cell_error)) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    context->last_detail = std::move(cell_error);
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_system* created = nullptr;
  const generativeqc_status status =
      create_system_impl(context, descriptor->system, &created, false);
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    return status;
  }
  created->data.periodic.enabled = true;
  created->data.periodic.pbc = pbc;
  created->data.periodic.lattice = lattice;
  *system = created;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_system_set_periodic_kpoints_v1(generativeqc_context* context,
                                                                generativeqc_system* system,
                                                                const double* kpoints_fractional,
                                                                const double* weights,
                                                                uint32_t kpoint_count) {
  if (context == nullptr || system == nullptr || kpoints_fractional == nullptr ||
      weights == nullptr || kpoint_count == 0u) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    if (!system->data.periodic.enabled) {
      std::lock_guard<std::recursive_mutex> lock(context->mutex);
      context->last_detail =
          "generativeqc_system_set_periodic_kpoints_v1 requires a periodic system handle";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    std::vector<generativeqc::core::PeriodicKPoint> parsed;
    parsed.reserve(kpoint_count);
    double weight_sum = 0.0;
    for (std::uint32_t i = 0; i < kpoint_count; ++i) {
      const double kx = kpoints_fractional[3u * i];
      const double ky = kpoints_fractional[3u * i + 1u];
      const double kz = kpoints_fractional[3u * i + 2u];
      const double w = weights[i];
      if (!std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz) || !std::isfinite(w) ||
          !(w > 0.0)) {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        context->last_detail =
            "periodic k-points must have finite fractional coordinates and strictly positive "
            "weights";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      weight_sum += w;
      parsed.push_back({{kx, ky, kz}, w});
    }
    if (std::abs(weight_sum - 1.0) > 1.0e-10) {
      std::lock_guard<std::recursive_mutex> lock(context->mutex);
      context->last_detail = "periodic k-point weights must sum to 1.0 within 1e-10";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    system->data.periodic.kpoints = std::move(parsed);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_system_set_periodic_smearing_v1(
    generativeqc_context* context, generativeqc_system* system,
    generativeqc_periodic_occupation_scheme scheme, double smearing_width_eh) {
  if (context == nullptr || system == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    if (!system->data.periodic.enabled) {
      std::lock_guard<std::recursive_mutex> lock(context->mutex);
      context->last_detail =
          "generativeqc_system_set_periodic_smearing_v1 requires a periodic system handle";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(smearing_width_eh)) {
      std::lock_guard<std::recursive_mutex> lock(context->mutex);
      context->last_detail = "periodic smearing_width_eh must be finite";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    generativeqc::core::PeriodicOccupationScheme mapped =
        generativeqc::core::PeriodicOccupationScheme::Fixed;
    switch (scheme) {
      case GENERATIVEQC_PERIODIC_OCCUPATION_FIXED:
        if (smearing_width_eh != 0.0) {
          std::lock_guard<std::recursive_mutex> lock(context->mutex);
          context->last_detail = "fixed periodic occupations require smearing_width_eh == 0.0";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        mapped = generativeqc::core::PeriodicOccupationScheme::Fixed;
        break;
      case GENERATIVEQC_PERIODIC_OCCUPATION_FERMI_DIRAC:
        mapped = generativeqc::core::PeriodicOccupationScheme::FermiDirac;
        break;
      case GENERATIVEQC_PERIODIC_OCCUPATION_GAUSSIAN:
        mapped = generativeqc::core::PeriodicOccupationScheme::Gaussian;
        break;
      case GENERATIVEQC_PERIODIC_OCCUPATION_METHFESSEL_PAXTON:
        mapped = generativeqc::core::PeriodicOccupationScheme::MethfesselPaxton;
        break;
      default: {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        context->last_detail = "unknown periodic occupation scheme";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    if (mapped != generativeqc::core::PeriodicOccupationScheme::Fixed &&
        !(smearing_width_eh > 0.0)) {
      std::lock_guard<std::recursive_mutex> lock(context->mutex);
      context->last_detail = "smeared periodic occupations require smearing_width_eh > 0.0";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    system->data.periodic.occupation_scheme = mapped;
    system->data.periodic.smearing_width_eh = smearing_width_eh;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

/** Private Python bridge for the correlation source's auxiliary-through-g domain.
 * Normalization remains host metadata work; this does not create a CPU reference
 * context or evaluate integrals. Preparation enforces source-only handle roles.
 * Public system_create and generic CUDA orbital/DF-HF admission are unchanged. */
GENERATIVEQC_API generativeqc_status generativeqc_correlation_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system) {
  return create_system_impl(context, descriptor, system, true);
}

/** Values-only KS DF source admission. Generic orbital/HF roles retain l<=3;
 * this handle cannot authorize nuclear derivatives or a stationary Hessian. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system) {
  return create_system_impl(context, descriptor, system, false, true);
}

/** Private bridge to complete full-range CUDA HF/KS DF, including auxiliary-h response.
 * The handle remains forbidden as an orbital basis or a correlation auxiliary;
 * generic system creation and standalone bulk exports retain their own bounds. */
GENERATIVEQC_API generativeqc_status generativeqc_scf_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system) {
  return create_system_impl(context, descriptor, system, false, false, true);
}

GENERATIVEQC_API generativeqc_status generativeqc_f12_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system) {
  return create_system_impl(context, descriptor, system, false, false, false, true);
}

void generativeqc_system_destroy(generativeqc_system* system) { delete system; }

generativeqc_status generativeqc_system_set_external_electrostatics_v1(
    generativeqc_context* context, generativeqc_system* system,
    const generativeqc_external_electrostatics_descriptor_v1* descriptor) {
  if (!context || !system) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  if (system->correlation_auxiliary || system->ks_auxiliary || system->scf_auxiliary ||
      system->f12_auxiliary) {
    context->last_detail = "external electrostatics require an orbital system handle";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!descriptor) {
    system->data.external_electrostatics = {};
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  if (!generativeqc::api::valid_descriptor(descriptor)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (system->data.periodic.enabled) {
    context->last_detail = "external electrostatics is not supported on periodic PBC systems";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (descriptor->point_count == 0) {
    if (descriptor->point_xyz_bohr != nullptr || descriptor->point_charges != nullptr) {
      context->last_detail = "zero point_count requires NULL point coordinate and charge pointers";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  } else if (descriptor->point_xyz_bohr == nullptr || descriptor->point_charges == nullptr) {
    context->last_detail = "positive point_count requires non-NULL point coordinates and charges";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    generativeqc::core::System probe = system->data;
    probe.external_electrostatics = {};
    probe.external_electrostatics.point_charges.reserve(descriptor->point_count);
    for (size_t i = 0; i < descriptor->point_count; ++i) {
      probe.external_electrostatics.point_charges.push_back(
          {{descriptor->point_xyz_bohr[3 * i + 0], descriptor->point_xyz_bohr[3 * i + 1],
            descriptor->point_xyz_bohr[3 * i + 2]},
           descriptor->point_charges[i]});
    }
    const size_t natoms = probe.atoms.size();
    if (descriptor->periodic_mm_shift_hartree != nullptr) {
      probe.external_electrostatics.periodic_mm_shift.assign(
          descriptor->periodic_mm_shift_hartree, descriptor->periodic_mm_shift_hartree + natoms);
    }
    if (descriptor->periodic_image_response_hartree != nullptr) {
      probe.external_electrostatics.periodic_image_response.assign(
          descriptor->periodic_image_response_hartree,
          descriptor->periodic_image_response_hartree + natoms * natoms);
    }
    std::string detail;
    if (!generativeqc::integrals::validate_external_electrostatics(probe, &detail)) {
      context->last_detail = std::move(detail);
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    // Enforce exact symmetry on the stored matrix after validation passes.
    if (!probe.external_electrostatics.periodic_image_response.empty()) {
      auto& mat = probe.external_electrostatics.periodic_image_response;
      for (size_t i = 0; i < natoms; ++i) {
        for (size_t j = i + 1; j < natoms; ++j) {
          // Halve before summing so large finite entries cannot overflow to inf.
          const double avg = 0.5 * mat[i * natoms + j] + 0.5 * mat[j * natoms + i];
          if (!std::isfinite(avg)) {
            context->last_detail = "periodic image-response matrix symmetric average overflowed";
            return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          }
          mat[i * natoms + j] = avg;
          mat[j * natoms + i] = avg;
        }
      }
    }
    system->data.external_electrostatics = std::move(probe.external_electrostatics);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

}  // extern "C"
