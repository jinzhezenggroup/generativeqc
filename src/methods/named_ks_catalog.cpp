#include "methods/named_ks_catalog.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "api/ks_dispersion.hpp"
#include "dft/grid.hpp"
#include "generativeqc/method_catalog.h"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_geometry_identity.hpp"
#include "molecule/basis_template.hpp"
#include "native_method_catalog.hpp"

namespace generativeqc::methods::named_ks {

std::span<const Method> methods() noexcept { return generated::kMethods; }

const Method* find_method(std::string_view name) noexcept { return generated::find_method(name); }

const Method* cpu_df_energy_program(std::string_view identity) noexcept {
  if (identity.empty()) return nullptr;
  for (const auto name :
       {"lda_xc_pw-rks", "lda_xc_pw-uks", "pbe-rks", "pbe-uks", "r2scan-rks", "r2scan-uks"}) {
    const auto* entry = find_method(name);
    if (entry && entry->cpu && entry->identity == identity) return entry;
  }
  return nullptr;
}

const Method* cpu_df_jk_program(std::string_view identity) noexcept {
  if (identity.empty()) return nullptr;
  for (const auto name : {"pbe0-rks", "pbe0-uks"}) {
    const auto* entry = find_method(name);
    if (entry && entry->cpu && entry->identity == identity && entry->exchange_count == 1 &&
        !entry->dispersion.kind && !entry->nonlocal.variant)
      return entry;
  }
  return nullptr;
}

const Method* cpu_r2scan3c_host_program(std::string_view identity) noexcept {
  if (identity.empty()) return nullptr;
  for (const auto selector : {"r2scan-3c-rks", "r2scan-3c-uks"}) {
    const auto* entry = find_method(selector);
    if (entry && entry->cpu && entry->identity == identity && entry->bound_basis &&
        entry->dispersion.kind == 3 && entry->dispersion.composite_profile == 1 &&
        !entry->exchange_count && !entry->nonlocal.variant)
      return entry;
  }
  return nullptr;
}

std::span<const generativeqc_ks_semilocal_component> components(const Method& method) noexcept {
  return std::span(generated::kComponents).subspan(method.component_offset, method.component_count);
}

std::span<const generativeqc_ks_exchange_term> exchanges(const Method& method) noexcept {
  return std::span(generated::kExchanges).subspan(method.exchange_offset, method.exchange_count);
}

void electronic_options(const Method& entry, generativeqc_ks_options& candidate) noexcept {
  candidate.scf_domain = entry.domain.data();
  candidate.spin_channels = entry.spin;
  candidate.semilocal_components = components(entry).data();
  candidate.semilocal_component_count = entry.component_count;
  candidate.semilocal_range_omega = entry.range_omega;
  candidate.exchange_terms = entry.exchange_count ? exchanges(entry).data() : nullptr;
  candidate.exchange_term_count = entry.exchange_count;
  candidate.has_nonlocal_correlation = entry.nonlocal.variant != 0;
  candidate.nonlocal_variant = entry.nonlocal.variant;
  candidate.nonlocal_b = entry.nonlocal.b;
  candidate.nonlocal_c = entry.nonlocal.c;
  candidate.nonlocal_coefficient = entry.nonlocal.coefficient;
}

void validate_bound_basis(const Method& method, const core::System& system) {
  if (!method.bound_basis) return;
  if (system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "named composite requires its exact spherical defining basis");
  const bool template_has_ecp = method.bound_basis->ecp_term_count != 0;
  if (!template_has_ecp && (!system.ecp_terms.empty() ||
                            std::any_of(system.atoms.begin(), system.atoms.end(),
                                        [](const auto& atom) { return atom.ecp_core != 0; })))
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "named composite requires its exact spherical all-electron basis");
  std::vector<generativeqc_atom> atoms;
  atoms.reserve(system.atoms.size());
  for (const auto& atom : system.atoms)
    atoms.push_back({atom.atomic_number, atom.position[0], atom.position[1], atom.position[2]});
  const auto expanded =
      molecule::expand_basis_template(*method.bound_basis, atoms, GENERATIVEQC_BASIS_SPHERICAL);
  core::System reference;
  reference.atoms = system.atoms;
  for (std::size_t index = 0; index < reference.atoms.size(); ++index)
    reference.atoms[index].ecp_core = expanded.core_electrons[index];
  reference.charge = system.charge;
  reference.multiplicity = system.multiplicity;
  reference.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& shell : expanded.shells) {
    core::Shell target{shell.atom_index, shell.angular_momentum, {}};
    for (std::size_t index = shell.primitive_offset;
         index < shell.primitive_offset + shell.primitive_count; ++index) {
      const auto& primitive = expanded.primitives[index];
      target.primitives.push_back({primitive.exponent, primitive.coefficient});
    }
    reference.shells.push_back(std::move(target));
  }
  reference.ecp_terms.reserve(expanded.ecp_terms.size());
  for (const auto& term : expanded.ecp_terms)
    reference.ecp_terms.push_back(
        {term.atom_index, term.channel, term.power, term.exponent, term.coefficient});
  std::string detail;
  const auto status = molecule::validate_and_normalize(reference, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) throw MethodError(status, detail);
  if (!molecule::BasisGeometryIdentity(reference).matches(system) ||
      reference.ecp_terms != system.ecp_terms)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "orbital basis differs from the named method's defining snapshot");
}

}  // namespace generativeqc::methods::named_ks

extern "C" const char* generativeqc_bound_basis_record_v1(const char* method_name) {
  if (!method_name || !*method_name) return nullptr;
  const auto* method = generativeqc::methods::named_ks::find_method(method_name);
  if (!method || !method->bound_basis) return nullptr;
  return generativeqc::methods::named_ks::generated::bound_basis_canonical_json(
      method->bound_basis);
}

extern "C" const char* generativeqc_r2scan3c_basis_record_v1(void) {
  const auto* method = generativeqc::methods::named_ks::find_method("r2scan-3c-rks");
  if (!method || method->bound_basis != &generativeqc::methods::named_ks::generated::kBoundBasis ||
      method->basis_name != generativeqc::methods::named_ks::generated::kBoundBasisName ||
      method->basis_identity != generativeqc::methods::named_ks::generated::kBoundBasisIdentity)
    return nullptr;
  return generativeqc::methods::named_ks::generated::kBoundBasisCanonicalJson;
}

namespace {
bool valid_method_identity(std::string_view identity) noexcept {
  return identity.size() == 64 && std::all_of(identity.begin(), identity.end(), [](char digit) {
           return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f');
         });
}
}  // namespace

extern "C" generativeqc_status generativeqc_ks_catalog_name_v1(const char* identity,
                                                               generativeqc_backend backend,
                                                               const char** name) {
  if (!identity || !name ||
      (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view requested(identity);
  if (!valid_method_identity(requested)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *name = nullptr;
  for (const auto& entry : generativeqc::methods::named_ks::methods())
    if (entry.identity == requested &&
        (backend == GENERATIVEQC_BACKEND_CUDA ? entry.cuda : entry.cpu)) {
      *name = entry.name.data();
      break;
    }
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" generativeqc_status generativeqc_ks_cpu_df_energy_program_v1(const char* identity,
                                                                        const char** name) {
  if (!identity || !name || !valid_method_identity(identity))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* entry = generativeqc::methods::named_ks::cpu_df_energy_program(identity);
  *name = entry ? entry->name.data() : nullptr;
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" generativeqc_status generativeqc_ks_cpu_df_jk_program_v1(const char* identity,
                                                                    const char** name) {
  if (!identity || !name || !valid_method_identity(identity))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* entry = generativeqc::methods::named_ks::cpu_df_jk_program(identity);
  *name = entry ? entry->name.data() : nullptr;
  return GENERATIVEQC_STATUS_SUCCESS;
}

namespace {
bool disjoint(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) noexcept {
  if (!first_bytes || !second_bytes) return true;
  const auto first_address = reinterpret_cast<std::uintptr_t>(first);
  const auto second_address = reinterpret_cast<std::uintptr_t>(second);
  const auto maximum = std::numeric_limits<std::uintptr_t>::max();
  if (first_bytes > maximum - first_address || second_bytes > maximum - second_address)
    return false;
  return first_address + first_bytes <= second_address ||
         second_address + second_bytes <= first_address;
}

template <typename Binding>
generativeqc_status catalog_binding(const char* name, std::size_t name_size,
                                    generativeqc_backend backend, Binding* output) {
  if (!output || output->struct_size != sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION || !name || !name_size || name_size > 256 ||
      (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) ||
      !disjoint(output, sizeof(*output), name, name_size))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view selector(name, name_size);
  if (selector.find('\0') != std::string_view::npos) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto* entry = generativeqc::methods::named_ks::find_method(selector);
  Binding binding{};
  binding.struct_size = sizeof(binding);
  binding.abi_version = GENERATIVEQC_ABI_VERSION;
  if (entry && (backend == GENERATIVEQC_BACKEND_CUDA ? entry->cuda : entry->cpu)) {
    binding.identifier = entry->source.data();
    binding.identity = entry->identity.data();
    binding.spin = entry->spin;
    if constexpr (requires { binding.correction_role; }) {
      binding.facade_carrier = entry->registry_carrier;
      if (entry->bound_basis || entry->dispersion.composite_profile || entry->pt2.active())
        binding.correction_role = GENERATIVEQC_KS_CATALOG_CORRECTION_BOUND;
      else if (!entry->dispersion.kind)
        binding.correction_role = GENERATIVEQC_KS_CATALOG_CORRECTION_NONE;
      else if (entry->registry_carrier == GENERATIVEQC_METHOD_PBE_D4_RKS)
        binding.correction_role = GENERATIVEQC_KS_CATALOG_CORRECTION_INTRINSIC;
      else
        binding.correction_role = GENERATIVEQC_KS_CATALOG_CORRECTION_DETACHED;
    }
    if constexpr (requires { binding.graph_data; }) {
      const auto& graph =
          generativeqc::methods::named_ks::generated::kGraphs[static_cast<std::size_t>(
              entry - generativeqc::methods::named_ks::generated::kMethods.data())];
      binding.graph_data = graph.data.data();
      binding.graph_size = graph.data.size();
      binding.manifest_identity = graph.manifest_identity.data();
    }
  }
  *output = binding;
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace

extern "C" generativeqc_status generativeqc_ks_catalog_lookup_v1(
    const char* name, std::size_t name_size, generativeqc_backend backend,
    generativeqc_ks_catalog_binding_v1* output) {
  return catalog_binding(name, name_size, backend, output);
}

extern "C" generativeqc_status generativeqc_ks_catalog_lookup_v2(
    const char* name, std::size_t name_size, generativeqc_backend backend,
    generativeqc_ks_catalog_binding_v2* output) {
  return catalog_binding(name, name_size, backend, output);
}

extern "C" generativeqc_status generativeqc_ks_catalog_lookup_v3(
    const char* name, std::size_t name_size, generativeqc_backend backend,
    generativeqc_ks_catalog_binding_v3* output) {
  return catalog_binding(name, name_size, backend, output);
}

namespace {
struct CatalogExecutionPolicyValues {
  std::int32_t xc_level;
  std::int32_t vv10_level;
  std::uint32_t has_nonlocal_correlation;
};

CatalogExecutionPolicyValues catalog_execution_policy_values(
    const generativeqc::methods::named_ks::Method& entry, std::uint32_t tight,
    std::uint32_t explicit_version, std::uint32_t explicit_level) noexcept {
  using generativeqc::dft::kDefaultTreutlerLevel;
  using generativeqc::dft::kTightTreutlerLevel;
  const auto default_level = tight ? kTightTreutlerLevel : kDefaultTreutlerLevel;
  const auto level = explicit_version ? explicit_level : default_level;
  const bool treutler = !explicit_version || explicit_version == 4;
  const std::uint32_t nonlocal = entry.nonlocal.variant != 0;
  const bool split = nonlocal && treutler && level != kDefaultTreutlerLevel;
  return {explicit_version ? -1 : static_cast<std::int32_t>(level),
          split ? static_cast<std::int32_t>(kDefaultTreutlerLevel) : -1, nonlocal};
}
}  // namespace

extern "C" generativeqc_status generativeqc_ks_catalog_execution_policy_v1(
    const char* name, std::size_t name_size, const char* identity, std::size_t identity_size,
    std::uint32_t tight, std::uint32_t explicit_version, std::uint32_t explicit_level,
    generativeqc_ks_catalog_execution_policy_result_v1* output) {
  if (!output || output->struct_size != sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION || !name || !name_size || name_size > 256 ||
      !identity || identity_size != 64 || tight > 1 || explicit_version > 4 ||
      (explicit_version == 4 ? explicit_level > 9 : explicit_level != 0) ||
      !disjoint(output, sizeof(*output), name, name_size) ||
      !disjoint(output, sizeof(*output), identity, identity_size))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view selector(name, name_size), digest(identity, identity_size);
  if (selector.find('\0') != std::string_view::npos || !valid_method_identity(digest))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* entry = generativeqc::methods::named_ks::find_method(selector);
  if (!entry || !entry->cpu || entry->identity != digest)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto values =
      catalog_execution_policy_values(*entry, tight, explicit_version, explicit_level);
  *output = {sizeof(*output),   GENERATIVEQC_ABI_VERSION, values.xc_level,
             values.vv10_level, entry->domain.data(),     values.has_nonlocal_correlation};
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" generativeqc_status generativeqc_ks_catalog_execution_policy_v2(
    const char* name, std::size_t name_size, const char* identity, std::size_t identity_size,
    generativeqc_backend backend, std::uint32_t tight, std::uint32_t explicit_version,
    std::uint32_t explicit_level, generativeqc_ks_catalog_execution_policy_result_v2* output) {
  if (!output || output->struct_size != sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION || !name || !name_size || name_size > 256 ||
      !identity || identity_size != 64 ||
      (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) ||
      tight > 1 || explicit_version > 4 ||
      (explicit_version == 4 ? explicit_level > 9 : explicit_level != 0) ||
      !disjoint(output, sizeof(*output), name, name_size) ||
      !disjoint(output, sizeof(*output), identity, identity_size))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view selector(name, name_size), digest(identity, identity_size);
  if (selector.find('\0') != std::string_view::npos || !valid_method_identity(digest))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* entry = generativeqc::methods::named_ks::find_method(selector);
  if (!entry || !(backend == GENERATIVEQC_BACKEND_CUDA ? entry->cuda : entry->cpu) ||
      entry->identity != digest)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto values =
      catalog_execution_policy_values(*entry, tight, explicit_version, explicit_level);
  *output = {sizeof(*output),
             GENERATIVEQC_ABI_VERSION,
             static_cast<std::int32_t>(backend),
             values.xc_level,
             values.vv10_level,
             entry->domain.data(),
             values.has_nonlocal_correlation};
  return GENERATIVEQC_STATUS_SUCCESS;
}

extern "C" generativeqc_status generativeqc_ks_catalog_registry_carrier_v1(const char* name,
                                                                           std::size_t name_size,
                                                                           std::int32_t* carrier) {
  if (!name || !name_size || name_size > 256 || !carrier ||
      !disjoint(carrier, sizeof(*carrier), name, name_size))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view selector(name, name_size);
  if (selector.find('\0') != std::string_view::npos) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto* entry = generativeqc::methods::named_ks::find_method(selector);
  *carrier = entry ? entry->registry_carrier : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Private additive named-program transport. A zero selection is an explicit
 * compiler/custom/old-catalog route, not failure or scientific fallback. An
 * actual refusal is transactional and must never be retried through Python.
 * Name/identity are complete counted strings; an empty name permits exact-IR
 * lookup, while an empty identity permits an explicit SDK named-default query.
 * Selected component/domain/exchange pointers are immutable library-owned data;
 * preserve that library until preparation has copied the descriptor. */
extern "C" GENERATIVEQC_API generativeqc_status generativeqc_ks_catalog_plan_v1(
    const char* name, std::size_t name_size, const char* identity, std::size_t identity_size,
    generativeqc_backend backend, generativeqc_ks_options* output, std::uint32_t* selected) {
  if (!output || !selected || output->struct_size < sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION || name_size > 256 || (name_size && !name) ||
      (identity_size && !identity) || (!name_size && !identity_size) ||
      (identity_size && identity_size != 64) ||
      (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) ||
      !disjoint(output, output->struct_size, selected, sizeof(*selected)) ||
      !disjoint(output, output->struct_size, name, name_size) ||
      !disjoint(output, output->struct_size, identity, identity_size) ||
      !disjoint(selected, sizeof(*selected), name, name_size) ||
      !disjoint(selected, sizeof(*selected), identity, identity_size))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const std::string_view domain(output->scf_domain ? output->scf_domain : "");
  if ((output->scf_domain &&
       (!disjoint(output, output->struct_size, domain.data(), domain.size() + 1) ||
        !disjoint(selected, sizeof(*selected), domain.data(), domain.size() + 1))) ||
      output->element_radius_count > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
      !disjoint(output, output->struct_size, output->element_radii,
                static_cast<std::size_t>(output->element_radius_count) * sizeof(double)) ||
      !disjoint(selected, sizeof(*selected), output->element_radii,
                static_cast<std::size_t>(output->element_radius_count) * sizeof(double)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::string_view requested_name(name ? name : "", name_size);
  const std::string_view requested_identity(identity ? identity : "", identity_size);
  if (requested_name.find('\0') != std::string_view::npos ||
      !std::all_of(requested_identity.begin(), requested_identity.end(), [](char character) {
        return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'f');
      }))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  using namespace generativeqc::methods::named_ks;
  const Method* entry = nullptr;
  if (!requested_name.empty()) {
    entry = find_method(requested_name);
  } else {
    for (const auto& candidate : methods()) {
      if (candidate.identity == requested_identity &&
          (backend == GENERATIVEQC_BACKEND_CUDA ? candidate.cuda : candidate.cpu)) {
        entry = &candidate;
        break;
      }
    }
  }
  if (!entry || entry->dispersion.kind || entry->pt2.active() ||
      (!requested_identity.empty() && entry->identity != requested_identity) ||
      !(backend == GENERATIVEQC_BACKEND_CUDA ? entry->cuda : entry->cpu) ||
      (output->scf_domain && entry->domain != domain)) {
    *selected = 0;
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  auto candidate = *output;
  electronic_options(*entry, candidate);
  // Capacity is caller execution policy, never part of scientific identity.
  // In particular, a zero budget remains zero and preparation rejects it.
  *output = candidate;
  *selected = 1;
  return GENERATIVEQC_STATUS_SUCCESS;
}
