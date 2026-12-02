#ifndef GENERATIVEQC_API_AUXILIARY_SYSTEM_INTERNAL_HPP
#define GENERATIVEQC_API_AUXILIARY_SYSTEM_INTERNAL_HPP

#include <cstdint>

#include "generativeqc/generativeqc.h"

extern "C" {
GENERATIVEQC_API generativeqc_status generativeqc_correlation_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system);
GENERATIVEQC_API generativeqc_status generativeqc_ks_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system);
GENERATIVEQC_API generativeqc_status generativeqc_scf_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system);
}

namespace generativeqc::api {

inline bool valid_auxiliary_role(std::uint32_t role) noexcept {
  return role == GENERATIVEQC_AUXILIARY_ROLE_CORRELATION ||
         role == GENERATIVEQC_AUXILIARY_ROLE_KS || role == GENERATIVEQC_AUXILIARY_ROLE_SCF;
}

inline generativeqc_status create_auxiliary_system_by_role(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    std::uint32_t role, generativeqc_system** system) {
  switch (role) {
    case GENERATIVEQC_AUXILIARY_ROLE_CORRELATION:
      return generativeqc_correlation_auxiliary_system_create_v1(context, descriptor, system);
    case GENERATIVEQC_AUXILIARY_ROLE_KS:
      return generativeqc_ks_auxiliary_system_create_v1(context, descriptor, system);
    case GENERATIVEQC_AUXILIARY_ROLE_SCF:
      return generativeqc_scf_auxiliary_system_create_v1(context, descriptor, system);
    default:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

}  // namespace generativeqc::api

#endif
