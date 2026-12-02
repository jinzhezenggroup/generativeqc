#pragma once

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_DEFAULT = 0,
  GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_AUDIT = 1,
  GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_VERIFY = 2,
};

typedef struct generativeqc_internal_precision_facade_controls_v1 {
  uint32_t struct_size, abi_version, role, override_mask;
  double defaults[3], requested[3];
} generativeqc_internal_precision_facade_controls_v1;

typedef struct generativeqc_internal_precision_facade_controls_result_v1 {
  uint32_t struct_size, abi_version;
  double controls[3];
} generativeqc_internal_precision_facade_controls_result_v1;

/* Select the three effective SCF controls. Model defaults are supplied by
 * the native defaults owner. Audit and verification use the same strict
 * recipe as native prepared auditors. Missing caller overrides are ignored.
 * Invalid/underflowed controls reject without changing output. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_facade_controls_query_v1(
    const generativeqc_internal_precision_facade_controls_v1* context,
    generativeqc_internal_precision_facade_controls_result_v1* output);

enum {
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_HAS_BUDGET = 1u << 0,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_AUDIT_AUTO = 1u << 1,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_CUDA = 1u << 2,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_KS = 1u << 3,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_METHOD_TRANSPORT = 1u << 4,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_NONLOCAL = 1u << 5,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_FOCK = 1u << 6,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_PROPERTY_QUERY = 1u << 7,
  GENERATIVEQC_INTERNAL_PRECISION_ROUTE_MISSING_PROPERTY = 1u << 8,
};

enum {
  GENERATIVEQC_INTERNAL_PRECISION_KEEP = 0,
  GENERATIVEQC_INTERNAL_PRECISION_BUDGET_BACKEND_UNAVAILABLE = 1,
  GENERATIVEQC_INTERNAL_PRECISION_BUDGET_ATTEMPTS = 2,
  GENERATIVEQC_INTERNAL_PRECISION_AUTO_BACKEND_UNAVAILABLE = 3,
  GENERATIVEQC_INTERNAL_PRECISION_AUTO_ATTEMPT = 4,
  GENERATIVEQC_INTERNAL_PRECISION_PROPERTY_FALLBACK = 5,
};

enum {
  GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_NONE = 0,
  GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_LEGACY_KS = 1,
  GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_METHOD = 2,
};

typedef struct generativeqc_internal_precision_facade_route_v1 {
  uint32_t struct_size, abi_version, flags, reserved;
} generativeqc_internal_precision_facade_route_v1;

typedef struct generativeqc_internal_precision_facade_route_result_v1 {
  uint32_t struct_size, abi_version, route, transport, attempt_count, modes[2];
} generativeqc_internal_precision_facade_route_result_v1;

/* Host-only ordered candidate configuration plan. Facts describe the already
 * resolved model, available transport and existing native budget-Fock policy.
 * Preparation still owns domain/capability admission. A property query uses
 * PROPERTY_QUERY with only MISSING_PROPERTY and METHOD_TRANSPORT as facts.
 * Unknown facts and incompatible descriptors fail without publication. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_facade_route_query_v1(
    const generativeqc_internal_precision_facade_route_v1* context,
    generativeqc_internal_precision_facade_route_result_v1* output);

#ifdef __cplusplus
}
#endif
