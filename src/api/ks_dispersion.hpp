#pragma once

#include "generativeqc/generativeqc.h"

/** Private detached copies of a complete D4+gCP transaction and its gCP term.
 * Each optional gradient buffer has exactly 3*atom_count entries. No query
 * executes missing derivatives; energy-only receipts reject gradient requests. */
struct generativeqc_ks_composite_correction_result_v1 {
  uint32_t struct_size, abi_version;
  double energy, gcp_energy;
  double* gradient;
  uint64_t gradient_count;
  double* gcp_gradient;
  uint64_t gcp_gradient_count;
};

/** Private composite r2SCAN-3c D4(BJ)-EEQ-ATM + gCP batch item output.
 * Combined energy and gradient are published only when both components succeed
 * and produce finite values; failed items publish NaN energy without touching
 * combined gradient buffers. */
struct generativeqc_r2scan3c_batch_item_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_status status;
  generativeqc_status d4_status;
  generativeqc_status gcp_status;
  generativeqc_backend d4_backend;
  generativeqc_backend gcp_backend;
  uint32_t reserved;
  double energy;
  double d4_energy;
  double d4_two_body_energy;
  double d4_atm_energy;
  double gcp_energy;
  double* gradient;
  uint64_t gradient_count;
  double* d4_gradient;
  uint64_t d4_gradient_count;
  double* gcp_gradient;
  uint64_t gcp_gradient_count;
  double* charges;
  uint64_t charge_count;
};

/** Private name-to-MethodIR metadata for the Python constructor. Borrowed
 * strings live as long as the selected native library. */
struct generativeqc_ks_catalog_binding_v1 {
  uint32_t struct_size, abi_version;
  const char* identifier;
  const char* identity;
  uint32_t spin;
};

/** How the facade presents a complete named model to its electronic owner.
 * This is not a claim that the selected backend supports any derivative,
 * provider layout, capacity, or basis for a particular system. */
enum generativeqc_ks_catalog_correction_role : uint32_t {
  GENERATIVEQC_KS_CATALOG_CORRECTION_MISS = 0,
  GENERATIVEQC_KS_CATALOG_CORRECTION_NONE = 1,
  GENERATIVEQC_KS_CATALOG_CORRECTION_DETACHED = 2,
  GENERATIVEQC_KS_CATALOG_CORRECTION_INTRINSIC = 3,
  GENERATIVEQC_KS_CATALOG_CORRECTION_BOUND = 4,
};

struct generativeqc_ks_catalog_binding_v2 {
  uint32_t struct_size, abi_version;
  const char* identifier;
  const char* identity;
  uint32_t spin;
  generativeqc_ks_catalog_correction_role correction_role;
  int32_t facade_carrier;
};

struct generativeqc_ks_catalog_binding_v3 {
  uint32_t struct_size, abi_version;
  const char* identifier;
  const char* identity;
  uint32_t spin;
  generativeqc_ks_catalog_correction_role correction_role;
  int32_t facade_carrier;
  const char* graph_data;
  size_t graph_size;
  const char* manifest_identity;
};

struct generativeqc_ks_catalog_execution_policy_result_v1 {
  uint32_t struct_size, abi_version;
  int32_t xc_level, vv10_level;
  const char* scf_domain;
  uint32_t has_nonlocal_correlation;
};

struct generativeqc_ks_catalog_execution_policy_result_v2 {
  uint32_t struct_size, abi_version;
  int32_t backend, xc_level, vv10_level;
  const char* scf_domain;
  uint32_t has_nonlocal_correlation;
};

extern "C" {
/** Query the same selector table used by SDK preparation and the CLI, without
 * opening a context. A successful miss clears all fields after the ABI tags. */
GENERATIVEQC_API generativeqc_status
generativeqc_ks_catalog_lookup_v1(const char* name, size_t name_size, generativeqc_backend backend,
                                  generativeqc_ks_catalog_binding_v1* output);
/** The same backend-bound selection plus the complete program's correction role.
 * A miss clears all fields after the ABI tags; errors leave output unchanged. */
GENERATIVEQC_API generativeqc_status
generativeqc_ks_catalog_lookup_v2(const char* name, size_t name_size, generativeqc_backend backend,
                                  generativeqc_ks_catalog_binding_v2* output);
/** Like v2, with a versioned MethodIR construction record and manifest digest.
 * All strings and the length-delimited graph borrow immutable library storage.
 * This query performs no graph construction, setup or resource admission. */
GENERATIVEQC_API generativeqc_status
generativeqc_ks_catalog_lookup_v3(const char* name, size_t name_size, generativeqc_backend backend,
                                  generativeqc_ks_catalog_binding_v3* output);
/** Resolve omitted Python named-CPU grid prescriptions for the exact catalog
 * selector and identity. Version zero means implicit XC; otherwise the input
 * grid is not replaced, and explicit_level is used only for version 4.
 * Nonnegative output levels describe version-4 grids; -1 preserves the
 * caller's primary grid or shared-by-default secondary grid. An explicit
 * secondary grid takes precedence at the caller. The same bound electronic
 * program supplies the SCF domain and presence of nonlocal correlation; the
 * domain string is borrowed from immutable library storage. This does not
 * change SDK grid defaults or imply per-system support. Failure is transactional. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_catalog_execution_policy_v1(
    const char* name, size_t name_size, const char* identity, size_t identity_size, uint32_t tight,
    uint32_t explicit_version, uint32_t explicit_level,
    generativeqc_ks_catalog_execution_policy_result_v1* output);
/** Resolve facade execution defaults for an exact selector/identity present on
 * the requested backend. This additive query leaves v1 CPU-only. The returned
 * SCF domain is the catalog's preparation-input domain; any runtime CUDA
 * specialization remains selected by native execution after its own gates.
 * Grid levels and nonlocal-grid precedence match v1. The backend is echoed in
 * the receipt. No system, endpoint or resource admission is performed, and
 * failure is transactional. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_catalog_execution_policy_v2(
    const char* name, size_t name_size, const char* identity, size_t identity_size,
    generativeqc_backend backend, uint32_t tight, uint32_t explicit_version,
    uint32_t explicit_level, generativeqc_ks_catalog_execution_policy_result_v2* output);
/** Backend-neutral method registry transport for compiled public named programs.
 * A successful miss writes zero; invalid inputs leave output
 * unchanged. A carrier identifies a registry row, not contextual admission. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_catalog_registry_carrier_v1(const char* name,
                                                                                 size_t name_size,
                                                                                 int32_t* carrier);
/** Private exact-identity discovery. NULL name means the library has no complete
 * matching program, not permission to substitute a similar functional. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_catalog_name_v1(const char* identity,
                                                                     generativeqc_backend backend,
                                                                     const char** name);
/** Return the shared CPU DF energy inventory selector for an exact MethodIR
 * digest. A successful miss publishes NULL and never chooses Direct J/K. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_cpu_df_energy_program_v1(const char* identity,
                                                                              const char** name);
/** Return the explicit CPU DF-JK hybrid inventory selector for an exact
 * MethodIR digest (PBE0 RKS/UKS). A successful miss publishes NULL and never
 * substitutes DF-J or Direct J/K. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_cpu_df_jk_program_v1(const char* identity,
                                                                          const char** name);
/** Read completed correction outputs from the last successful item transaction.
 * Optional buffers copy only existing work; a missing gradient is NOT_IMPLEMENTED.
 * D3 uses two_body_energy for its complete correction, including ATM if enabled. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_batch_dispersion_result_v1(
    const generativeqc_batch*, uint32_t, generativeqc_d4_batch_item_result_descriptor*);
GENERATIVEQC_API generativeqc_status generativeqc_ks_batch_composite_correction_result_v1(
    const generativeqc_batch*, uint32_t, generativeqc_ks_composite_correction_result_v1*);
GENERATIVEQC_API const char* generativeqc_ks_batch_dispersion_variant_v1(const generativeqc_batch*,
                                                                         uint32_t);
GENERATIVEQC_API generativeqc_status generativeqc_ks_batch_d3_diagnostic_v1(
    const generativeqc_batch*, uint32_t, generativeqc_d3_runtime_diagnostic*);
GENERATIVEQC_API generativeqc_status generativeqc_ks_batch_d4_diagnostic_v1(
    const generativeqc_batch*, uint32_t, generativeqc_d4_runtime_diagnostic*);
/** Execute a canonical r2SCAN-3c D4+gCP composite ragged batch transaction in
 * C++ on an r2SCAN-3c prepared D4 batch handle. Evaluates D4 and gCP and sums
 * energies and requested gradients natively with per-item failure isolation. */
GENERATIVEQC_API generativeqc_status generativeqc_r2scan3c_correction_batch_execute_v1(
    generativeqc_d4_batch* batch, const generativeqc_d4_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_r2scan3c_batch_item_result_v1* results,
    uint32_t result_count);
}
