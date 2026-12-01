#ifndef GENERATIVEQC_BUILTIN_BASIS_RECORD_H
#define GENERATIVEQC_BUILTIN_BASIS_RECORD_H

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Exact identity-bearing named basis record query input. */
typedef struct generativeqc_builtin_basis_record_request_v1 {
  uint32_t struct_size, abi_version;
  const char* name;
  uint64_t name_count;
  generativeqc_basis_representation representation;
  uint32_t reserved;
} generativeqc_builtin_basis_record_request_v1;

/** Borrowed canonical BasisSet JSON plus its native source-pack provenance. */
typedef struct generativeqc_builtin_basis_record_v1 {
  uint32_t struct_size, abi_version;
  const char* canonical_name;
  uint64_t canonical_name_count;
  const char* record_json;
  uint64_t record_json_count;
  const char* pack_checksum;
  uint64_t pack_checksum_count;
} generativeqc_builtin_basis_record_v1;

/** @native-contract generativeqc_builtin_basis_record_query_v1
 * @behavior Return the complete canonical BasisSet DTO generated from the same immutable
 * bundled catalog as native basis expansion, including exact decimal strings, selected
 * representation, ECP-free element identity, and source-pack provenance.
 * @inputs Versioned request/output records, an exact byte-counted built-in selector, and a
 * Cartesian or real-spherical representation. The selector is not a path or custom record.
 * @outputs Publishes the canonical name, complete UTF-8 JSON record, and source-pack SHA-256.
 * The JSON includes the BasisSet record checksum; representation participates in that checksum.
 * @lifetime Returned pointers borrow immutable loaded-library storage and require no context.
 * Request name and both records are borrowed only during the call. Output extension tails stay
 * intact. Refusal leaves the output record unchanged.
 * @errors ABI_MISMATCH for incompatible records; INVALID_ARGUMENT for malformed input,
 * unsupported representation, unknown/custom name, aliasing or overflow. No fallback is tried.
 * @execution Synchronous host metadata lookup; no runtime JSON/file read, Python import, device,
 * provider, normalization or scientific admission occurs.
 * @units Name/JSON/checksum counts are bytes; checksum count is 64.
 */
GENERATIVEQC_API generativeqc_status generativeqc_builtin_basis_record_query_v1(
    const generativeqc_builtin_basis_record_request_v1* request,
    generativeqc_builtin_basis_record_v1* record);

#ifdef __cplusplus
}
#endif

#endif
