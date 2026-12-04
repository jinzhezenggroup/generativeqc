#ifndef GENERATIVEQC_GENERATIVEQC_H
#define GENERATIVEQC_GENERATIVEQC_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(GENERATIVEQC_BUILDING_LIBRARY)
#define GENERATIVEQC_API __declspec(dllexport)
#else
#define GENERATIVEQC_API __declspec(dllimport)
#endif
#else
#define GENERATIVEQC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GENERATIVEQC_ABI_VERSION 0u

typedef int32_t generativeqc_status;
enum {
  GENERATIVEQC_STATUS_SUCCESS = 0,
  GENERATIVEQC_STATUS_INVALID_ARGUMENT = 1,
  GENERATIVEQC_STATUS_ABI_MISMATCH = 2,
  GENERATIVEQC_STATUS_NOT_IMPLEMENTED = 3,
  GENERATIVEQC_STATUS_NOT_CONVERGED = 4,
  /** Compatibility name retained for the original HF-only ABI. */
  GENERATIVEQC_STATUS_SCF_NOT_CONVERGED = GENERATIVEQC_STATUS_NOT_CONVERGED,
  GENERATIVEQC_STATUS_NUMERICAL_FAILURE = 5,
  GENERATIVEQC_STATUS_CUDA_ERROR = 6,
  GENERATIVEQC_STATUS_OUT_OF_MEMORY = 7,
  GENERATIVEQC_STATUS_INTERNAL_ERROR = 8,
  /**
   * A run has been prepared but the precision-provenance query ran before a
   * completed execution (or after one that threw). Not an error in the run
   * itself: the \p fp64 record is simply not yet populated. Serializing callers
   * treat this as "no provenance yet" (e.g. Python returns None).
   */
  GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE = 9,
  /** Explicit finite scalar-work policy refused execution; not memory exhaustion. */
  GENERATIVEQC_STATUS_RESOURCE_LIMIT = 10
};

#include "generativeqc/generated_method_ids.h"

/* Modular public C ABI domain headers (order-sensitive; included inside extern "C"). */
/* clang-format off */
#include "generativeqc/c_api/types.h"
#include "generativeqc/c_api/scf_dft_types.h"
#include "generativeqc/c_api/resources_cbs.h"
#include "generativeqc/c_api/response.h"
#include "generativeqc/c_api/system_hf.h"
#include "generativeqc/c_api/calculation_batch.h"
#include "generativeqc/c_api/dispersion_nonlocal.h"
/* clang-format on */

#ifdef __cplusplus
}
#endif

#endif
