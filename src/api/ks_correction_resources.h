#pragma once

#include <stddef.h>
#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Internal shape-only quote for the complete named r2SCAN-3c correction.
 * Returns five D4 fields, two gCP fields, and the equal-share cap. */
GENERATIVEQC_API generativeqc_status
generativeqc_resource_ks_r2scan3c_v1(generativeqc_backend backend, const uint32_t* atom_counts,
                                     uint32_t system_count, uint64_t* output, size_t count);

#ifdef __cplusplus
}
#endif
