#pragma once

#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

GENERATIVEQC_API int32_t generativeqc_internal_precision_seed_lease_bytes_fit_v1(
    uint64_t required_bytes, uint64_t optional_bytes, uint64_t maximum_bytes);

#ifdef __cplusplus
}
#endif
