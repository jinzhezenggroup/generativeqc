#pragma once

// Only CUDA types and annotations are needed by the host planner.
#define __host__
#define __device__
#define __forceinline__ inline

using cudaStream_t = void*;
enum cudaError_t { cudaSuccess, cudaErrorInvalidValue, cudaErrorNotSupported };
