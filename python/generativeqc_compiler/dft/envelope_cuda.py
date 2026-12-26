"""Device lowering of the existing conservative pre-collocation AO domain.

The Python and CUDA bounds share the Gaussian AD coefficient operator. An
independent test-only recurrence and sampled AO jets qualify coverage. This
lowering bounds complete through-order jets from normalized contractions before
any AO is sampled. Unsupported polynomial degrees and arithmetic overflow
retain an AO; a loose region changes cost, never the omission criterion.
"""

from .ao_axis import axis_bound_transitions


def _bound_operator_cpp() -> str:
    """Compress affine bands of the AD operator without runtime table loads.

    Absolute monomial coefficients must be affine in the source degree over
    each contiguous band. Verify that property for the entire bounded domain
    before emitting it; neither the derivative factors nor offsets are supplied
    independently of Gaussian AD.
    """
    columns = axis_bound_transitions(11)
    bands: dict[tuple[int, int], dict[int, float]] = {}
    for degree, column in enumerate(columns):
        for target, factor, exponent in column:
            bands.setdefault((target - degree, exponent), {})[degree] = factor
    lines = []
    for (offset, exponent), factors in sorted(bands.items()):
        first, last = min(factors), max(factors)
        if set(factors) != set(range(first, last + 1)):
            raise ValueError("noncontiguous Gaussian AD bound band")
        slope = (factors[last] - factors[first]) / (last - first) if last > first else 0
        intercept = factors[first] - slope * first
        if any(
            intercept + slope * degree != factor for degree, factor in factors.items()
        ):
            raise ValueError("nonaffine Gaussian AD bound band")
        factor = (
            "double(degree)"
            if slope == 1 and intercept == 0
            else str(intercept)
            if slope == 0
            else f"({intercept} + {slope} * degree)"
        )
        for _ in range(exponent):
            factor = f"ao_bound_multiply({factor}, alpha)"
        target = f"degree + ({offset})"
        condition = f"if (degree >= {first} && degree <= {last}) "
        lines += [
            "      " + condition + "{",
            f"        following[{target}] = ao_bound_add(following[{target}],",
            f"            ao_bound_multiply({factor}, coefficients[degree]));",
            "      }",
        ]
    return "\n".join(lines)


def emit_ao_region_screen_cuda() -> str:
    """Emit allocation-free classification using the caller's dead grid scratch.

    ``bounds`` needs six doubles and flags need one unsigned per global AO.
    They are temporary classification storage, not a second sparse layout.
    The caller binds the resulting domain with ``AoGridBlockLayout`` and must
    preserve its basis, geometry, point range and derivative capability.
    """
    return r"""
namespace {
__device__ double ao_bound_add(double left, double right) {
  if (left == 0) return right;
  if (right == 0) return left;
  return nextafter(left + right, HUGE_VAL);
}
__device__ double ao_bound_multiply(double left, double right) {
  if (left == 0 || right == 0) return 0;
  return nextafter(left * right, HUGE_VAL);
}
__device__ double ao_region_axis_bound(int power, int derivative, double alpha,
                                      double lower, double upper) {
  // Fixed storage is a resource guard, not angular-momentum screening.
  constexpr int maximum_degree = 11;
  if (power < 0 || derivative < 0 || derivative > 3 ||
      power + derivative > maximum_degree || !isfinite(lower) || !isfinite(upper))
    return INFINITY;
  double coefficients[maximum_degree + 1]{};
  coefficients[power] = 1;
  for (int order = 0; order < derivative; ++order) {
    double following[maximum_degree + 1]{};
    for (int degree = 0; degree <= power + order; ++degree) {
@BOUND_OPERATOR@
    }
    for (int degree = 0; degree <= maximum_degree; ++degree)
      coefficients[degree] = following[degree];
  }
  const double maximum = fmax(fabs(lower), fabs(upper));
  const double minimum = lower <= 0 && upper >= 0
                             ? 0 : fmin(fabs(lower), fabs(upper));
  double polynomial = 0, monomial = 1;
  for (int degree = 0; degree <= power + derivative; ++degree) {
    polynomial = ao_bound_add(
        polynomial, ao_bound_multiply(coefficients[degree], monomial));
    monomial = ao_bound_multiply(monomial, maximum);
  }
  if (!isfinite(polynomial)) return INFINITY;
  const double square = fmax(0.0, nextafter(minimum * minimum, -HUGE_VAL));
  const double exponent = fmax(0.0, nextafter(alpha * square, -HUGE_VAL));
  double gaussian = nextafter(exp(-exponent), HUGE_VAL);
  gaussian = ao_bound_multiply(gaussian, 1.0 + 32.0 * 0x1p-52);
  return ao_bound_multiply(polynomial, gaussian);
}

#if defined(__CUDACC__)
// Device-only CTA reduction helper; host axis-bound tests slice before the kernels.
__device__ inline void ao_region_reduce_box(
    const double* points, size_t begin, size_t end, double* out_bounds, int* error) {
  double lo0 = INFINITY, lo1 = INFINITY, lo2 = INFINITY;
  double hi0 = -INFINITY, hi1 = -INFINITY, hi2 = -INFINITY;
  int bad = 0;
  for (size_t point = begin + threadIdx.x; point < end; point += blockDim.x) {
    const double x = points[3 * point];
    const double y = points[3 * point + 1];
    const double z = points[3 * point + 2];
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) bad = 1;
    lo0 = fmin(lo0, x);
    hi0 = fmax(hi0, x);
    lo1 = fmin(lo1, y);
    hi1 = fmax(hi1, y);
    lo2 = fmin(lo2, z);
    hi2 = fmax(hi2, z);
  }
  if (blockDim.x == 1) {
#if defined(__CUDA_ARCH__)
    if (bad) atomicExch(error, 1);
#else
    if (bad) *error = 1;
#endif
    out_bounds[0] = lo0;
    out_bounds[1] = lo1;
    out_bounds[2] = lo2;
    out_bounds[3] = hi0;
    out_bounds[4] = hi1;
    out_bounds[5] = hi2;
    return;
  }
#if defined(__CUDA_ARCH__)
  // Compute the deterministic warp participation mask from blockDim.x rather
  // than active-mask queries so Volta+ independent thread scheduling reconverges
  // all lanes cleanly after the divergent point-scanning loop above.
  const unsigned lane = threadIdx.x & 31U;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned warps = (blockDim.x + 31U) >> 5;
  const unsigned warp_lanes =
      (warp + 1U) * 32U <= blockDim.x ? 32U : (blockDim.x - (warp << 5));
  const unsigned mask = warp_lanes == 32U ? 0xffffffffU : ((1U << warp_lanes) - 1U);
  __syncwarp(mask);
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    const double o_lo0 = __shfl_down_sync(mask, lo0, offset);
    const double o_lo1 = __shfl_down_sync(mask, lo1, offset);
    const double o_lo2 = __shfl_down_sync(mask, lo2, offset);
    const double o_hi0 = __shfl_down_sync(mask, hi0, offset);
    const double o_hi1 = __shfl_down_sync(mask, hi1, offset);
    const double o_hi2 = __shfl_down_sync(mask, hi2, offset);
    const int o_bad = __shfl_down_sync(mask, bad, offset);
    if (lane + offset < warp_lanes) {
      lo0 = fmin(lo0, o_lo0);
      hi0 = fmax(hi0, o_hi0);
      lo1 = fmin(lo1, o_lo1);
      hi1 = fmax(hi1, o_hi1);
      lo2 = fmin(lo2, o_lo2);
      hi2 = fmax(hi2, o_hi2);
      bad |= o_bad;
    }
  }
  __shared__ double s_lo[32][3];
  __shared__ double s_hi[32][3];
  __shared__ int s_bad[32];
  if (lane == 0) {
    s_lo[warp][0] = lo0;
    s_lo[warp][1] = lo1;
    s_lo[warp][2] = lo2;
    s_hi[warp][0] = hi0;
    s_hi[warp][1] = hi1;
    s_hi[warp][2] = hi2;
    s_bad[warp] = bad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < warps; ++w) {
      lo0 = fmin(lo0, s_lo[w][0]);
      hi0 = fmax(hi0, s_hi[w][0]);
      lo1 = fmin(lo1, s_lo[w][1]);
      hi1 = fmax(hi1, s_hi[w][1]);
      lo2 = fmin(lo2, s_lo[w][2]);
      hi2 = fmax(hi2, s_hi[w][2]);
      bad |= s_bad[w];
    }
    if (bad) atomicExch(error, 1);
    out_bounds[0] = lo0;
    out_bounds[1] = lo1;
    out_bounds[2] = lo2;
    out_bounds[3] = hi0;
    out_bounds[4] = hi1;
    out_bounds[5] = hi2;
  }
  __syncthreads();
#else
  if (bad) *error = 1;
  out_bounds[0] = lo0;
  out_bounds[1] = lo1;
  out_bounds[2] = lo2;
  out_bounds[3] = hi0;
  out_bounds[4] = hi1;
  out_bounds[5] = hi2;
#endif
}
#endif

__global__ void ao_region_box_kernel(const double* points, size_t count,
                                    double* bounds, int* error) {
  // The bounded tile scan writes one shared domain, never one box per AO.
  if (blockIdx.x) return;
  ao_region_reduce_box(points, 0, count, bounds, error);
}

__device__ bool ao_region_retained(const double* basis, size_t atoms,
                                  size_t primitives_count, size_t ao,
                                  size_t jets, const double* bounds,
                                  double cutoff, const int* error) {
  if (*error != 0) return true;
  const double* primitives = basis + 3 * atoms;
  const double* records = primitives + 2 * primitives_count;
  const double* record = records + 16 * ao;
  const size_t atom = size_t(record[0]);
  double lower[3], upper[3];
  for (size_t axis = 0; axis < 3; ++axis) {
    lower[axis] = nextafter(bounds[axis] - basis[3 * atom + axis], -HUGE_VAL);
    upper[axis] = nextafter(bounds[3 + axis] - basis[3 * atom + axis], HUGE_VAL);
  }
  const size_t first = size_t(record[1]), end = first + size_t(record[2]);
  const int nterms = int(record[3]);
  // Every summand is nonnegative (fabs * nonnegative axis bound), so total is
  // monotonically nondecreasing and returning true once total > cutoff is exact.
  for (size_t jet = 0; jet < jets; ++jet) {
    double total = 0;
    for (size_t primitive = first; primitive < end; ++primitive) {
      const double alpha = primitives[2 * primitive];
      const double abs_prim = fabs(primitives[2 * primitive + 1]);
      for (int term = 0; term < nterms; ++term) {
        double value = ao_bound_multiply(abs_prim, fabs(record[7 + 4 * term]));
        for (size_t axis = 0; axis < 3; ++axis)
          value = ao_bound_multiply(value, ao_region_axis_bound(
              int(record[4 + 4 * term + axis]), derivatives[jet][axis], alpha,
              lower[axis], upper[axis]));
        total = ao_bound_add(total, value);
        if (total > cutoff) return true;
      }
    }
  }
  return false;
}

__global__ void ao_region_screen_kernel(const double* basis, size_t atoms,
                                       size_t primitives_count, size_t aos,
                                       size_t jets, const double* bounds,
                                       double cutoff, unsigned* selected, int* error) {
  for (size_t ao = size_t(blockIdx.x) * blockDim.x + threadIdx.x; ao < aos;
       ao += size_t(blockDim.x) * gridDim.x) {
    selected[ao] = ao_region_retained(basis, atoms, primitives_count, ao, jets,
                                     bounds, cutoff, error);
  }
}

__global__ void ao_region_boxes_kernel(const double* points, size_t count,
                                      size_t tile_points, size_t tiles,
                                      double* bounds, int* error) {
  for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const size_t begin = tile * tile_points;
    const size_t end = min(count, begin + tile_points);
    ao_region_reduce_box(points, begin, end, bounds + 6 * tile, error);
  }
}

__global__ void ao_region_mask_kernel(const double* basis, size_t atoms,
                                     size_t primitives, size_t aos, size_t jets,
                                     const double* bounds, size_t tiles,
                                     double cutoff, unsigned* masks,
                                     unsigned long long* counts, int* error) {
  const size_t words = (aos + 31) / 32;
  const unsigned lane = threadIdx.x % 32;
  const size_t word = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  for (size_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
    const size_t ao = 32 * word + lane;
    const bool retained = ao < aos && ao_region_retained(
        basis, atoms, primitives, ao, jets, bounds + 6 * tile, cutoff, error);
    const unsigned mask = __ballot_sync(0xffffffff, retained);
    if (!lane && word < words) {
      masks[tile * words + word] = mask;
      atomicAdd(counts + tile + 1, static_cast<unsigned long long>(__popc(mask)));
    }
  }
}

__global__ void ao_region_compact_kernel(const unsigned* masks, size_t words,
                                        size_t tiles, const size_t* offsets,
                                        size_t* indices, bool rebase = false) {
  // Ascending word/lane order is the sorted-unique AO invariant. Only integer
  // prefix sums are parallelized; this is not a scientific reduction.
  __shared__ size_t prefix[5];
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (!threadIdx.x) prefix[4] = rebase ? 0 : offsets[tile];
    __syncthreads();
    for (size_t first = 0; first < words; first += 4) {
      const size_t word = first + warp;
      const unsigned mask = word < words ? masks[tile * words + word] : 0;
      if (!lane) prefix[warp] = __popc(mask);
      __syncthreads();
      if (!threadIdx.x) {
        size_t position = prefix[4];
        for (unsigned group = 0; group < 4; ++group) {
          const size_t count = prefix[group];
          prefix[group] = position;
          position += count;
        }
        prefix[4] = position;
      }
      __syncthreads();
      if (mask & (1U << lane))
        indices[prefix[warp] + __popc(mask & ((1U << lane) - 1U))] = word * 32 + lane;
      __syncthreads();
    }
  }
}
}  // namespace
""".replace("@BOUND_OPERATOR@", _bound_operator_cpp())
