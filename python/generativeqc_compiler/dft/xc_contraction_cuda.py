"""Bounded native XC matrix schedules generated from the compact bilinear.

Qualified shared-memory contractions reuse each density/AO load across a tile.
The conservative production fallback remains the already-qualified 16x16 shape.
Potential assembly packs the scalar/spatial coefficients into the dead density
work panels, then evaluates a symmetric cross product. The tiled path also
folds the deterministic three-channel point-total reduction into the potential
launch. No library handle, provider workspace, global allocation, screening or
precision change is needed.
"""

from dataclasses import dataclass
from typing import Any

from generativeqc_compiler.integral.cuda import CudaEmitter

from .xc_bilinear import ao_pair_bilinear, symmetric_density_element
from .xc_density_lowering import emit_density_binding
from .xc_density_provider import emit_density_provider
from .xc_potential_lowering import emit_potential_portfolio


def tiled_potential_split_k(
    tile_pairs: int, count: int, *, tile: int = 16, accumulate: bool = True
) -> int:
    """Return the point-axis split-K factor for FP64 tiled XC potential assembly.

    Compact AO bases produce only 10-100 upper-triangle tile pairs, which
    under-saturate high-SM GPUs across multi-thousand-point grid tiles.
    Splitting along the point axis raises CTA count toward ~384 with zero extra
    workspace while preserving the non-atomic store path (split_k == 1) when
    output is not pre-initialized (accumulate == False), for large AO bases
    (tile_pairs >= 256), or for short point tiles (count < 4 * tile).
    """
    if not accumulate or tile_pairs <= 0 or tile_pairs >= 256 or count < 4 * tile:
        return 1
    target_splits = (384 + tile_pairs - 1) // tile_pairs
    max_splits = count // (4 * tile)
    return max(1, min(32, target_splits, max_splits))


@dataclass(frozen=True, slots=True)
class XcMatrixSchedule:
    """One compiler-owned CUDA matrix tile with explicit resource admission.

    Alternative tiles are compile/tuning candidates only. Production keeps the
    qualified 16x16 schedule unless a caller explicitly selects another legal
    candidate and independently qualifies it.
    """

    tile: int

    def __post_init__(self) -> None:
        if type(self.tile) is not int or self.tile < 1 or self.tile & (self.tile - 1):
            raise ValueError("XC matrix tile must be a positive power of two")
        # All three totals channels need an x lane; larger tiles can exceed
        # CUDA block/shared-memory limits. Direct emitters share this boundary.
        if self.tile not in (8, 16, 32):
            raise ValueError("XC matrix tile must be a supported candidate (8, 16, 32)")

    @property
    def threads(self) -> int:
        return self.tile * self.tile

    @property
    def density_shared_bytes(self) -> int:
        return 2 * self.tile * (self.tile + 1) * 8

    @property
    def potential_shared_bytes(self) -> int:
        # Four FP64 panels, exact-scaling flags and two shared tile indices.
        return (4 * 8 + 1) * self.tile * (self.tile + 1) + 16

    @property
    def shared_bytes(self) -> int:
        return max(self.density_shared_bytes, self.potential_shared_bytes)

    @property
    def additional_workspace_bytes(self) -> int:
        """The tiled candidates reuse already-borrowed AO/work panels."""

        return 0

    def admitted(
        self,
        n: int,
        count: int,
        *,
        spins: int = 1,
        work_jets: int = 1,
        maximum_threads_per_block: int = 1024,
        maximum_shared_bytes: int = 48 * 1024,
        maximum_grid_dimension: int = 65535,
    ) -> bool:
        """Check launch/resource legality without making a profitability claim."""

        for label, value in (
            ("AO count", n),
            ("point count", count),
            ("spin count", spins),
            ("work jet count", work_jets),
            ("maximum threads", maximum_threads_per_block),
            ("maximum shared bytes", maximum_shared_bytes),
            ("maximum grid dimension", maximum_grid_dimension),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        tiles = (n + self.tile - 1) // self.tile
        point_tiles = (count + self.tile - 1) // self.tile
        tile_pairs = tiles * (tiles + 1) // 2
        return (
            n >= self.tile
            and count >= self.tile
            and self.threads <= maximum_threads_per_block
            and self.shared_bytes <= maximum_shared_bytes
            and tiles <= maximum_grid_dimension
            and point_tiles <= maximum_grid_dimension
            and tile_pairs <= maximum_grid_dimension
            and spins * work_jets <= maximum_grid_dimension
        )


XC_MATRIX_SCHEDULE_CANDIDATES = tuple(XcMatrixSchedule(tile) for tile in (8, 16, 32))
DEFAULT_XC_MATRIX_SCHEDULE = XcMatrixSchedule(16)


def qualified_xc_matrix_schedules(
    n: int,
    count: int,
    *,
    spins: int = 1,
    work_jets: int = 1,
    maximum_threads_per_block: int = 1024,
    maximum_shared_bytes: int = 48 * 1024,
    maximum_grid_dimension: int = 65535,
) -> tuple[XcMatrixSchedule, ...]:
    """Return resource-legal candidates; ordering is not a performance ranking."""

    return tuple(
        schedule
        for schedule in XC_MATRIX_SCHEDULE_CANDIDATES
        if schedule.admitted(
            n,
            count,
            spins=spins,
            work_jets=work_jets,
            maximum_threads_per_block=maximum_threads_per_block,
            maximum_shared_bytes=maximum_shared_bytes,
            maximum_grid_dimension=maximum_grid_dimension,
        )
    )


def select_xc_matrix_schedule(
    n: int,
    count: int,
    *,
    preferred_tile: int | None = None,
    spins: int = 1,
    work_jets: int = 1,
    maximum_threads_per_block: int = 1024,
    maximum_shared_bytes: int = 48 * 1024,
    maximum_grid_dimension: int = 65535,
) -> XcMatrixSchedule | None:
    """Resolve an explicit qualified candidate or preserve the 16x16 fallback.

    With no profile/preference, this deliberately does *not* promote a new tile
    from a static heuristic. If the qualified 16x16 schedule is unavailable,
    callers retain the scalar fallback. Autotuning may request 8x8 or 32x32
    explicitly and benchmark it under the same scientific contract.
    """

    candidates = qualified_xc_matrix_schedules(
        n,
        count,
        spins=spins,
        work_jets=work_jets,
        maximum_threads_per_block=maximum_threads_per_block,
        maximum_shared_bytes=maximum_shared_bytes,
        maximum_grid_dimension=maximum_grid_dimension,
    )
    if preferred_tile is not None:
        if type(preferred_tile) is not int or preferred_tile < 1:
            raise ValueError("preferred XC matrix tile must be a positive integer")
        for schedule in candidates:
            if schedule.tile == preferred_tile:
                return schedule
        raise ValueError(f"XC matrix tile {preferred_tile} is not qualified")
    return (
        DEFAULT_XC_MATRIX_SCHEDULE if DEFAULT_XC_MATRIX_SCHEDULE in candidates else None
    )


def compact_panel_program(family: str) -> tuple:
    """Factor the symmetric bilinear into A*W^T + W*A^T.

    The value panel absorbs both gradient legs. The scalar and diagonal kinetic
    terms get a one-half because symmetric assembly visits each twice. Keep
    that preparation order even for the one-sided consumer: moving the factor
    of two into this graph changes its overflow and underflow domain.
    """
    graph, x, y, _coefficients, bilinear = ao_pair_bilinear(family)

    def entry(row: int, column: int) -> Any:
        return graph.differentiate(graph.differentiate(bilinear, x[row]), y[column])

    value = entry(0, 0) * x[0] / 2
    for j in range(1, len(x)):
        value += entry(j, 0) * x[j]
    roots = [value]
    if family == "mgga":
        roots.extend(entry(j, j) * x[j] / 2 for j in range(1, 4))
    return graph, tuple(roots)


def _emit_density_factor(indexed: bool = False) -> str:
    """Emit the same factor over a dense or validated immutable indexed view."""
    graph, root = symmetric_density_element()
    emitter = CudaEmitter(
        graph, {"left": "density[source]", "right": "density[transpose]"}
    )
    emitter.emit((root,))
    prologue = r"""
__global__ void materialize_density_factor(const double* __restrict__ density, I n, I batches,
                                          double* __restrict__ output, int* error) {
  const I nn = n * n;
  const I total = batches * nn;
  for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x; i<total;
       i+=I(blockDim.x)*gridDim.x) {
    const I source=i;
    const I spin=i/nn;
    const I rem=i-spin*nn;
    const I row=rem/n;
    const I col=rem-row*n;
    const I transpose=(spin*n+col)*n+row;
"""
    if indexed:
        prologue = r"""
__global__ void gather_density_factor(const double* __restrict__ density, I global_n, I n, I batches,
    const std::size_t* __restrict__ ids, double* __restrict__ output, int* error) {
  const I nn = n * n;
  const I total = batches * nn;
  for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x; i<total;
       i+=I(blockDim.x)*gridDim.x) {
    const I spin=i/nn;
    const I rem=i-spin*nn;
    const I r=rem/n, c=rem-r*n;
    // A complete sorted CSR span is published as the null identity map.
    const I row=ids ? ids[r] : r, col=ids ? ids[c] : c;
    const I source=(spin*global_n+row)*global_n+col;
    const I transpose=(spin*global_n+col)*global_n+row;
"""
    return (
        prologue
        + "\n".join(emitter.lines)
        + f"\n    output[i]=finite({emitter.reference(root)},error,1);\n"
        + "  }\n}\n"
    )


def _emit_panels(*, diagonal_one_sided: bool = False, spatial: bool = False) -> str:
    lines = [
        r"""
__device__ void compact_potential_panels_body(const double* __restrict__ ao,
    const double* __restrict__ coefficients, const double* __restrict__ weights,
    I n, I count, I spins, I terms, I work_jets, double* __restrict__ work, int* error) {
  const I panel = count*n;
  const I total = spins*panel;
  for (I i = I(blockIdx.x)*blockDim.x+threadIdx.x; i < total;
       i += I(blockDim.x)*gridDim.x) {
    const I spin = i/panel, index = i - spin*panel, point = index/n;
    const double point_weight = weights[point];
"""
    ]
    for family, terms in (("lda", 1), ("gga", 4), ("mgga", 5)):
        graph, roots = compact_panel_program(family)
        bindings = {f"x{j}": f"ao[{j}*panel+index]" for j in range(4)}
        bindings.update(
            {f"c{j}": f"coefficients[(spin*terms+{j})*count+point]" for j in range(5)}
        )
        if spatial:
            # The spatial point cache preserves its public eleven-row transport;
            # only coefficient addresses differ from native compact XC.
            rows = ("1+spin", "3+3*spin", "4+3*spin", "5+3*spin", "9+spin")
            bindings.update(
                {
                    f"c{j}": f"coefficients[({row})*count+point]"
                    for j, row in enumerate(rows)
                }
            )
        emitter = CudaEmitter(graph, bindings)
        emitter.emit(roots)
        lines.append(f"    if (terms == {terms}) {{")
        lines.extend("    " + line for line in emitter.lines)
        lines.extend(
            f"      work[(spin*work_jets+{j})*panel+index] = finite(point_weight*({emitter.reference(root)}), error, 3);"
            for j, root in enumerate(roots)
        )
        lines.append("    }")
    lines.append("  }\n}\n")
    lines.append(r"""
__global__ void compact_potential_panels(const double* ao, const double* coefficients,
    const double* weights, I n, I count, I spins, I terms, I work_jets, double* work, int* error) {
  compact_potential_panels_body(ao, coefficients, weights, n, count, spins, terms, work_jets,
                                work, error);
}
""")
    source = "\n".join(lines)
    if diagonal_one_sided:
        source = source.replace(
            "compact_potential_panels", "compact_diagonal_potential_panels"
        )
    return source


def emit_spatial_xc_panels() -> str:
    """Adapt spatial coefficient addresses while sharing native panel algebra."""
    return _emit_panels(spatial=True)


_TILED_DENSITY_TEMPLATE = r"""
// Padding avoids bank conflicts when the AO lane reads a transposed panel.
// Partial tiles still participate in both barriers and load exact zero padding.
template <bool Mixed, bool ActiveRowsOnly = false, class Arithmetic = double, bool Certify = false>
__device__ void tiled_density_product_body(const double* density, const double* ao, I n, I count,
    I work_jets, double* work, int* error, const size_t* ao_ids, I full_n, I spin_jet,
    const double* occupied_frame = nullptr, I occupied_count = 0, I occupied_rank = 0,
    double* absolute_work = nullptr) {
  __shared__ Arithmetic d[@TILE@][@PAD@], a[@TILE@][@PAD@];
  const I x = threadIdx.x, y = threadIdx.y;
  const I mu = I(blockIdx.x)*@TILE@+x, point = I(blockIdx.y)*@TILE@+y;
  const I spin = spin_jet/work_jets, jet = spin_jet%work_jets;
  const I panel = count*n;
  const I output_n = occupied_frame ? occupied_rank : n;
  const double* source = ao+jet*panel;
  const double* matrix = (occupied_frame ? occupied_frame : density)+spin*full_n*full_n;
  // All AO rows for one point/jet share the same binary scale. Restoring it
  // after the FP32 dot avoids selective tail underflow and needs no FP64 dot,
  // additional AO panel, or change to the strict specialization.
  int ao_exponent = 0;
  if constexpr (std::is_same_v<Arithmetic, float>) {
    double maximum = 0.0;
    if (point < count)
      for (I col = x; col < n; col += @TILE@)
        maximum = fmax(maximum, fabs(source[point*n+col]));
    for (I offset = @TILE@/2; offset; offset /= 2)
      maximum = fmax(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset, @TILE@));
    if (maximum > 0.0) frexp(maximum, &ao_exponent);
  }
  Arithmetic value = 0.0;
  double absolute_value = 0.0;
  for (I begin = 0; begin < n; begin += @TILE@) {
    const I row = I(blockIdx.x)*@TILE@+y, col = begin+x;
    // Gather directly into the existing shared tile: no full/local D copy and
    // no extra matrix allocation. Tail lanes must not dereference the AO map.
    const I global_row = row < n ? (ao_ids ? ao_ids[row] : row) : 0;
    const I global_col = col < n ? (ao_ids ? ao_ids[col] : col) : 0;
    if constexpr (Mixed) {
      if (row < n && col < n) {
        const float left = __double2float_rn(matrix[global_row*full_n+global_col]);
        const float right = __double2float_rn(matrix[global_col*full_n+global_row]);
        d[y][x] = static_cast<double>(
            __fadd_rn(__fmul_rn(0.5f, left), __fmul_rn(0.5f, right)));
      } else {
        d[y][x] = 0.0;
      }
      a[y][x] = point < count && col < n
                    ? static_cast<double>(__double2float_rn(source[point*n+col]))
                    : 0.0;
    } else {
      if (occupied_frame) {
        d[y][x] = row < occupied_count && col < n
            ? matrix[row*full_n+global_col] : 0.0;
        // These exponents make every nonzero Gram product normal. A factor
        // outside the proven envelope requests the original stored-D route.
        const double magnitude = fabs(static_cast<double>(d[y][x]));
        if (magnitude != 0.0 && (magnitude < 0x1p-256 || magnitude > 0x1p256))
          d[y][x] = NAN;
      } else
        d[y][x] = row < n && col < n ? 0.5*matrix[global_row*full_n+global_col]+0.5*matrix[global_col*full_n+global_row] : 0.0;
      if constexpr (std::is_same_v<Arithmetic, float>)
        a[y][x] = point < count && col < n
                      ? scalbn(source[point*n+col], -ao_exponent) : 0.0;
      else
        a[y][x] = point < count && col < n ? source[point*n+col] : 0.0;
      if constexpr (Certify)
        if (absolute_work && (!isfinite(a[y][x]) || fabs(a[y][x]) > 0x1p256)) a[y][x] = NAN;
    }
    __syncthreads();
    // Only discarded outputs may skip arithmetic. Every lane still loads the
    // shared panels and reaches both barriers; valid sums keep their order.
    if (!ActiveRowsOnly || (mu < output_n && point < count))
      for (I k = 0; k < @TILE@; ++k) {
      if constexpr (Mixed)
        value = __dadd_rn(
            value, static_cast<double>(__fmul_rn(__double2float_rn(d[x][k]),
                                                  __double2float_rn(a[y][k]))));
      else if constexpr (std::is_same_v<Arithmetic, double>)
        // Explicit FP64 fusion keeps the k order and single accumulator, but
        // avoids a separately rounded multiply under global --fmad=false.
        value = fma(d[x][k], a[y][k], value);
      else
        value += d[x][k]*a[y][k];
      if constexpr (Certify)
        if (absolute_work)
          absolute_value = __dadd_ru(absolute_value,
              __dmul_ru(fabs(d[x][k]), fabs(a[y][k])));
    }
    __syncthreads();
  }
  if (mu < output_n && point < count) {
    // Normalize only the FP32 operand; restore its exact power-of-two scale
    // in FP64 storage so tiny physical AO tails do not lose their sign/domain.
    if constexpr (std::is_same_v<Arithmetic, float>)
      work[(spin*work_jets+jet)*count*output_n+point*output_n+mu] = finite(scalbn(static_cast<double>(value), ao_exponent), error, 1);
    else
      work[(spin*work_jets+jet)*count*output_n+point*output_n+mu] =
          occupied_frame ? value : finite(value, error, 1);
    if constexpr (Certify)
      if (absolute_work)
        absolute_work[(spin*work_jets+jet)*count*output_n+point*output_n+mu] = absolute_value;
  }
}

template <bool Mixed, class Arithmetic = double>
__global__ void tiled_density_product(const double* density, const double* ao, I n, I count,
    I work_jets, double* work, int* error, const size_t* ao_ids, I full_n) {
  tiled_density_product_body<Mixed, false, Arithmetic>(density, ao, n, count, work_jets, work, error, ao_ids,
                                     full_n, blockIdx.z);
}

// One triangle is authoritative, including on diagonal and partial blocks.
// A compact linear block domain enumerates only tile_mu <= tile_nu instead of
// launching the unused lower half of a square grid. One lane decodes the tile
// pair; all @THREADS@ lanes then execute the unchanged symmetric contraction. The
// first block of spin zero also performs the historical serial-per-channel
// point-total reduction after its matrix work, preserving the exact arithmetic
// order while avoiding a separate kernel launch for every point tile. The first
// point tile owns output initialization, so admitted tiled execution needs no
// matrix-sized or totals memset before every XC evaluation.
"""

_TILED_POTENTIAL_TEMPLATE = r"""template <bool ActivePairsOnly = false, class Arithmetic = double, bool DiagonalJets = false>
__device__ void tiled_potential_body(const double* ao, const double* work, I n, I count,
                                I work_jets, const double* point_totals, double* potential,
    double* totals, bool accumulate, int* error, const size_t* ao_ids, I full_n, I spin,
    const double* diagonal_weights = nullptr) {
  __shared__ I tile_mu, tile_nu;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const I pair = blockIdx.x;
    I low = static_cast<I>(
        floor(0.5 * (sqrt(8.0 * static_cast<double>(pair) + 1.0) - 1.0)));
    if (low < 0) low = 0;
    while ((low + 1) * (low + 2) / 2 <= pair) ++low;
    while (low * (low + 1) / 2 > pair) --low;
    tile_nu = low;
    tile_mu = pair-low*(low+1)/2;
  }
  __syncthreads();
  __shared__ Arithmetic am[@TILE@][@PAD@], an[@TILE@][@PAD@], wm[@TILE@][@PAD@], wn[@TILE@][@PAD@];
  __shared__ unsigned char scaled_wn[@TILE@][@PAD@];
  const I x = threadIdx.x, y = threadIdx.y;
  const I mu = tile_mu*@TILE@+x, nu = tile_nu*@TILE@+y;
  const I nu_load = tile_nu*@TILE@+x, panel = count*n;
  // Bound live operand registers instead of fully expanding every point term.
  // The single accumulator and ordered FMA/fallback operations are unchanged.
  // Full unrolling can leave only one resident CTA even for a 16x16 tile.
  // Optional point-axis split-K increases SM occupancy on compact AO matrices
  // (e.g., 10-100 upper-triangle AO tile pairs across large grids) without
  // extra workspace. Each split owns a disjoint contiguous range of @TILE@-
  // aligned points; split_count == 1 preserves the historical non-atomic store
  // path. Callers launching gridDim.y > 1 must pass accumulate == true with
  // pre-initialized potential storage.
  const I split_count = gridDim.y > 1 ? I(gridDim.y) : I(1);
  const I split_id = split_count > 1 ? I(blockIdx.y) : I(0);
  const I total_k_tiles = (count + @TILE_MINUS_ONE@) / @TILE@;
  const I k_tiles_per_split = (total_k_tiles + split_count - 1) / split_count;
  const I k_begin = split_id * k_tiles_per_split * @TILE@;
  const I k_end_raw = (split_id + 1) * k_tiles_per_split * @TILE@;
  const I k_end = k_end_raw < count ? k_end_raw : count;
  Arithmetic value = 0.0;
  for (I jet = 0; jet < work_jets; ++jet) {
    // Additional panels are diagonal bilinears derived by compact_panel_program.
    // Preserve canonical half-panel preparation. Only bounded operand tiles
    // reuse a doubled right panel; unsafe tiles keep both original products.
    // The upper bound prevents scaling/product overflow and amplification of
    // preparation underflow. It is independent of the method and AO count.
    const bool cross = !DiagonalJets || jet == 0;
    const double* a = ao+jet*panel;
    const double* w = work+(spin*work_jets+jet)*panel;
    for (I begin = k_begin; begin < k_end; begin += @TILE@) {
      const I p = begin+y;
      am[y][x] = p < k_end && mu < n ? a[p*n+mu] : 0.0;
      an[y][x] = p < k_end && nu_load < n ? a[p*n+nu_load] : 0.0;
      wm[y][x] = p < k_end && mu < n ? w[p*n+mu] : 0.0;
      const Arithmetic right = p < k_end && nu_load < n ? w[p*n+nu_load] : 0.0;
      bool reuse_diagonal = false;
      bool safe_cross = false;
      if (DiagonalJets && !cross) {
        // Keep the qualified FP64 range unchanged. FP32 needs its own bound:
        // a finite right panel can overflow when doubled before multiplication.
        constexpr double diagonal_limit = std::is_same_v<Arithmetic, float> ? 0x1p30 : 0x1p128;
        const bool scaled = fabs(right) <= diagonal_limit;
        scaled_wn[y][x] = scaled;
        wn[y][x] = scaled ? right+right : right;
        const bool unsafe_weight = !diagonal_weights ||
            (p < count && fabs(diagonal_weights[p]) > diagonal_limit);
        const bool unsafe = unsafe_weight || !scaled || fabs(am[y][x]) > diagonal_limit ||
            fabs(an[y][x]) > diagonal_limit || fabs(wm[y][x]) > diagonal_limit;
        reuse_diagonal = !__syncthreads_or(unsafe);
      } else {
        wn[y][x] = right;
        if constexpr (std::is_same_v<Arithmetic, double>) {
          // Prove a bound for every operand consumed by this CTA. Replacing
          // the load barrier with a vote amortizes overflow checks over the
          // point tile; unordered/nonfinite inputs retain the original path.
          const bool unsafe = !(fabs(am[y][x]) <= 0x1p128) ||
              !(fabs(an[y][x]) <= 0x1p128) || !(fabs(wm[y][x]) <= 0x1p128) ||
              !(fabs(right) <= 0x1p128);
          safe_cross = !__syncthreads_or(unsafe);
        } else {
          __syncthreads();
        }
      }
      if (!ActivePairsOnly || (mu < n && nu < n && mu <= nu)) {
        if (cross && std::is_same_v<Arithmetic, double> && safe_cross &&
            fabs(value) <= 0x1p1020) {
          // Each product is at most 2^256, with at most 64 ordered additions
          // for any supported tile. The incoming bound therefore proves all
          // intermediate FMAs finite. Keep their exact ordering and rounding.
          #pragma unroll 4
          for (I k = 0; k < @TILE@; ++k)
            value = fma(wm[k][x], an[k][y], fma(am[k][x], wn[k][y], value));
        } else if (cross) {
          if constexpr (std::is_same_v<Arithmetic, double>) {
            const double tile_prior = value;
            #pragma unroll 4
            for (I k = 0; k < @TILE@; ++k)
              value = fma(wm[k][x], an[k][y], fma(am[k][x], wn[k][y], value));
            // A nonfinite FMA accumulator cannot become finite in a later
            // FMA. A finite tile therefore needs no per-term range checks and
            // has exactly the incumbent operation order. Otherwise replay
            // from the saved accumulator with the original grouped fallback:
            // opposite cross legs can cancel an intermediate overflow.
            if (!(fabs(value) <= 0x1.fffffffffffffp1023)) {
              value = tile_prior;
              #pragma unroll 4
              for (I k = 0; k < @TILE@; ++k) {
                const double prior = value;
                value = fma(wm[k][x], an[k][y], fma(am[k][x], wn[k][y], value));
                if (!(fabs(value) <= 0x1.fffffffffffffp1023))
                  value = prior + (am[k][x]*wn[k][y]+wm[k][x]*an[k][y]);
              }
            }
          } else {
            #pragma unroll 4
            for (I k = 0; k < @TILE@; ++k)
              value += am[k][x]*wn[k][y]+wm[k][x]*an[k][y];
          }
        } else if (reuse_diagonal)
          #pragma unroll 4
          for (I k = 0; k < @TILE@; ++k) {
            if constexpr (std::is_same_v<Arithmetic, double>)
              value = fma(am[k][x], wn[k][y], value);
            else
              value += am[k][x]*wn[k][y];
          }
        else
          #pragma unroll 4
          for (I k = 0; k < @TILE@; ++k) {
            const Arithmetic original_right = scaled_wn[k][y] ? wn[k][y]*0.5 : wn[k][y];
            value += am[k][x]*original_right+wm[k][x]*an[k][y];
          }
      }
      __syncthreads();
    }
  }
  if (mu < n && nu < n && mu <= nu) {
    const I row = ao_ids ? ao_ids[mu] : mu, col = ao_ids ? ao_ids[nu] : nu;
    if (split_count > 1) {
      if constexpr (std::is_same_v<Arithmetic, double>) {
        if (k_begin < k_end) {
          // Accumulate only into the canonical upper triangle (lo <= hi), then
          // mirror once after the split-K grid completes so V[i,j] == V[j,i]
          // bit-for-bit regardless of CTA atomic arrival order.
          const I lo = row <= col ? row : col, hi = row <= col ? col : row;
          const I index = (spin*full_n+lo)*full_n+hi;
          const double contrib = finite(static_cast<double>(value), error, 3);
          if (isfinite(contrib)) {
            const double updated = atomicAdd(potential + index, contrib) + contrib;
            finite(updated, error, 3);
          }
        }
      }
    } else {
      const I index = (spin*full_n+row)*full_n+col;
      const double prior = accumulate ? potential[index] : 0.0;
      const double combined = finite(prior+static_cast<double>(value), error, 3);
      potential[index] = combined;
      potential[(spin*full_n+col)*full_n+row] = combined;
    }
  }
  if (point_totals && blockIdx.x == 0 && split_id == 0 && spin == 0 && threadIdx.y == 0 && threadIdx.x < 3) {
    const I channel = threadIdx.x;
    Arithmetic sum = 0.0;
    for (I p = 0; p < count; ++p) sum += static_cast<Arithmetic>(point_totals[channel*count+p]);
    totals[channel] = finite((accumulate ? totals[channel] : 0.0)+static_cast<double>(sum),error,3);
  }
}

// The compiler owns schedule admission; native only supplies borrowed buffers.
// Tiny shapes and dimensions outside the two-dimensional launch domain retain
// the bounded grid-stride scalar schedule. Both cover the same scientific work.
template <class Arithmetic = double>
__global__ void tiled_potential(const double* ao, const double* work, I n, I count,
    I work_jets, const double* point_totals, double* potential, double* totals,
    bool accumulate, int* error, const size_t* ao_ids, I full_n) {
  tiled_potential_body<false, Arithmetic>(ao, work, n, count, work_jets, point_totals, potential, totals,
                        accumulate, error, ao_ids, full_n, blockIdx.z);
}

template <class Arithmetic = double>
__global__ void tiled_diagonal_potential(const double* ao, const double* work, I n, I count,
    I work_jets, const double* point_totals, double* potential, double* totals,
    bool accumulate, int* error, const size_t* ao_ids, I full_n, const double* weights) {
  tiled_potential_body<false, Arithmetic, true>(ao, work, n, count, work_jets, point_totals,
      potential, totals, accumulate, error, ao_ids, full_n, blockIdx.z, weights);
}

__global__ void mirror_symmetric_potential(double* potential, I n, I full_n, I spins,
                                           const size_t* ao_ids = nullptr) {
  const I total = spins * n * n;
  const I idx = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const I matrix = n * n;
  const I spin = idx / matrix;
  const I rem = idx - spin * matrix;
  const I mu = rem / n, nu = rem - mu * n;
  if (mu < nu) {
    const I row = ao_ids ? static_cast<I>(ao_ids[mu]) : mu;
    const I col = ao_ids ? static_cast<I>(ao_ids[nu]) : nu;
    const I lo = row <= col ? row : col, hi = row <= col ? col : row;
    potential[(spin * full_n + hi) * full_n + lo] =
        potential[(spin * full_n + lo) * full_n + hi];
  }
}

inline bool tiled_xc_admitted(I n, I count, I spins, I work_jets) {
  if (n < @TILE@ || count < @TILE@ || spins < 1 || work_jets < 1 ||
      work_jets > 65535 || spins > 65535/work_jets) return false;
  // Avoid overflow before rejecting an out-of-domain launch shape.
  const I tiles = 1+(n-1)/@TILE@;
  const I point_tiles = 1+(count-1)/@TILE@;
  if (tiles > 65535 || point_tiles > 65535) return false;
  const I tile_pairs = tiles*(tiles+1)/2;
  return tile_pairs <= 65535;
}
/** FP32 also uses the existing masked tiled body for small/tail domains.
 * Rounding dimensions up only for admission gives the same one-tile launch
 * bounds without changing selected AOs, points or strict-FP64 scheduling. */
inline bool fp32_tiled_xc_admitted(I ao_count, I count, I spins, I work_jets) {
  return ao_count > 0 && count > 0 &&
      tiled_xc_admitted(ao_count < @TILE@ ? @TILE@ : ao_count, count < @TILE@ ? @TILE@ : count,
                       spins, work_jets);
}
"""

_TILED_DISPATCH_TEMPLATE = r"""template <bool Mixed, bool Tiled, class Arithmetic = double>
void launch_density_product(cudaStream_t stream, const double* density,
    const double* ao, I n, I count, I spins, I work_jets,
    double* work, int* error, const size_t* ao_ids, I full_n) {
  if (!n) return;
  if constexpr (Tiled) {
    const dim3 grid((n+@TILE_MINUS_ONE@)/@TILE@, (count+@TILE_MINUS_ONE@)/@TILE@,
                    spins*work_jets), block(@TILE@,@TILE@);
    tiled_density_product<Mixed, Arithmetic><<<grid, block, 0, stream>>>(
        density, ao, n, count, work_jets, work, error, ao_ids, full_n);
  } else {
    density_product<Mixed><<<generativeqc_tensor::blocks(spins*work_jets*count*n,128),128,0,stream>>>(
        density,ao,n,count,spins,work_jets,work,error,ao_ids,full_n);
  }
}
inline I tiled_potential_split_k(I tile_pairs, I count, bool accumulate) noexcept {
  if (!accumulate || tile_pairs <= 0 || tile_pairs >= 256 || count < 4 * @TILE@) return 1;
  const I target_splits = (384 + tile_pairs - 1) / tile_pairs;
  const I max_splits = count / (4 * @TILE@);
  I split_k = target_splits < max_splits ? target_splits : max_splits;
  if (split_k > 32) split_k = 32;
  return split_k < 1 ? 1 : split_k;
}
template <class Arithmetic = double>
inline void generated_potential(cudaStream_t stream, const double* ao,
    const double* coefficients, const double* weights, I n, I count, I spins,
    I terms, I work_jets, double* work, const double* point_totals,
    double* potential, double* totals, bool accumulate, int* error,
    const size_t* ao_ids = nullptr, I full_n = 0) {
  if (!full_n) full_n = n;
  // Sparse accumulation requires initialization of absent global entries by
  // the owner, once per complete evaluation. Empty tiles still publish totals.
  if (ao_ids && !accumulate)
    throw std::invalid_argument("mapped XC potential requires initialized global output");
  if (!n) {
    if (point_totals) accumulate_totals<<<1,32,0,stream>>>(point_totals,count,totals,error);
    return;
  }
  if (tiled_xc_admitted(n, count, spins, work_jets) ||
      (std::is_same_v<Arithmetic, float> && fp32_tiled_xc_admitted(n, count, spins, work_jets))) {
    const I tiles = (n+@TILE_MINUS_ONE@)/@TILE@, tile_pairs = tiles*(tiles+1)/2;
    const I split_k = std::is_same_v<Arithmetic, double>
        ? tiled_potential_split_k(tile_pairs, count, accumulate) : 1;
    if (work_jets == 4) {
      compact_diagonal_potential_panels<<<generativeqc_tensor::blocks(spins*count*n,128),128,0,stream>>>(
          ao,coefficients,weights,n,count,spins,terms,work_jets,work,error);
      generativeqc_tensor::cuda_check(cudaGetLastError());
      tiled_diagonal_potential<Arithmetic><<<dim3(tile_pairs,split_k,spins),dim3(@TILE@,@TILE@),0,stream>>>(
          ao,work,n,count,work_jets,point_totals,potential,totals,accumulate,error,ao_ids,full_n,weights);
      if (split_k > 1) {
        generativeqc_tensor::cuda_check(cudaGetLastError());
        mirror_symmetric_potential<<<generativeqc_tensor::blocks(spins*n*n,256),256,0,stream>>>(
            potential, n, full_n, spins, ao_ids);
      }
      return;
    }
    compact_potential_panels<<<generativeqc_tensor::blocks(spins*count*n,128),128,0,stream>>>(
        ao,coefficients,weights,n,count,spins,terms,work_jets,work,error);
    generativeqc_tensor::cuda_check(cudaGetLastError());
    tiled_potential<Arithmetic><<<dim3(tile_pairs,split_k,spins),dim3(@TILE@,@TILE@),0,stream>>>(
        ao,work,n,count,work_jets,point_totals,potential,totals,accumulate,error,ao_ids,full_n);
    if (split_k > 1) {
      generativeqc_tensor::cuda_check(cudaGetLastError());
      mirror_symmetric_potential<<<generativeqc_tensor::blocks(spins*n*n,256),256,0,stream>>>(
          potential, n, full_n, spins, ao_ids);
    }
  } else {
    if (!accumulate) {
      generativeqc_tensor::cuda_check(cudaMemsetAsync(potential,0,spins*n*n*sizeof(double),stream));
      generativeqc_tensor::cuda_check(cudaMemsetAsync(totals,0,3*sizeof(double),stream));
    }
    assemble_potential<<<generativeqc_tensor::blocks(spins*n*n,128),128,0,stream>>>(
        ao,coefficients,weights,n,count,spins,terms,potential,error,ao_ids,full_n);
    generativeqc_tensor::cuda_check(cudaGetLastError());
    if (point_totals) accumulate_totals<<<1,32,0,stream>>>(point_totals,count,totals,error);
  }
}

// This adapter only supplies semantic operands and the compiler-owned packing
// and epilogue. Provider selection/handles remain in the shared tensor owner.
struct PotentialCall {
  cudaStream_t stream;
  const double *ao, *coefficients, *weights;
  I n, count, spins, terms, work_jets;
  double* work;
  const double* point_totals;
  double *potential, *totals;
  bool accumulate;
  int* error;
  const size_t* ids;
  I full_n;
};
inline void scheduled_potential(cudaStream_t stream, const double* ao,
    const double* coefficients, const double* weights, I n, I count, I spins,
    I terms, I work_jets, double* work, const double* point_totals,
    double* potential, double* totals, bool accumulate, int* error,
    const size_t* ao_ids = nullptr, I full_n = 0,
    const tensor::PreparedSymmetricProduct* binding = nullptr, bool fp32 = false) {
  if (fp32) {
    generated_potential<float>(stream,ao,coefficients,weights,n,count,spins,terms,
        work_jets,work,point_totals,potential,totals,accumulate,error,ao_ids,full_n);
    return;
  }
  PotentialCall state{stream,ao,coefficients,weights,n,count,spins,terms,work_jets,
      work,point_totals,potential,totals,accumulate,error,ao_ids,full_n};
  const auto generated=[](void* opaque) {
    const auto& s=*static_cast<PotentialCall*>(opaque);
    generated_potential(s.stream,s.ao,s.coefficients,s.weights,s.n,s.count,s.spins,s.terms,
        s.work_jets,s.work,s.point_totals,s.potential,s.totals,s.accumulate,s.error,s.ids,s.full_n);
  };
  if (!binding) {generated(&state);return;}
  const auto materialize=[](void* opaque) {
    const auto& s=*static_cast<PotentialCall*>(opaque);
    compact_potential_panels<<<generativeqc_tensor::blocks(s.spins*s.count*s.n,128),128,0,s.stream>>>(
        s.ao,s.coefficients,s.weights,s.n,s.count,s.spins,s.terms,s.work_jets,s.work,s.error);
    generativeqc_tensor::cuda_check(cudaGetLastError());
  };
  const auto epilogue=[](void* opaque) {
    const auto& s=*static_cast<PotentialCall*>(opaque);
    if (!s.point_totals) return;
    if (!s.accumulate)
      generativeqc_tensor::cuda_check(cudaMemsetAsync(s.totals,0,3*sizeof(double),s.stream));
    accumulate_totals<<<1,32,0,s.stream>>>(s.point_totals,s.count,s.totals,s.error);
    generativeqc_tensor::cuda_check(cudaGetLastError());
  };
  binding->execute(stream,{std::size_t(n),std::size_t(work_jets*count),std::size_t(spins),
      ao,work,potential,error,accumulate,ao_ids!=nullptr || (full_n && full_n!=n),
      &state,generated,materialize,epilogue,ao_ids,std::size_t(full_n)});
}
"""

_TILED_TEMPLATE = (
    _TILED_DENSITY_TEMPLATE + _TILED_POTENTIAL_TEMPLATE + _TILED_DISPATCH_TEMPLATE
)


def _emit_matrix_template(source: str, schedule: XcMatrixSchedule) -> str:
    if not isinstance(schedule, XcMatrixSchedule):
        raise TypeError("XC matrix emission requires XcMatrixSchedule")
    replacements = {
        "@TILE@": str(schedule.tile),
        "@PAD@": str(schedule.tile + 1),
        "@TILE_MINUS_ONE@": str(schedule.tile - 1),
        "@THREADS@": str(schedule.threads),
    }
    for token, value in replacements.items():
        source = source.replace(token, value)
    return source


def _emit_tiled(schedule: XcMatrixSchedule) -> str:
    return _emit_matrix_template(_TILED_TEMPLATE, schedule)


def emit_xc_potential_core(
    schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
) -> str:
    """Share the qualified compact potential body with other buffer owners.

    Transport adapters supply canonical half-weighted panels and typed launch
    dimensions. The arithmetic, diagonal reuse, symmetry and bounded overflow
    fallback remain identical to native XC, including its FP32 instantiation.
    No native method/provider dispatch or density machinery is pulled in.
    """
    return _emit_matrix_template(_TILED_POTENTIAL_TEMPLATE, schedule)


def emit_native_xc_matrix_schedule(
    schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
    *,
    density_source: str = "",
) -> str:
    """Emit compact graph lowering for one explicitly qualified tile candidate."""
    panels = _emit_panels() + _emit_panels(diagonal_one_sided=True)
    return (
        emit_potential_portfolio(panels + _emit_tiled(schedule))
        + '\n#include "tensor/cuda_panel_product.cuh"\n#include <type_traits>\n'
        + "namespace generativeqc::dft::cuda_xc_detail {\nnamespace {\n"
        + panels
        + _emit_tiled(schedule)
        + _emit_occupied_features(schedule)
        + _emit_density_factor()
        + _emit_density_factor(indexed=True)
        + "\n} // namespace\n"
        + emit_density_binding(
            schedule.tile,
            density_source
            + _emit_tiled(schedule)
            + _emit_density_factor()
            + _emit_density_factor(indexed=True),
        )
        + emit_density_provider()
        + "\n} // namespace generativeqc::dft::cuda_xc_detail\n"
    )


def _emit_occupied_features(schedule: XcMatrixSchedule) -> str:
    """Project a witness for exact certificates or bounded SCF initialization.

    Exact mode needs projection and bound panels in dead matrix-product scratch;
    provisional mode needs only the projection and must reduce contraction work.
    Potential construction retains the original AO jets; refused points consume
    the still-live stored density rather than an unrounded factor oracle.
    """
    graph, root = symmetric_density_element()
    emitter = CudaEmitter(
        graph,
        {
            "left": "matrix[global_row*full_n+global_col]",
            "right": "matrix[global_col*full_n+global_row]",
        },
    )
    emitter.emit((root,))
    return (
        _OCCUPIED_TEMPLATE.replace("@TILE@", str(schedule.tile))
        .replace("@PAD@", str(schedule.tile + 1))
        .replace("@DENSITY_FACTOR@", "\n".join(emitter.lines))
        .replace("@DENSITY_FACTOR_VALUE@", emitter.reference(root))
    )


_OCCUPIED_TEMPLATE = r"""
// With u=2^-53, gamma_k bounds the stored Gram, matrix dot/feature and
// factor dot/feature roundoff, including scalar and warp reductions. Absolute
// dot panels and their squared norms are rounded outward, never RN estimates.
// The full derivation and gradual-underflow envelope are in the Agent Note.
__device__ bool occupied_feature_certificate(const double* features, const double* squared_norms,
    I active, I rank, I spins) {
  if (active < 1 || rank < 1 || active > I(0x1p50) || rank > I(0x1p50)) return false;
  const double steps = __dadd_ru(__dmul_ru(8.0,
      __dadd_ru(static_cast<double>(active), static_cast<double>(rank))), 128.0);
  const double scaled = __dmul_ru(steps, 0x1p-53);
  if (scaled >= 0.125) return false;
  const double gamma = __ddiv_ru(scaled, __dsub_rd(1.0, scaled));
  const double underflow = __dmul_ru(__dmul_ru(steps, steps), 0x1p-810);
  const double weight = spins == 1 ? 2.0 : 1.0;
  double radii[4]{};
  for (I jet = 0; jet < 4; ++jet) {
    if (!isfinite(squared_norms[jet]) || squared_norms[jet] < 0.0) return false;
    radii[jet] = __dsqrt_ru(squared_norms[jet]);
  }
  double magnitudes[5]{squared_norms[0], 0.0, 0.0, 0.0, 0.0};
  for (I axis = 0; axis < 3; ++axis) {
    magnitudes[axis + 1] = __dmul_ru(2.0, __dmul_ru(radii[0], radii[axis + 1]));
    magnitudes[4] = __dadd_ru(magnitudes[4], __dmul_ru(0.5, squared_norms[axis + 1]));
  }
  for (I term = 0; term < 5; ++term) {
    const double candidate = weight * features[term];
    const double error_bound = __dadd_ru(underflow,
        __dmul_ru(__dmul_ru(2.0, gamma), __dmul_ru(weight, magnitudes[term])));
    const double roundoff_budget = 0x1p-45 * fmax(1.0, fabs(candidate));
    if (!isfinite(candidate) || !isfinite(error_bound) || error_bound > roundoff_budget)
      return false;
  }
  return true;
}

__device__ void tiled_occupied_product_body(CudaXcOccupiedDensity occupied,
    const double* ao, I active, I count, double* work, int* error,
    const size_t* ids, I spin_jet, I jets = 4) {
  // Both scientific sources use the same shared panels and AO traversal.
  // A compact batch does not pay for a second statically allocated panel.
  // The strict-target handoff controls initializer error. An unused absolute
  // bound would add cost without certifying a published physical result.
  if (occupied.provisional) {
    // Compile out directed-rounding instructions, not just their stores. This
    // reuses the compact matrix fallback's specialization and shared panels.
    tiled_density_product_body<false, true, double>(occupied.coefficients, ao, active, count, jets,
        work, error, ids, occupied.nao, spin_jet, occupied.coefficients,
        occupied.occupations[spin_jet / jets], occupied.rank());
    return;
  }
  tiled_density_product_body<false, true, double, true>(occupied.coefficients, ao, active, count, 4,
      work, error, ids, occupied.nao, spin_jet, occupied.coefficients,
      occupied.occupations[spin_jet / 4], occupied.rank(),
      work + occupied.spins * 4 * count * occupied.rank());
}

__global__ void occupied_density_products(CudaXcOccupiedDensity occupied,
    const double* ao, I active, I count, double* work, int* error, const size_t* ids, I jets = 4) {
  tiled_occupied_product_body(occupied, ao, active, count, work, error, ids, blockIdx.z, jets);
}

template<bool Cooperative = true>
__device__ void occupied_density_features_body(const double* work, I rank, I count,
    I spins, I terms, double* features, int* error, const double* density,
    const double* ao, I active, I full_n, const size_t* ids,
    const double* absolute_work, bool provisional = false,
    const double* coefficients = nullptr, I alpha = 0, I beta = 0) {
  constexpr I width = Cooperative ? 32 : 1;
  const I lane = threadIdx.x % width, stride = count * rank;
  const I jets = terms == 1 ? 1 : 4, work_jets = terms == 5 ? 4 : 1;
  const unsigned mask = terms == 1 ? 1U : (terms == 5 ? 15U : 7U);
  for (I item = (I(blockIdx.x) * blockDim.x + threadIdx.x) / width;
       item < spins * count; item += I(blockDim.x) * gridDim.x / width) {
    const I spin = item / count, point = item % count;
    const auto* source = work + spin * work_jets * stride;
    double accum[5]{};
    double squared_norms[4]{};
    bool unsafe = (!provisional && (!absolute_work || terms != 5)) ||
                  (terms != 1 && terms != 4 && terms != 5);
    if (terms == 4 && provisional) {
      // Reconstruct only the value D*phi action, not three derivative actions.
      // AO-row lanes read each column-major C panel coalescently; the small
      // projected value is broadcast. Shared feature algebra supplies rho/grad.
      unsafe = !coefficients;
      const auto* frame = coefficients;
      if (frame) frame += spin * full_n * full_n;
      for (I row = lane; frame && row < active; row += width) {
        const I global_row = ids ? ids[row] : row;
        double products[4]{};
        for (I orbital = 0; orbital < (spin == 0 ? alpha : beta); ++orbital)
          products[0] = fma(frame[orbital * full_n + global_row],
                            source[point * rank + orbital], products[0]);
        const I index = point * active + row, ao_stride = count * active;
        const double derivatives[3]{ao[ao_stride + index], ao[2 * ao_stride + index],
                                    ao[3 * ao_stride + index]};
        generativeqc_grid_policy::add_features(ao[index], derivatives, products, accum, mask);
      }
    } else for (I orbital = lane; (provisional || absolute_work) && orbital < rank; orbital += width) {
      const I index = point * rank + orbital;
      double panel[4]{source[index], 0.0, 0.0, 0.0};
      if (jets == 4)
        for (I jet = 1; jet < 4; ++jet) panel[jet] = source[jet * stride + index];
      double derivatives[3]{panel[1], panel[2], panel[3]};
      for (I jet = 0; jet < jets; ++jet) {
        unsafe = unsafe || !isfinite(panel[jet]);
        if (!provisional) {
          const double bound = absolute_work[(spin * 4 + jet) * stride + index];
          unsafe = unsafe || !isfinite(bound) || bound < 0.0 ||
              (bound != 0.0 && (bound < 0x1p-256 || bound > 0x1p256));
          squared_norms[jet] = __dadd_ru(squared_norms[jet], __dmul_ru(bound, bound));
        }
      }
      generativeqc_grid_policy::add_features(panel[0], derivatives, panel, accum, mask);
    }
    if constexpr (Cooperative) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        for (I term = 0; term < terms; ++term)
          accum[term] += __shfl_down_sync(0xffffffffu, accum[term], offset);
        if (!provisional)
          for (I jet = 0; jet < 4; ++jet)
            squared_norms[jet] = __dadd_ru(squared_norms[jet],
                __shfl_down_sync(0xffffffffu, squared_norms[jet], offset));
      }
    }
    if (lane == 0 && !unsafe) {
      if (!provisional)
        unsafe = !occupied_feature_certificate(accum, squared_norms, active, rank, spins);
      else
        for (I term = 0; term < 5; ++term)
          unsafe = unsafe || !isfinite((spins == 1 ? 2.0 : 1.0) * accum[term]);
    }
    if constexpr (Cooperative) unsafe = __any_sync(0xffffffffu, unsafe);
    const bool original_available = density && ao && active && full_n &&
                                    (terms == 1 || terms == 4 || terms == 5);
    const bool use_proposal = provisional && original_available && !unsafe;
    double original[5]{};
    if (original_available && !use_proposal) {
      // A feature-error budget is not an XC E/Vxc/force sensitivity contract.
      // Until such a contract exists, require exact original-D feature identity
      // even when the forward-error prefilter passes. Keep the reference in
      // registers: replacing compact scratch would race other point owners.
      const auto* matrix = density + spin*full_n*full_n;
      const I ao_stride = count*active;
      const I matrix_width = active >= 32 ? width : 1;
      for (I row = lane; (matrix_width != 1 || lane == 0) && row < active; row += matrix_width) {
        const I global_row = ids ? ids[row] : row;
        double products[4]{};
        for (I col = 0; col < active; ++col) {
          const I global_col = ids ? ids[col] : col;
          @DENSITY_FACTOR@
          const double factor = @DENSITY_FACTOR_VALUE@;
          for (I jet = 0; jet < work_jets; ++jet)
            products[jet] = fma(factor, ao[jet*ao_stride+point*active+col], products[jet]);
        }
        for (I jet = 0; jet < work_jets; ++jet) products[jet] = finite(products[jet], error, 1);
        const I index = point*active+row;
        double derivatives[3]{};
        if (jets == 4)
          for (I axis = 0; axis < 3; ++axis) derivatives[axis] = ao[(axis+1)*ao_stride+index];
        generativeqc_grid_policy::add_features(ao[index], derivatives, products, original, mask);
      }
      if constexpr (Cooperative)
        for (int offset = 16; offset > 0; offset >>= 1)
          for (I term = 0; term < terms; ++term)
            original[term] += __shfl_down_sync(0xffffffffu, original[term], offset);
    }
    if (lane == 0) {
      const double weight = spins == 1 ? 2.0 : 1.0;
      bool identical = original_available && !unsafe;
      for (I term = 0; term < terms; ++term) {
        accum[term] *= weight;
        // Signed zero is part of the point-program input, not a tolerance.
        identical = identical && isfinite(original[term]) &&
            accum[term] == original[term] &&
            copysign(1.0, accum[term]) == copysign(1.0, original[term]);
      }
      for (I term = 0; term < terms; ++term)
        features[(spin * terms + term) * count + point] =
            finite(!original_available ? NAN :
                ((use_proposal || identical) ? accum[term] : original[term]), error, 1);
    }
  }
}

__global__ void occupied_density_features(const double* work, I rank, I count,
    I spins, I terms, double* features, int* error, const double* density,
    const double* ao, I active, I full_n, const size_t* ids, const double* absolute_work,
    bool provisional = false, CudaXcOccupiedDensity occupied = {}) {
  occupied_density_features_body(work, rank, count, spins, terms, features, error,
                                 density, ao, active, full_n, ids, absolute_work, provisional,
                                 occupied.coefficients, occupied.occupations[0],
                                 occupied.occupations[1]);
}

inline void launch_occupied_density(cudaStream_t stream, CudaXcOccupiedDensity occupied,
    const double* ao, I active, I count, double* work, double* features,
    I terms, int* error, const size_t* ids) {
  const I jets = terms == 1 ? 1 : 4, work_jets = terms == 5 ? 4 : 1;
  const bool projection_fits = occupied.projection_fits(active, jets, work_jets);
  if (projection_fits) {
    occupied_density_products<<<dim3((occupied.rank() + @TILE@ - 1) / @TILE@,
        (count + @TILE@ - 1) / @TILE@, occupied.spins * work_jets), dim3(@TILE@, @TILE@), 0, stream>>>(
        occupied, ao, active, count, work, error, ids, work_jets);
    generativeqc_tensor::cuda_check(cudaGetLastError());
  }
  occupied_density_features<<<generativeqc_tensor::blocks(occupied.spins * count * 32, 128),
      128, 0, stream>>>(work, occupied.rank(), count, occupied.spins, terms, features, error,
                        occupied.density, ao, active, occupied.nao, ids,
                        projection_fits && !occupied.provisional ?
                            work + occupied.spins * 4 * count * occupied.rank() : nullptr,
                        occupied.provisional && projection_fits, occupied);
  generativeqc_tensor::cuda_check(cudaGetLastError());
}
"""
