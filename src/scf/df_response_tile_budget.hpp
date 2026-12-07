#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <limits>

namespace generativeqc::scf {

constexpr std::size_t df_spectral_response_capacity(bool compact, std::size_t capacity) noexcept {
  return std::min<std::size_t>(compact ? 512 : 64, capacity);
}

/** The ledger and the allocator use the same monotone retreat. A zero return
 * preserves the original refusal when halving would not release storage. */
template <class Workspace>
std::size_t smaller_df_response_panel(std::size_t tile, std::size_t elements,
                                      const Workspace& workspace) {
  const auto smaller = tile / 2;
  return smaller && workspace(smaller) < elements ? smaller : 0;
}

/** Disjoint fixed intervals for occupied response, measured in doubles.
 * General/raw and truncated consumers retain four metric matrices. A fitted
 * full-rank response differentiates through already rooted occupied factors:
 * only its metric adjoint stays live, plus one root-construction matrix when
 * the retained source is spectral and has no explicit response root. No
 * inverse/Frechet scratch is needed in that admitted consumer. An empty layout
 * rejects zero dimensions or element-count overflow; callers must validate the
 * scientific/storage preconditions and admit the resulting byte allocation.
 */
struct DfOccupiedResponseWorkspace {
  std::size_t metric_matrices{}, metric_adjoint{}, ao_temporary{}, charges{}, potentials{},
      elements{};
};

inline DfOccupiedResponseWorkspace df_occupied_response_workspace(
    std::size_t n, std::size_t a, std::size_t terms, bool compact_fitted = false,
    bool construct_spectral_root = false) noexcept {
  const auto matrices = compact_fitted ? (construct_spectral_root ? 2U : 1U) : 4U;
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (!n || !a || !terms || a > maximum / a / matrices || n > maximum / n / 3) return {};
  const auto ao = matrices * a * a;
  if (3 * n * n > maximum - ao) return {};
  const auto charges = ao + 3 * n * n;
  if (terms > (maximum - charges) / a / 2) return {};
  const auto potentials = charges + terms * a;
  return {matrices, matrices == 1 ? 0 : a * a, ao, charges, potentials, potentials + terms * a};
}

/** Stable spectral exchange response after exact C^T*A*C projection.
 * Retain raw and whitened occupied matrices so discarded metric directions
 * survive the inverse-root adjoint. Only output panels scale with Nao^2.
 * Zero rejects invalid shapes/overflow before any allocation or launch. */
inline std::size_t df_spectral_occupied_workspace(std::size_t n, std::size_t a, std::size_t rank,
                                                  std::size_t tile) noexcept {
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (!n || !a || !rank || rank > n || tile > a || a > maximum / a / 4 || n > maximum / n ||
      rank > maximum / rank / a / 2)
    return 0;
  std::size_t count = 4 * a * a;
  for (const auto extra : {2 * a * rank * rank, n * n, n * rank}) {
    if (extra > maximum - count) return 0;
    count += extra;
  }
  if (tile > (maximum - count) / (n * n)) return 0;
  return count + tile * n * n;
}

/** Fixed source-response storage, including the uploaded densities but no AO
 * panels. Use the selected spectral layout for optional schedule admission as
 * well as allocation: shell metadata must not displace a viable generic path.
 * A nonzero spectral rank selects the one-term truncated occupied response.
 */
inline std::size_t df_source_response_fixed_workspace(std::size_t n, std::size_t a,
                                                      std::size_t terms, bool truncated,
                                                      std::size_t spectral_rank = 0) noexcept {
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (spectral_rank) {
    if (!truncated || terms != 1) return 0;
    const auto spectral = df_spectral_occupied_workspace(n, a, spectral_rank, 0);
    if (!spectral || n * n > maximum - spectral) return 0;
    return spectral + n * n;
  }
  const auto layout = df_occupied_response_workspace(n, a, terms);
  if (!layout.elements || terms > (maximum - layout.elements) / (n * n)) return 0;
  auto count = layout.elements + terms * n * n;
  if (truncated) {
    if (a > (maximum - count) / (n * n)) return 0;
    count += a * n * n;
  }
  return count;
}

/** Admit optional device storage only beside the mandatory selected layout.
 * All arguments are bytes. Free memory is advisory; the declared allowance and
 * active-owner ledger remain independent ceilings, not extra allocations.
 */
inline bool df_response_optional_storage_fits(long double mandatory_bytes,
                                              long double optional_bytes,
                                              std::size_t declared_bytes, std::size_t free_bytes,
                                              std::size_t ledger_bytes) noexcept {
  const auto fits = [&](std::size_t available) {
    return mandatory_bytes >= 0 && optional_bytes >= 0 && optional_bytes <= available &&
           mandatory_bytes <= available - optional_bytes;
  };
  return fits(declared_bytes) && fits(free_bytes) && fits(ledger_bytes);
}

/** Recycle an authenticated dead projection only under response pressure.
 * Independent owned scratch is faster when its preferred panel already fits.
 * The retained factors must always fit separately, and the borrowed interval
 * must hold the algorithm's irreducible scratch without narrowing the viable
 * owned panel. The caller bounds its panel
 * by that interval and retains an ordinary fallback if allocation still fails.
 * Sizes use one common unit (bytes or elements); subtraction avoids overflow.
 */
inline bool df_recycled_projection_preferred(std::size_t available, std::size_t retained,
                                             std::size_t minimum_scratch,
                                             std::size_t preferred_scratch,
                                             std::size_t borrowed_capacity) noexcept {
  return retained <= available && minimum_scratch <= borrowed_capacity &&
         preferred_scratch > available - retained && borrowed_capacity >= available - retained;
}

/** Prefer optional work-reducing storage over the last few response columns.
 * workspace_bytes must be nondecreasing on [1, tile] and include every mandatory
 * allocation still to be made. Preserve the original tile if even its smallest
 * form cannot coexist with the optional storage: an optimization must not turn
 * a previously viable response into a capacity failure. This only plans space;
 * the caller must retain its ordinary fallback if the optional allocation fails.
 */
template <class WorkspaceBytes>
std::size_t df_response_tile_with_headroom(std::size_t tile, std::size_t available_bytes,
                                           std::size_t optional_bytes,
                                           WorkspaceBytes workspace_bytes) {
  if (!tile || !optional_bytes || optional_bytes > available_bytes ||
      workspace_bytes(1) > available_bytes - optional_bytes)
    return tile;
  const auto capacity = available_bytes - optional_bytes;
  std::size_t first = 1, last = tile;
  while (first < last) {
    const auto middle = first + (last - first) / 2 + 1;
    if (workspace_bytes(middle) <= capacity)
      first = middle;
    else
      last = middle - 1;
  }
  return first;
}

}  // namespace generativeqc::scf
