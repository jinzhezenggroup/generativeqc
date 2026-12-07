#include <cassert>

#include "api/ks_diagnostic.hpp"
#include "scf/df_response_tile_budget.hpp"
#include "scf/df_spectral_panel_policy.hpp"

int main() {
  using namespace generativeqc;
  using namespace scf;
  constexpr auto packed = DfPairStorage::SymmetricLowerSingle;
  constexpr auto erf = CudaDerivativeSourceKind::RangeCorrection;
  FockTermSpec exchange{true, -0.5, FockOperator::LongRange, 0.3, FockApproximation::DensityFitted};
  assert(compact_ks_spectral_panel(true, true, packed, erf, exchange, true));
  for (const auto storage : {DfPairStorage::Dense, DfPairStorage::SymmetricLower}) {
    const auto compact = compact_ks_spectral_panel(true, true, storage, erf, exchange, true);
    assert(df_spectral_response_capacity(compact, 900) == 64);
  }
  // A streamed source promoted by the independent planner is packed but
  // lacks the compact KS owner selection.
  const auto promoted = compact_ks_spectral_panel(true, false, packed, erf, exchange, true);
  assert(df_spectral_response_capacity(promoted, 900) == 64);
  assert(!compact_ks_spectral_panel(false, true, packed, erf, exchange, true));
  assert(!compact_ks_spectral_panel(true, true, packed, erf, exchange, false));
  assert(!compact_ks_spectral_panel(true, true, packed, CudaDerivativeSourceKind::Exchange,
                                    exchange, true));
  exchange.op = FockOperator::FullRange;
  assert(!compact_ks_spectral_panel(true, true, packed, erf, exchange, true));
  exchange.op = FockOperator::LongRange;
  exchange.approximation = FockApproximation::Exact;
  assert(!compact_ks_spectral_panel(true, true, packed, erf, exchange, true));

  constexpr auto initial = df_spectral_response_capacity(true, 900);
  assert(initial == 512);
  assert(df_spectral_response_capacity(true, 200) == 200);
  const auto workspace = [](std::size_t columns) {
    return df_spectral_occupied_workspace(96, 743, 25, columns);
  };
  const auto wanted = workspace(initial);
  const std::size_t ledger = wanted - 1;
  assert(wanted > ledger);
  const auto retry_ledger = smaller_df_response_panel(initial, wanted, workspace);
  assert(retry_ledger == 256 && workspace(retry_ledger) <= ledger);
  const auto allocate = [&](std::size_t columns) {
    if (columns > retry_ledger) throw std::bad_alloc();
    return columns;
  };
  auto width = initial;
  try {
    (void)allocate(width);
    assert(false && "fixture must refuse the original allocation");
  } catch (const std::bad_alloc&) {
    width = allocate(smaller_df_response_panel(width, workspace(width), workspace));
  }
  assert(width == retry_ledger);
  assert(smaller_df_response_panel(1, workspace(1), workspace) == 0);
  assert(smaller_df_response_panel(initial, wanted, [&](std::size_t) { return wanted; }) == 0);

  std::optional<dft::ScfDiagnostic> result(std::in_place);
  auto& observed = result->execution_selection.emplace();
  observed.erf_force_panel = width;
  observed.capacity_spectral_panel = true;
  auto payload = dft::KsExecutionSelection{}.values();
  assert(api::copy_ks_execution_selection(result, payload.data(), payload.size()) ==
         GENERATIVEQC_STATUS_SUCCESS);
  assert(payload[8] == retry_ledger && payload[9] == 1);
}
