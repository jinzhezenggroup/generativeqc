#include <cassert>
#include <limits>

#include "api/ks_diagnostic.hpp"
#include "dft/compact_range_df_policy.hpp"
#include "scf/df_compact_ks_packing.hpp"

int main() {
  using namespace generativeqc;
  using namespace dft;
  using namespace scf;
  const CompactRangeDfWorkload eligible{true, true, true, false, false, 96, 452, 2, 4};
  assert(compact_range_df(eligible));
  for (auto aos : {63U, 64U, 124U, 125U}) {
    auto request = eligible;
    request.orbital_aos = aos;
    assert(compact_range_df(request) == (aos == 64 || aos == 124));
  }
  for (auto aux : {375U, 376U, 761U, 762U, 1024U, 1040U}) {
    auto request = eligible;
    request.auxiliary_aos = aux;
    assert(compact_range_df(request) == (aux == 376 || aux == 761));
  }
  auto request = eligible;
  request.orbital_max_l = 3;
  assert(!compact_range_df(request));
  request = eligible;
  request.auxiliary_max_l = 5;
  assert(!compact_range_df(request));
  request = eligible;
  request.nonlocal_correlation = true;
  assert(!compact_range_df(request));
  request = eligible;
  request.concurrent_exchange_owners = false;
  assert(!compact_range_df(request));

  core::System basis;
  basis.atoms.push_back({8, {}, 0});
  assert(compact_range_df_all_electron(basis));
  basis.ecp_terms.emplace_back();
  request = eligible;
  request.spherical_all_electron = compact_range_df_all_electron(basis);
  assert(!compact_range_df(request));
  basis.ecp_terms.clear();
  basis.atoms.front().ecp_core = 2;
  request.spherical_all_electron = compact_range_df_all_electron(basis);
  assert(!compact_range_df(request));

  assert(!compact_range_df_resource_contract(false, false, 0, 0));
  for (bool contract : {compact_range_df_resource_contract(true, false, 0, 0),
                        compact_range_df_resource_contract(false, true, 0, 0),
                        compact_range_df_resource_contract(false, false, 1, 0),
                        compact_range_df_resource_contract(false, false, 0, 1)}) {
    request = eligible;
    request.explicit_resource_contract = contract;
    assert(!compact_range_df(request));
  }
  constexpr std::size_t reserve = 1ULL << 30, primary = 109228032, correction = 166723584;
  assert(compact_ks_packing_quote(reserve + primary + correction, reserve, primary, correction));
  assert(
      !compact_ks_packing_quote(reserve + primary + correction - 1, reserve, primary, correction));
  assert(!compact_ks_packing_quote(std::numeric_limits<std::size_t>::max(), 1,
                                   std::numeric_limits<std::size_t>::max(), 1));
  assert(compact_ks_packing_rank_admitted(DfCompactKsPackedRank::Full, true, true));
  assert(!compact_ks_packing_rank_admitted(DfCompactKsPackedRank::Full, true, false));
  assert(compact_ks_packing_rank_admitted(DfCompactKsPackedRank::Deficient, true, false));
  assert(!compact_ks_packing_rank_admitted(DfCompactKsPackedRank::Deficient, false, false));

  // The same host-only record is copied by both native result adapters.
  std::optional<ScfDiagnostic> result(std::in_place);
  auto payload = KsExecutionSelection{}.values();
  assert(api::copy_ks_execution_selection(result, payload.data(), payload.size()) ==
         GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  auto& observed = result->execution_selection.emplace();
  observed.full_range_storage = 2;  // Published packed-single storage enum.
  observed.full_range_packed_by_policy = true;
  observed.df_erf_response_refused = true;
  observed.compact_range_df_eligible = true;
  observed.observe_erf(false, true);
  observed.observe_erf(false, false);
  FockTermSpec exchange;
  exchange.op = FockOperator::LongRange;
  observed.observe_fused_range(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, exchange);
  observed.observe_fused_range(GENERATIVEQC_STATUS_CUDA_ERROR, exchange);
  observed.observe_fused_range(GENERATIVEQC_STATUS_SUCCESS, exchange);
  exchange.op = FockOperator::ShortRange;
  observed.observe_fused_range(GENERATIVEQC_STATUS_SUCCESS, exchange);
  exchange.op = FockOperator::LongRange;
  exchange.approximation = FockApproximation::DensityFitted;
  observed.observe_fused_range(GENERATIVEQC_STATUS_SUCCESS, exchange);
  assert(api::copy_ks_execution_selection(result, payload.data(), payload.size() - 1) ==
         GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  assert(api::copy_ks_execution_selection(result, payload.data(), payload.size()) ==
         GENERATIVEQC_STATUS_SUCCESS);
  assert(payload[0] == 2 && payload[1] == KsExecutionSelection::unavailable);
  assert(payload[2] == 1 && payload[4] == 1);
  assert(payload[5] == 3 && payload[6] == 0 && payload[7] == 1);
  assert(payload[19] == 1);
  assert(payload[20] == 0 && payload.back() == 0);
}
