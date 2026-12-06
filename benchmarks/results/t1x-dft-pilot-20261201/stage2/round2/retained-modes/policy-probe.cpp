#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "dft/compact_range_df_policy.hpp"
#include "dft/ks_tile_policy.hpp"
#include "scf/df_compact_ks_packing.hpp"
#include "scf/df_value_storage.hpp"

using generativeqc::dft::CompactRangeDfWorkload;
using generativeqc::dft::compact_gradient_scf_tile;
using generativeqc::dft::compact_range_df;
using generativeqc::dft::compact_range_df_indexed_vxc;
using generativeqc::scf::compact_ks_packing_quote;
using generativeqc::scf::compact_ks_spectral_panel_storage;
using generativeqc::scf::DfPairStorage;

void check(bool result, std::string_view name) {
  if (!result) throw std::runtime_error(std::string(name));
  std::cout << "PASS " << name << '\n';
}

int main() {
  const CompactRangeDfWorkload fitted{true, true, true, false, false, 96, 452, 2, 4};
  check(compact_range_df(fitted), "eligible singleton restricted compact range DF");
  auto shape = fitted;
  shape.concurrent_exchange_owners = false;
  check(!compact_range_df(shape), "global hybrid and RHF RI-JK have no erf owner");
  check(!compact_range_df(shape), "pure-GGA fitted J has no exchange owners");
  shape = fitted;
  shape.nonlocal_correlation = true;
  check(!compact_range_df(shape), "nonlocal correlation");
  shape = fitted;
  shape.explicit_resource_contract = true;
  for (const auto contract : {"explicit layout", "explicit capacity", "caller DF budget"})
    check(!compact_range_df(shape), contract);
  shape = fitted;
  for (const std::size_t aos : {63, 125}) {
    shape.orbital_aos = aos;
    check(!compact_range_df(shape), aos == 63 ? "63 orbital AOs" : "125 orbital AOs");
  }
  for (const std::size_t aos : {64, 124}) {
    shape.orbital_aos = aos;
    check(compact_range_df(shape), aos == 64 ? "64 orbital AOs" : "124 orbital AOs");
  }
  for (const std::size_t aux : {375, 762, 1023, 1024}) {
    shape.auxiliary_aos = aux;
    check(!compact_range_df(shape), std::to_string(aux) + " auxiliary functions");
  }
  for (const std::size_t aux : {376, 761}) {
    shape.auxiliary_aos = aux;
    check(compact_range_df(shape), std::to_string(aux) + " auxiliary functions");
  }
  shape = fitted;
  shape.orbital_max_l = 3;
  check(!compact_range_df(shape), "orbital f shell");
  shape = fitted;
  shape.auxiliary_max_l = 5;
  check(!compact_range_df(shape), "auxiliary h shell");
  shape = fitted;
  shape.singleton_restricted_cuda_fp64 = false;
  check(!compact_range_df(shape), "batch, UKS, CPU, Direct or mixed precision");
  shape = fitted;
  shape.spherical_all_electron = false;
  check(!compact_range_df(shape), "Cartesian or ECP");
  check(compact_ks_spectral_panel_storage(true, true, DfPairStorage::SymmetricLowerSingle),
        "A-selected packed-single owner qualifies for B");
  check(!compact_ks_spectral_panel_storage(true, true, DfPairStorage::Dense),
        "dense erf keeps the incumbent panel");
  check(!compact_ks_spectral_panel_storage(true, false, DfPairStorage::SymmetricLowerSingle),
        "independent #3579 streamed promotion keeps the incumbent panel");
  check(!compact_ks_spectral_panel_storage(false, true, DfPairStorage::SymmetricLowerSingle),
        "explicit layouts and out-of-envelope calls keep the incumbent panel");
  constexpr std::size_t reserve = 1ULL << 30;
  constexpr std::size_t full = 109228032, correction = 166723584;
  check(compact_ks_packing_quote(reserve + full + correction, reserve, full, correction),
        "exact paired-owner quote");
  check(!compact_ks_packing_quote(reserve + full + correction - 1, reserve, full, correction),
        "one byte under paired-owner quote");
  constexpr std::size_t headroom = reserve + 2 * 4 * sizeof(double) * 96 * 8192;
  const auto full_tile = compact_gradient_scf_tile(96, 130000, false, headroom, 9, 2, true);
  const auto reduced_tile = compact_gradient_scf_tile(96, 130000, false, headroom - 1, 9, 2, true);
  check(full_tile == 8192 && reduced_tile == 4096, "one-byte-short XC quote descends to 4096");
  check(compact_range_df_indexed_vxc(true, full_tile, false), "executed 8192 point provider");
  check(!compact_range_df_indexed_vxc(true, reduced_tile, false), "4096 keeps incumbent Vxc");
  check(!compact_range_df_indexed_vxc(true, 2048, false), "2048 keeps incumbent Vxc");
  check(!compact_range_df_indexed_vxc(true, full_tile, true), "batch launcher keeps incumbent Vxc");
  check(!compact_range_df_indexed_vxc(false, full_tile, false), "refused erf keeps incumbent Vxc");
}
