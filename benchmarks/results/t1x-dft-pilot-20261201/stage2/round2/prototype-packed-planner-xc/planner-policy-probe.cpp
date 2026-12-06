#include <cassert>
#include <iostream>

#include "dft/ks_tile_policy.hpp"
#include "scf/df_compact_ks_packing.hpp"

int main() {
  using generativeqc::scf::DfCompactKsPackingWorkload;
  using generativeqc::scf::compact_ks_packing_shape;
  using generativeqc::scf::compact_ks_packing_quote;
  using generativeqc::dft::compact_gradient_scf_tile;
  const DfCompactKsPackingWorkload control{true, true, true, false, false, 96, 452, 2, 4};
  assert(compact_ks_packing_shape(control));
  auto check = [&](const char* label, auto change) {
    auto trial = control;
    change(trial);
    assert(!compact_ks_packing_shape(trial));
    std::cout << label << " keeps incumbent selection\n";
  };
  check("global hybrid, without an erf exchange owner", [](auto& c) { c.concurrent_erf_fit = false; });
  check("RHF RI-JK, without an erf exchange owner", [](auto& c) { c.concurrent_erf_fit = false; });
  check("nonlocal correlation", [](auto& c) { c.nonlocal_correlation = true; });
  check("1024 auxiliaries", [](auto& c) { c.auxiliary_aos = 1024; });
  check("63 orbital AOs", [](auto& c) { c.orbital_aos = 63; });
  check("125 orbital AOs", [](auto& c) { c.orbital_aos = 125; });
  check("375 auxiliaries", [](auto& c) { c.auxiliary_aos = 375; });
  check("762 auxiliaries", [](auto& c) { c.auxiliary_aos = 762; });
  check("explicit layout or capacity", [](auto& c) { c.explicit_layout_or_capacity = true; });
  check("orbital f shell", [](auto& c) { c.orbital_max_l = 3; });
  check("auxiliary h shell", [](auto& c) { c.auxiliary_max_l = 5; });
  check("non-spherical or ECP", [](auto& c) { c.spherical_all_electron = false; });
  check("batch, UKS, CPU, or another precision", [](auto& c) { c.singleton_restricted_cuda_fp64 = false; });
  constexpr std::size_t primary = 256U << 20;
  constexpr std::size_t correction = 512U << 20;
  constexpr std::size_t reserve = 1ULL << 30;
  static_assert(compact_ks_packing_quote(reserve + primary + correction, reserve, primary, correction));
  static_assert(!compact_ks_packing_quote(reserve + primary + correction - 1, reserve, primary, correction));
  static_assert(!compact_ks_packing_quote(0, reserve, primary, correction));
  std::cout << "one byte under the composite quote keeps incumbent selection\n";
  constexpr std::size_t window = 2 * 4 * sizeof(double) * 96;
  static_assert(compact_gradient_scf_tile(96, 65536, false, reserve + window * 8192, 9, 2, true) == 8192);
  static_assert(compact_gradient_scf_tile(96, 65536, false, reserve + window * 8192 - 1, 9, 2, true) == 4096);
  static_assert(compact_gradient_scf_tile(96, 65536, false, reserve + window * 4096 - 1, 9, 2, true) == 2048);
  static_assert(compact_gradient_scf_tile(96, 65536, false, reserve + window * 2048 - 1, 9, 2, true) == 1024);
  static_assert(compact_gradient_scf_tile(96, 65536, false, reserve + window * 8192, 9, 2) == 4096);
  static_assert(compact_gradient_scf_tile(96, 65536, true, reserve + window * 8192, 9, 2, true) == 1024);
  std::cout << "measured-headroom tile admission and the default-off descent passed\n";
}
