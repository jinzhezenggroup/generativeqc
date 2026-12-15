#include "posthf/ks_pt2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "hf/reference.hpp"
#include "posthf/mp2_energy.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/raw_source.hpp"
#include "posthf/ump2_energy.hpp"

namespace generativeqc::posthf {

KsPt2SpinEnergies evaluate_ks_pt2_spin_energies(const core::System& system,
                                                const dft::VerifiedKsFinalState& state,
                                                const std::vector<double>& overlap,
                                                std::uint32_t frozen_core,
                                                double denominator_threshold,
                                                std::size_t budget_bytes) {
  if (!std::isfinite(denominator_threshold) || denominator_threshold <= 0.0) {
    throw std::invalid_argument("KS PT2 denominator threshold must be finite and positive");
  }
  if (!budget_bytes) {
#ifdef __EMSCRIPTEN__
    budget_bytes = 256ULL << 20;
#else
    budget_bytes = 1024ULL << 20;
#endif
  }
  const auto spins = state.identity.model.spins;
  if ((spins != 1U && spins != 2U) || state.orbitals.size() != spins ||
      state.identity.determinant.occupied.size() != spins) {
    throw std::runtime_error("KS PT2 requires a valid single- or two-spin canonical final state");
  }
  const auto nbf = state.orbitals.at(0).values.size();
  RawSource raw_source(system, nullptr);
  double os_energy = 0.0;
  double ss_energy = 0.0;
  if (spins == 1U) {
    hf::PhysicalReference ref;
    ref.nbf = nbf;
    ref.nocc = state.identity.determinant.occupied.at(0);
    ref.coefficients = state.orbitals.at(0).vectors;
    ref.orbital_energies = state.orbitals.at(0).values;
    ref.energy = state.components.total();
    if (frozen_core > ref.nocc) {
      throw std::invalid_argument("frozen_core exceeds occupied orbital count");
    }
    if (frozen_core < ref.nocc && ref.nocc < nbf) {
      const auto corr = mp2::conventional_energy(
          ref, raw_source, budget_bytes, denominator_threshold, 8, false, 0, {}, frozen_core);
      os_energy = corr.opposite_spin;
      ss_energy = corr.same_spin;
    }
  } else {
    hf::UnrestrictedPhysicalReference ref;
    ref.nbf = nbf;
    ref.nocc = {state.identity.determinant.occupied.at(0),
                state.identity.determinant.occupied.at(1)};
    ref.overlap = overlap;
    ref.hcore.assign(nbf * nbf, 0.0);
    ref.density = {state.density.at(0), state.density.at(1)};
    ref.fock = {state.fock.at(0), state.fock.at(1)};
    ref.coefficients = {state.orbitals.at(0).vectors, state.orbitals.at(1).vectors};
    ref.orbital_energies = {state.orbitals.at(0).values, state.orbitals.at(1).values};
    ref.energy = state.components.total();
    ref.source_identity.emplace(system);
    ref.source_charge = system.charge;
    ref.source_electrons = system.electron_count;
    ref.source_multiplicity = system.multiplicity;
    (void)mp2::validate_unrestricted_energy_input(ref, raw_source, denominator_threshold,
                                                  frozen_core);
    NativeBlockProvider provider(raw_source, ref, budget_bytes, 2, AOTileDomain::Shell);
    const std::array<std::array<unsigned, 2>, 3> channels{{{0, 0}, {1, 1}, {0, 1}}};
    std::array<double, 3> channel_energies{};
    for (unsigned ch = 0; ch < 3; ++ch) {
      const auto [left, right] = channels[ch];
      const auto no_l = ref.nocc[left] - frozen_core;
      const auto no_r = ref.nocc[right] - frozen_core;
      const auto nv_l = nbf - ref.nocc[left];
      const auto nv_r = nbf - ref.nocc[right];
      if (!no_l || !no_r || !nv_l || !nv_r) continue;
      // Shrink occupied tiles using the provider's complete host-memory plan so
      // every admitted block fits within budget_bytes without false OOMs.
      const auto plan_fits = [&](std::size_t tl, std::size_t tr) -> bool {
        try {
          return provider.plan({tl, nv_l, tr, nv_r}).host_bytes <= budget_bytes;
        } catch (const std::length_error&) {
          return false;
        }
      };
      std::size_t tile_l = no_l;
      std::size_t tile_r = no_r;
      while (!plan_fits(tile_l, tile_r) && (tile_l > 1 || tile_r > 1)) {
        if (tile_l >= tile_r && tile_l > 1) {
          tile_l = std::max<std::size_t>(1, tile_l / 2);
        } else {
          tile_r = std::max<std::size_t>(1, tile_r / 2);
        }
      }
      if (!plan_fits(tile_l, tile_r)) {
        throw std::length_error("UKS PT2 single occupied-pair tile exceeds memory budget");
      }

      const auto& eps_l = ref.orbital_energies[left];
      const auto& eps_r = ref.orbital_energies[right];
      double sum = 0.0;
      double comp = 0.0;
      for (std::size_t i0 = 0; i0 < no_l; i0 += tile_l) {
        const std::size_t ni = std::min(tile_l, no_l - i0);
        for (std::size_t j0 = 0; j0 < no_r; j0 += tile_r) {
          const std::size_t nj = std::min(tile_r, no_r - j0);
          SpinMOSlots request;
          request.spins = {left, left, right, right};
          request.slots[0].resize(ni);
          request.slots[1].resize(nv_l);
          request.slots[2].resize(nj);
          request.slots[3].resize(nv_r);
          for (std::size_t k = 0; k < ni; ++k) request.slots[0][k] = frozen_core + i0 + k;
          for (std::size_t k = 0; k < nv_l; ++k) request.slots[1][k] = ref.nocc[left] + k;
          for (std::size_t k = 0; k < nj; ++k) request.slots[2][k] = frozen_core + j0 + k;
          for (std::size_t k = 0; k < nv_r; ++k) request.slots[3][k] = ref.nocc[right] + k;
          const auto block = provider.get_spin(request);
          const auto idx = [&](std::size_t i, std::size_t a, std::size_t j, std::size_t b) {
            return ((i * nv_l + a) * nj + j) * nv_r + b;
          };
          for (std::size_t i = 0; i < ni; ++i) {
            const double ei = eps_l[frozen_core + i0 + i];
            for (std::size_t j = 0; j < nj; ++j) {
              const double eij = ei + eps_r[frozen_core + j0 + j];
              for (std::size_t a = 0; a < nv_l; ++a) {
                const double ea = eps_l[ref.nocc[left] + a];
                for (std::size_t b = 0; b < nv_r; ++b) {
                  const double denom = eij - ea - eps_r[ref.nocc[right] + b];
                  const double g = block[idx(i, a, j, b)];
                  double contrib = 0.0;
                  if (left == right) {
                    const double diff = g - block[idx(i, b, j, a)];
                    contrib = 0.25 * diff * diff / denom;
                  } else {
                    contrib = g * g / denom;
                  }
                  const double y = contrib - comp;
                  const double t = sum + y;
                  comp = (t - sum) - y;
                  sum = t;
                }
              }
            }
          }
        }
      }
      channel_energies[ch] = sum;
    }
    os_energy = channel_energies[2];
    ss_energy = channel_energies[0] + channel_energies[1];
  }
  if (!std::isfinite(os_energy) || !std::isfinite(ss_energy)) {
    throw std::runtime_error("KS PT2 correlation energy is nonfinite");
  }
  return {os_energy, ss_energy};
}

}  // namespace generativeqc::posthf
