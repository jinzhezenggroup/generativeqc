#pragma once

#include <span>

#include "posthf/native_provider.hpp"
#include "posthf/raw_source.hpp"

namespace generativeqc::mp2 {
struct Energy {
  double opposite_spin{}, same_spin{}, minimum_denominator{};
  std::size_t numeric_capacity_bytes{}, tiles{};
  const char* equation_hash{};
  generativeqc_tensor::Metrics metrics;
  posthf::ProviderWork provider_work;
  std::size_t mo_transfer_bytes{};
};
Energy conventional_energy(const hf::PhysicalReference& reference,
                           const integrals::ElectronInteractionSource& source, std::size_t budget,
                           double denominator_threshold, unsigned virtual_tile = 8,
                           bool cuda = false, int device = 0, std::span<const double> ovov = {},
                           std::size_t frozen_core = 0);
Energy density_fitted_energy(const hf::PhysicalReference& reference,
                             const posthf::RawSource& source, std::size_t budget,
                             double denominator_threshold, double metric_relative_threshold,
                             unsigned virtual_tile = 8, bool cuda = false, int device = 0,
                             std::size_t frozen_core = 0);
}  // namespace generativeqc::mp2
