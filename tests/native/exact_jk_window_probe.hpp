#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using std::isfinite;

#define GENERATIVEQC_EXACT_JK_HOST_PROBE
#include "dft/cuda_wb97mv_nuclear_jk.cu"
#undef GENERATIVEQC_EXACT_JK_HOST_PROBE

namespace {
using namespace generativeqc::dft;
namespace aot = hessian_aot;
using Shell = generativeqc::integrals::CudaOneElectronShell;

bool omit_pppp_closure{};

int never_integral(const double*, std::size_t, const long long*, const double*, double*, int*,
                   cudaStream_t) {
  throw std::logic_error("host inventory launched an integral");
}
int never_batch(double, const aot::FactorizedIntegralBatch*, std::size_t, const double*, long long,
                int*, cudaStream_t) {
  throw std::logic_error("host inventory launched a batch");
}
int never_mixed(const aot::FactorizedMixedSource*, std::size_t, std::size_t, const double*, double*,
                unsigned, int*, cudaStream_t) {
  throw std::logic_error("host inventory launched a mixed batch");
}

struct Topology {
  CudaWb97mvJkShape shape{};
  std::vector<Shell> shells;

  void add(std::size_t atom, unsigned angular, std::size_t primitives, bool spherical) {
    const auto aos = spherical ? 2 * angular + 1 : (angular + 1) * (angular + 2) / 2;
    shells.push_back({atom, angular, shape.primitives, primitives, shape.nao, aos});
    shape.primitives += primitives;
    shape.nao += aos;
    shape.atoms = std::max(shape.atoms, atom + 1);
  }
};

void require(bool equal, const char* field) {
  if (!equal) throw std::runtime_error(field);
}

template <class L, class R, class Fields>
void compare_elements(const L& left, const R& right, Fields fields, const char* label) {
  require(left.size() == right.size(), label);
  for (std::size_t i = 0; i < left.size(); ++i) require(fields(left[i]) == fields(right[i]), label);
}

auto layout_fields(const auto& x) {
  return std::tie(
      x.bytes, x.matrix, x.panels, x.basis_elements, x.groups, x.tiles, x.shells, x.records, x.raw,
      x.cache, x.projected, x.candidates, x.status, x.max_components, x.max_quartets,
      x.radial_records, x.candidate_count, x.resident, x.resident_direction, x.resident_bytes,
      x.components, x.projections, x.reductions, x.batch_records, x.batch_raw, x.batch_inputs,
      x.batch_reductions, x.batch_projected, x.reduction_offsets, x.reduction_entries,
      x.batch_bytes, x.projection_run_count, x.frozen_owners, x.frozen_owner_capacity,
      x.frozen_owner_build_bytes, x.frozen_mixed, x.frozen_mixed_bytes,
      x.retained_window_source_bytes, x.prepared_geometry, x.prepared_count, x.active_components,
      x.active_component_capacity, x.window_radials, x.paired_radial_cache);
}

void compare_group(const auto& left, const auto& right) {
  const auto shell_fields = [](const auto& s) {
    return std::tie(s.atom, s.angular, s.primitive_begin, s.primitive_count, s.ao_begin,
                    s.ao_count);
  };
  for (unsigned slot = 0; slot < 4; ++slot) {
    require(shell_fields(left.shells[slot]) == shell_fields(right.shells[slot]), "shell tuple");
    require(left.atoms[slot] == right.atoms[slot], "atom tuple");
    require(left.cache_strides[slot] == right.cache_strides[slot], "Cartesian strides");
    require(left.cache_slots[slot] == right.cache_slots[slot], "derivative slots");
    require(left.mixed_slots[slot] == right.mixed_slots[slot], "mixed slots");
  }
  const auto fields = [](const auto& g) {
    return std::tie(g.components, g.quartets, g.kernel, g.resident_offset, g.records_offset,
                    g.projected_offset, g.mixed_offset, g.mixed_component_end, g.mixed_source,
                    g.source, g.exchange_fraction);
  };
  require(fields(left) == fields(right), "device group");
}

void compare(const auto& left, const auto& right) {
  require(layout_fields(left.plan) == layout_fields(right.plan), "layout/work bounds");
  require(std::string_view(left.refusal) == right.refusal, "refusal");
  require(left.admission_failure == right.admission_failure, "admission failure");
  require(left.replay_source_words == right.replay_source_words, "source bitmap");
  require(left.replay_windows == right.replay_windows, "replay windows");
  require(left.translation_anchor == right.translation_anchor, "anchor");
  require(left.frozen_atoms == right.frozen_atoms, "frozen atoms");
  require(left.ordered_groups == right.ordered_groups, "ordered groups");
  require(left.source_groups == right.source_groups, "canonical groups");
  require(left.closure == right.closure, "closure tile indices");
  const auto mixed = [](const auto& x) {
    return std::tie(x.launch, x.components, x.sources, x.primitive_components, x.right_lanes,
                    x.chunk_fields);
  };
  require(mixed(left.mixed) == mixed(right.mixed), "mixed work");
  require(left.groups.size() == right.groups.size(), "group count");
  for (std::size_t index = 0; index < left.groups.size(); ++index) {
    const auto fields = [](const auto& x) {
      return std::tie(x.radials, x.closure, x.resident_offset, x.resident_source);
    };
    require(fields(left.groups[index]) == fields(right.groups[index]), "source order/offset");
    if constexpr (requires { left.groups[index].device; })
      compare_group(left.groups[index].device, right.device_groups[index]);
    else
      compare_group(left.device_groups[index], right.device_groups[index]);
  }
  compare_elements(
      left.tiles, right.tiles,
      [](const auto& x) { return std::tie(x.program, x.omega, x.device.count); }, "tile selectors");
  for (std::size_t i = 0; i < left.tiles.size(); ++i)
    require(std::ranges::equal(left.tiles[i].device.components, right.tiles[i].device.components),
            "tile components");
  compare_elements(
      left.batches, right.batches,
      [](const auto& x) { return std::tie(x.group, x.tile, x.begin, x.count, x.record, x.raw); },
      "batch order");
  compare_elements(
      left.batch_reductions, right.batch_reductions,
      [](const auto& x) { return std::tie(x.group, x.tile, x.first, x.count); },
      "batch reductions");
  compare_elements(
      left.batch_runs, right.batch_runs,
      [](const auto& x) { return std::tie(x.tile, x.first, x.count); }, "batch runs");
  compare_elements(
      left.projection_runs, right.projection_runs,
      [](const auto& x) { return std::tie(x.first, x.count, x.offset); }, "projection runs");
  require(left.reduction_offsets == right.reduction_offsets, "reduction CSR offsets");
  compare_elements(
      left.reduction_entries, right.reduction_entries,
      [](const auto& x) { return std::tie(x.group, x.incidence, x.first, x.second); },
      "reduction CSR entries");
  compare_elements(
      left.active_tasks, right.active_tasks,
      [](const auto& x) { return std::tie(x.batch, x.selector); }, "active tasks");
  require(left.active_atoms.size() == right.active_atoms.size(), "active atom count");
  for (std::size_t i = 0; i < left.active_atoms.size(); ++i)
    compare_elements(
        left.active_atoms[i], right.active_atoms[i],
        [](const auto& x) {
          return std::tie(x.offset, x.count, x.max_radials, x.evaluations, x.reduction_terms);
        },
        "active component spans");
  require(left.windows.size() == right.windows.size(), "window count");
  for (std::size_t i = 0; i < left.windows.size(); ++i) compare(left.windows[i], right.windows[i]);
}

void compare_staged(const auto& left, const auto& right) {
  require(left.device_groups.size() == right.device_groups.size(), "staged group count");
  for (std::size_t i = 0; i < left.device_groups.size(); ++i)
    compare_group(left.device_groups[i], right.device_groups[i]);
  compare_elements(
      left.device_tiles, right.device_tiles, [](const auto& x) { return x.count; },
      "staged tile count");
  for (std::size_t i = 0; i < left.device_tiles.size(); ++i)
    require(std::ranges::equal(left.device_tiles[i].components, right.device_tiles[i].components),
            "staged tile components");
  compare_elements(
      left.inputs, right.inputs,
      [](const auto& x) { return std::tie(x.records, x.count, x.output, x.coordinates); },
      "staged records");
  for (std::size_t i = 0; i < left.inputs.size(); ++i)
    require(std::ranges::equal(left.inputs[i].atoms, right.inputs[i].atoms), "staged centers");
}

}  // namespace

namespace generativeqc::dft::hessian_aot {
std::span<const Program> programs() noexcept {
  static const auto angular = [] {
    std::array<std::array<unsigned, 4>, 81> values{};
    for (unsigned index = 0; index < values.size(); ++index)
      for (unsigned slot = 0, code = index; slot < 4; ++slot, code /= 3)
        values[index][slot] = code % 3;
    return values;
  }();
  static const auto components = [] {
    std::array<std::uint32_t, 1296> values{};
    std::iota(values.begin(), values.end(), 0);
    return values;
  }();
  static const auto inventory = [] {
    std::vector<Program> values;
    for (const auto& orders : angular) {
      std::size_t count = 1;
      for (const auto order : orders) count *= (order + 1) * (order + 2) / 2;
      for (const auto radial : {"full_range", "long_range", "short_range"}) {
        if (omit_pppp_closure && orders == std::array{1U, 1U, 1U, 1U} &&
            std::string_view(radial) == "full_range")
          continue;
        for (std::size_t begin = 0; begin < count; begin += 16) {
          Program item{};
          item.kind = Kind::integral;
          item.integral = never_integral;
          item.integral_batch = never_batch;
          item.integral_mixed = never_mixed;
          item.signature = {"eri", orders, radial,
                            radial == std::string_view("full_range") ? 0. : .3};
          item.components =
              std::span(components).subspan(begin, std::min<std::size_t>(16, count - begin));
          item.centers = 4;
          item.record_stride = 17;
          item.outputs = 25;
          values.push_back(item);
        }
      }
    }
    return values;
  }();
  return inventory;
}
}  // namespace generativeqc::dft::hessian_aot
