#include "exact_jk_window_probe.hpp"

#include <set>

namespace {
using Omissions = generativeqc::integrals::CoulombDerivativeOmissions;
using Failure = CudaWb97mvJkAdmissionFailure;

CudaWb97mvJkOptions options_for_windows() {
  CudaWb97mvJkOptions options;
  options.part = CudaWb97mvJkPart::full_hybrid;
  options.full_exchange_fraction = .2;
  options.prefer_fresh_direction_batches = true;
  options.source_tile = 11;
  options.max_groups = 48;
  options.max_retained_window_source_bytes = 0;
  return options;
}

Schedule admitted(const Topology& topology, const CudaWb97mvJkOptions& options,
                  const Omissions* certificate = nullptr) {
  Schedule result;
  const auto status = schedule(topology.shape, topology.shells, options, result, certificate);
  require(status == cudaSuccess, result.refusal);
  require(!result.windows.empty(), "fixture did not select canonical windows");
  return result;
}

void refused(const Topology& topology, const CudaWb97mvJkOptions& options, cudaError_t error,
             std::string_view reason, Failure category = Failure::other) {
  Schedule result;
  const auto status = schedule(topology.shape, topology.shells, options, result);
  if (status != error || result.refusal != reason || result.admission_failure != category)
    throw std::runtime_error("expected status " + std::to_string(error) + " for '" +
                             std::string(reason) + "', got " + std::to_string(status) + " for '" +
                             result.refusal + "'");
}

Quartet row_of(const DeviceGroup& group, const Topology& topology) {
  Quartet row{};
  for (unsigned slot = 0; slot < 4; ++slot) {
    const auto ao = group.shells[slot].ao_begin;
    const auto found = std::ranges::find(topology.shells, ao, &Shell::ao_begin);
    require(found != topology.shells.end(), "descriptor references an unknown shell");
    row[slot] = found - topology.shells.begin();
  }
  return row;
}

Quartet orbit_key(const Quartet& row) {
  auto ab = std::minmax(row[0], row[1]);
  auto cd = std::minmax(row[2], row[3]);
  if (cd < ab) return {cd.first, cd.second, ab.first, ab.second};
  return {ab.first, ab.second, cd.first, cd.second};
}

void check_coverage(const Topology& topology, const Schedule& inventory,
                    const Omissions* certificate = nullptr) {
  std::set<Quartet> seen, sources;
  for (const auto& window : inventory.windows) {
    std::optional<Quartet> previous;
    std::set<std::size_t> right_atoms;
    for (const auto& group : window.device_groups) {
      const auto row = row_of(group, topology);
      require(!previous || *previous < row, "ordered shell tuples within a window");
      previous = row;
      require(seen.insert(row).second, "shell quartet repeated across windows");
      const auto key = orbit_key(row);
      require(group.source == (key == row), "canonical resident row");
      if (group.source) sources.insert(key);
      bool has_anchor = false;
      for (const auto shell : row) {
        const auto atom = topology.shells[shell].atom;
        if (atom == window.translation_anchor)
          has_anchor = true;
        else
          right_atoms.insert(atom);
      }
      require(has_anchor, "translation anchor is absent from a quartet");
    }
    require(std::ranges::equal(right_atoms, window.frozen_atoms), "active atom order");
  }

  const auto count = topology.shells.size();
  for (std::size_t a = 0; a < count; ++a)
    for (std::size_t b = 0; b < count; ++b)
      for (std::size_t c = 0; c < count; ++c)
        for (std::size_t d = 0; d < count; ++d) {
          const Quartet row{a, b, c, d};
          const bool dropped =
              certificate && std::ranges::binary_search(certificate->sources, orbit_key(row));
          require(seen.contains(row) == !dropped, "ordered shell quartet coverage");
        }
  require(seen.size() == inventory.ordered_groups && sources.size() == inventory.source_groups,
          "ordered and canonical source counts");
}

void check_streamed(const Topology& topology, CudaWb97mvJkOptions options) {
  auto eager = admitted(topology, options);
  check_coverage(topology, eager);
  options.stream_frozen_windows = true;
  auto streamed = admitted(topology, options);
  require(!has_deferred_windows(eager) && has_deferred_windows(streamed), "eager/deferred arms");
  require(streamed.windows.size() > 1, "fixture needs multiple windows");

  CudaWb97mvJkOptions tile_options;
  require(canonical_window_options(topology.shape, options, streamed.plan.panels, tile_options),
          "streamed workspace partition");
  auto arena = std::make_unique_for_overwrite<double[]>(streamed.plan.bytes / sizeof(double));
  const std::vector<double> basis(streamed.plan.basis_elements);
  std::uint64_t primitive_work{}, projections{}, reductions{};
  std::size_t ordered_groups{}, source_groups{}, radial_records{};
  bool compact = false;
  std::size_t index{};
  for (auto& quote : streamed.windows) {
    compact |= quote.compact_census;
    require(!quote.deferred_sources.empty() && quote.device_groups.empty() && quote.tiles.empty() &&
                quote.batches.empty() && quote.reduction_entries.empty() && quote.inputs.empty(),
            "admission kept full window descriptors");
    Schedule window;
    require(materialize_frozen_window(quote, topology.shells, topology.shape, tile_options,
                                      streamed.plan, window) == cudaSuccess,
            "materialize admitted window");
    require(quote.plan == window.plan, "quoted window work and workspace");
    require(quote.window_group_count == window.device_groups.size() &&
                quote.batch_count == window.batches.size() &&
                quote.batch_reduction_count == window.batch_reductions.size() &&
                quote.reduction_offset_count == window.reduction_offsets.size() &&
                quote.reduction_entry_count == window.reduction_entries.size(),
            "quoted descriptor extents");
    require(window.plan.bytes <= streamed.plan.bytes &&
                window.plan.batch_bytes <= options.max_batch_workspace_bytes,
            "materialized workspace bounds");
    const auto sources = std::ranges::count_if(
        window.device_groups, [](const DeviceGroup& group) { return group.source; });
    require(static_cast<std::size_t>(sources) == quote.deferred_sources.size(),
            "quoted canonical source count");
    source_groups += sources;
    ordered_groups += window.device_groups.size();
    primitive_work += window.plan.components;
    projections += window.plan.projections;
    reductions += window.plan.reductions;
    radial_records += window.plan.radial_records;
    auto& reference = eager.windows.at(index++);
    compare(reference, window);
    stage_schedule(reference, arena.get(), basis.data());
    stage_schedule(window, arena.get(), basis.data());
    compare_staged(reference, window);
    quote = std::move(window);
  }
  require(compact, "fixture did not exercise a compact census");
  require(streamed.source_groups == source_groups && streamed.ordered_groups == ordered_groups &&
              streamed.plan.components == primitive_work &&
              streamed.plan.projections == projections && streamed.plan.reductions == reductions &&
              streamed.plan.radial_records == radial_records,
          "aggregate census totals");
  require(streamed.plan.bytes <= options.max_workspace_bytes, "aggregate workspace bounds");
  compare(eager, streamed);
}

Topology topology_for(std::string_view kind) {
  Topology topology;
  topology.shape.spins = 1;
  topology.add(0, 0, 2, false);
  topology.add(0, 1, 1, false);
  topology.add(kind == "coincident" ? 0 : 1, kind == "spherical-d" ? 2 : 1, 2, true);
  topology.add(kind == "coincident" ? 0 : 2, 0, 1, false);
  topology.add(kind == "coincident" ? 0 : 2, kind == "coincident" ? 2 : 0, 1, true);
  return topology;
}

void test_retention_cap() {
  const auto topology = topology_for("cartesian-sp");
  auto options = options_for_windows();
  options.max_retained_window_source_bytes = options.max_batch_workspace_bytes;
  const auto eager = admitted(topology, options);
  const auto retained_bytes = eager.plan.retained_window_source_bytes;
  require(retained_bytes > 1 && eager.windows.size() > 1,
          "fixture needs a retained tail across multiple windows");

  options.stream_frozen_windows = true;
  options.max_retained_window_source_bytes = retained_bytes - 1;
  const auto one_short = admitted(topology, options);
  require(!one_short.plan.retained_window_source_bytes, "one-short cap retained the tail");
  require(has_deferred_windows(one_short), "one-short cap discarded the deferred windows");

  options.max_retained_window_source_bytes = retained_bytes;
  const auto exact = admitted(topology, options);
  require(!has_deferred_windows(exact), "exact cap should select eager retention");
  require(exact.plan.retained_window_source_bytes == retained_bytes,
          "exact cap should retain the full tail");
  compare(eager, exact);
}

void test_limits() {
  Topology topology;
  topology.shape.spins = 1;
  for (unsigned atom = 0; atom < 4; ++atom) topology.add(atom, 0, 4, false);

  auto options = options_for_windows();
  // Singleton leaves keep a one-short limit from being satisfied by a split.
  options.source_tile = 1;
  options.max_groups = 8;
  options.max_frozen_owner_bytes = 0;
  // Keep projection scratch below the radial fold for this fixture so the
  // arena cannot absorb a tighter byte cap by choosing shorter projections.
  options.max_batch_projection_bytes = 512;
  const auto wide = admitted(topology, options);
  const auto& largest_window =
      *std::ranges::max_element(wide.windows, {}, &Schedule::window_group_count);
  const auto& groups = largest_window.device_groups;
  require(groups.size() == options.max_groups, "fixture must reach the ordered group cap");
  options.max_batch_projection_bytes =
      (groups[1].projected_offset - groups[0].projected_offset) * sizeof(double);
  options.max_source_groups = wide.source_groups;
  options.max_primitive_component_evaluations = wide.plan.components;
  options.max_projection_terms = wide.plan.projections;
  options.max_reduction_terms = wide.plan.reductions;
  options.max_workspace_bytes = wide.plan.bytes;
  options.max_batch_workspace_bytes = wide.plan.batch_bytes;
  check_streamed(topology, options);
  const auto one_short = [&](auto cap, std::string_view reason, Failure category = Failure::other) {
    auto tight = options;
    --(tight.*cap);
    refused(topology, tight, cudaErrorInvalidValue, reason, category);
    tight.stream_frozen_windows = true;
    refused(topology, tight, cudaErrorInvalidValue, reason, category);
  };
  constexpr std::string_view aggregate =
      "aggregate canonical primitive, projection, or reduction work bound";
  one_short(&CudaWb97mvJkOptions::max_groups, "ordered group bound");
  one_short(&CudaWb97mvJkOptions::max_source_groups, "canonical source group bound",
            Failure::canonical_source_limit);
  one_short(&CudaWb97mvJkOptions::max_primitive_component_evaluations, aggregate);
  one_short(&CudaWb97mvJkOptions::max_projection_terms, aggregate);
  one_short(&CudaWb97mvJkOptions::max_reduction_terms, aggregate);
  one_short(&CudaWb97mvJkOptions::max_workspace_bytes,
            "canonical tile resident/batch arena admission");
  one_short(&CudaWb97mvJkOptions::max_batch_workspace_bytes,
            "canonical tile resident/batch arena admission");
  one_short(&CudaWb97mvJkOptions::max_batch_projection_bytes,
            "canonical tile resident/batch arena admission");
}

void test_certificate() {
  const auto topology = topology_for("cartesian-sp");
  auto options = options_for_windows();
  options.frozen_atom_block_size = 1;
  auto unscreened = admitted(topology, options);
  check_coverage(topology, unscreened);
  require(unscreened.source_groups > 1, "certificate fixture needs multiple sources");

  Omissions certificate;
  certificate.bound = certificate.max_bound;
  certificate.sources.push_back({0, 0, 4, 4});
  options.max_source_groups = unscreened.source_groups - certificate.sources.size();
  const auto certified = admitted(topology, options, &certificate);
  require(certified.source_groups == options.max_source_groups, "certified source count");
  require(certified.plan.components < unscreened.plan.components &&
              certified.plan.projections < unscreened.plan.projections &&
              certified.plan.reductions < unscreened.plan.reductions,
          "certified work after omissions");
  check_coverage(topology, certified, &certificate);

  options.stream_frozen_windows = true;
  refused(topology, options, cudaErrorInvalidValue, "canonical source group bound",
          Failure::canonical_source_limit);
  const auto screened_with_streaming = admitted(topology, options, &certificate);
  require(!has_deferred_windows(screened_with_streaming), "certified windows should be eager");
  compare(certified, screened_with_streaming);

  options.max_source_groups = unscreened.source_groups;
  auto retry = admitted(topology, options);
  require(has_deferred_windows(retry) && retry.source_groups == unscreened.source_groups,
          "wide unscreened retry restores omitted sources");
}

void test_missing_closure() {
  omit_pppp_closure = true;
  auto options = options_for_windows();
  const auto topology = topology_for("cartesian-sp");
  const auto compare_missing = [&](const auto& attempt) {
    Schedule result;
    require(schedule(topology.shape, topology.shells, attempt, result) == cudaErrorNotSupported,
            "missing AOT closure status");
    return std::string_view(result.refusal);
  };
  const auto eager_reason = compare_missing(options);
  options.stream_frozen_windows = true;
  require(compare_missing(options) == eager_reason, "missing AOT closure refusal");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "expected a single test case");
    const std::string_view which(argv[1]);
    if (which == "limits")
      test_limits();
    else if (which == "retention-cap")
      test_retention_cap();
    else if (which == "certificate")
      test_certificate();
    else if (which == "missing-closure")
      test_missing_closure();
    else if (which == "cartesian-sp" || which == "spherical-d" || which == "coincident")
      check_streamed(topology_for(which), options_for_windows());
    else
      throw std::invalid_argument("unknown test case");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
