#include <chrono>

#include "exact_jk_window_probe.hpp"

// The extracted planner uses the same headers and synthetic AOT registry.
#include "baseline.hpp"

namespace {
namespace candidate = generativeqc::dft;
using Clock = std::chrono::steady_clock;

Topology synthetic(std::size_t shells = 40) {
  Topology topology;
  topology.shape.spins = 1;
  for (std::size_t index = 0; index < shells; ++index) {
    const auto angular = index % 13 == 7 ? 2 : (index % 5 == 2);
    topology.add(index * 8 / shells, angular, index % 3 == 0 ? 3 : 1, true);
  }
  return topology;
}

Topology horm_shape(bool larger) {
  Topology topology;
  topology.shape.spins = 1;
  const auto atoms = larger ? 15U : 8U;
  for (unsigned atom = 0; atom < atoms; ++atom) {
    topology.add(atom, 0, atom < 5 ? 6 : 3, true);
    topology.add(atom, 0, atom < 5 ? 3 : 1, true);
    if (atom >= 5) continue;
    topology.add(atom, 0, 1, true);
    topology.add(atom, 1, 3, true);
    topology.add(atom, 1, 1, true);
    topology.add(atom, 2, 1, true);
  }
  return topology;
}

CudaWb97mvJkOptions wide_options() {
  CudaWb97mvJkOptions options;
  options.part = CudaWb97mvJkPart::full_hybrid;
  options.full_exchange_fraction = .2;
  options.prefer_fresh_direction_batches = true;
  options.max_source_groups = options.max_groups = 1ULL << 22;
  options.max_primitive_component_evaluations = options.max_projection_terms = 1ULL << 36;
  options.max_reduction_terms = 1ULL << 37;
  options.source_tile = 4096;
  options.max_workspace_bytes = 8ULL << 30;
  options.max_batch_workspace_bytes = 384ULL << 20;
  options.max_batch_projection_bytes = 96ULL << 20;
  options.max_frozen_multi_right_bytes = 256ULL << 20;
  return options;
}

void compare_bind(baseline::Schedule& left, candidate::Schedule& right, double* arena,
                  const double* basis) {
  baseline::stage_schedule(left, arena, basis);
  candidate::stage_schedule(right, arena, basis);
  compare_staged(left, right);
}

struct Counters {
  std::size_t components, projections, reductions, bytes, source_groups;
};

Counters check(const Topology& topology, const CudaWb97mvJkOptions& options,
               cudaError_t expected = cudaSuccess, bool bind = false,
               const generativeqc::integrals::CoulombDerivativeOmissions* omissions = nullptr,
               bool expect_compact_census = false) {
  baseline::Schedule left;
  candidate::Schedule right;
  const auto old_status =
      baseline::schedule(topology.shape, topology.shells, options, left, omissions);
  const auto new_status =
      candidate::schedule(topology.shape, topology.shells, options, right, omissions);
  if (old_status != expected || new_status != expected)
    throw std::runtime_error(std::string(left.refusal) + " / " + right.refusal + " (expected " +
                             std::to_string(expected) + ", got " + std::to_string(old_status) +
                             " / " + std::to_string(new_status) + ")");
  if (expected == cudaSuccess) {
    const bool deferred = candidate::has_deferred_windows(right);
    if (expect_compact_census) {
      require(deferred, "expected deferred windows");
      require(std::ranges::any_of(right.windows,
                                  [](const auto& window) { return window.compact_census; }),
              "expected compact census");
    }
    if (deferred) {
      CudaWb97mvJkOptions tile_options;
      require(candidate::canonical_window_options(topology.shape, options, right.plan.panels,
                                                  tile_options),
              "deferred window options");
      double basis[32]{};
      auto arena = bind ? std::make_unique_for_overwrite<double[]>(left.plan.bytes / sizeof(double))
                        : nullptr;
      auto originals = std::exchange(left.windows, {});
      auto quotes = std::exchange(right.windows, {});
      compare(left, right);
      require(originals.size() == quotes.size(), "deferred window count");
      for (std::size_t index = 0; index < quotes.size(); ++index) {
        const auto& quote = quotes[index];
        require(quote.groups.empty() && quote.batches.empty() && quote.reduction_entries.empty(),
                "admission retained complete descriptors");
        candidate::Schedule window;
        require(
            candidate::materialize_frozen_window(quote, topology.shells, topology.shape,
                                                 tile_options, right.plan, window) == cudaSuccess,
            "deferred window materialization");
        compare(originals[index], window);
        if (bind) compare_bind(originals[index], window, arena.get(), basis);
        originals[index] = {};
      }
    } else {
      compare(left, right);
      if (bind) {
        double basis[32]{};
        auto arena = std::make_unique_for_overwrite<double[]>(left.plan.bytes / sizeof(double));
        if (left.windows.empty()) compare_bind(left, right, arena.get(), basis);
        for (std::size_t window = 0; window < left.windows.size(); ++window)
          compare_bind(left.windows[window], right.windows[window], arena.get(), basis);
      }
    }
  } else {
    require(left.admission_failure == right.admission_failure, "failed admission category");
    require(std::string_view(left.refusal) == right.refusal, "failed admission reason");
    require(std::tie(left.plan.components, left.plan.projections, left.plan.reductions,
                     left.plan.bytes) == std::tie(right.plan.components, right.plan.projections,
                                                  right.plan.reductions, right.plan.bytes),
            "failed admission details");
  }
  return {left.plan.components, left.plan.projections, left.plan.reductions, left.plan.bytes,
          left.source_groups};
}

void test_inventory() {
  auto options = wide_options();
  options.max_groups = 1000;
  options.source_tile = 19;
  options.max_workspace_bytes = 24ULL << 20;
  options.max_batch_workspace_bytes = 16ULL << 20;
  options.max_batch_projection_bytes = 4ULL << 20;
  options.max_retained_window_source_bytes = 0;

  Topology cartesian;
  cartesian.shape.spins = 2;
  for (unsigned i = 0; i < 7; ++i) cartesian.add(i / 2, i % 2, 3, false);
  check(cartesian, options, cudaSuccess, true);
  auto correction = options;
  correction.part = CudaWb97mvJkPart::exact;
  correction.full_exchange_fraction = 0;
  correction.range_exchange = CudaWb97mvJkOptions::RangeExchange{0, .2, .3};
  check(cartesian, correction, cudaSuccess, true);

  const auto spherical = synthetic(9);
  check(spherical, options, cudaSuccess, true);
  auto retained = options;
  retained.max_retained_window_source_bytes = SIZE_MAX;
  retained.radial_tile = 5;
  check(spherical, retained, cudaSuccess, true);

  Topology coincident;
  coincident.shape.spins = 1;
  for (unsigned i = 0; i < 6; ++i) coincident.add(0, i % 3, 1, true);
  check(coincident, options, cudaSuccess, true);

  auto screened = options;
  screened.max_source_groups = 10;
  screened.max_frozen_replay_candidates = 1000;
  screened.frozen_atom_block_size = 1;
  auto restricted = cartesian;
  restricted.shape.spins = 1;
  generativeqc::integrals::CoulombDerivativeOmissions certificate;
  certificate.bound = certificate.max_bound;
  certificate.sources.push_back({0, 0, 6, 6});
  check(restricted, screened, cudaSuccess, false, &certificate);
  screened.max_source_groups = 1000;
  check(restricted, screened, cudaSuccess, true, &certificate);

  // Source and work caps are inclusive. Singleton windows isolate the
  // aggregate cap from a split that could change per-window work.
  Topology limits;
  limits.shape.spins = 1;
  for (unsigned i = 0; i < 4; ++i) limits.add(i, 0, 1, false);
  auto capped = options;
  capped.source_tile = 1;
  capped.max_groups = 8;
  const auto exact = check(limits, capped);
  capped.max_source_groups = exact.source_groups;
  capped.max_primitive_component_evaluations = exact.components;
  capped.max_projection_terms = exact.projections;
  // The local reductions cap sees unshared work before canonical residency.
  check(limits, capped);
  auto deferred_limits = capped;
  deferred_limits.stream_frozen_windows = true;
  check(limits, deferred_limits, cudaSuccess, true, nullptr, true);
  const auto check_one_short = [&](auto cap) {
    auto one_short = capped;
    --(one_short.*cap);
    check(limits, one_short, cudaErrorInvalidValue);
    one_short.stream_frozen_windows = true;
    check(limits, one_short, cudaErrorInvalidValue);
  };
  check_one_short(&CudaWb97mvJkOptions::max_groups);
  check_one_short(&CudaWb97mvJkOptions::max_source_groups);
  check_one_short(&CudaWb97mvJkOptions::max_primitive_component_evaluations);
  check_one_short(&CudaWb97mvJkOptions::max_projection_terms);
  capped.max_reduction_terms = exact.reductions;
  check(limits, capped);
  --capped.max_reduction_terms;
  check(limits, capped, cudaErrorInvalidValue);
  capped.stream_frozen_windows = true;
  check(limits, capped, cudaErrorInvalidValue);

  auto ordered = options;
  ordered.source_tile = 0;
  ordered.max_resident_integral_bytes = 0;
  ordered.max_workspace_bytes = check(limits, ordered).bytes;
  check(limits, ordered, cudaSuccess, true);
  --ordered.max_workspace_bytes;
  check(limits, ordered, cudaErrorInvalidValue);

  Topology missing_closure;
  missing_closure.shape.spins = 1;
  missing_closure.add(0, 3, 1, false);
  auto tiny_arena = options;
  tiny_arena.max_workspace_bytes = 1;
  check(missing_closure, tiny_arena, cudaErrorNotSupported);

  // Exercise a genuine ordinary refusal and the production 2^22 limits.
  const auto widened = synthetic(30);
  auto ordinary = wide_options();
  ordinary.max_source_groups = ordinary.max_groups = 100'000;
  check(widened, ordinary, cudaErrorInvalidValue);
  check(widened, wide_options());
  auto streamed = wide_options();
  streamed.stream_frozen_windows = true;
  streamed.max_groups = 100'000;
  streamed.max_retained_window_source_bytes = 0;
  check(widened, streamed, cudaSuccess, true, nullptr, true);
  auto stream_short = streamed;
  stream_short.max_source_groups = 100;
  check(widened, stream_short, cudaErrorInvalidValue);
  screened.stream_frozen_windows = true;
  screened.max_groups = 32;
  screened.max_source_groups = 10;
  check(restricted, screened, cudaErrorInvalidValue);
  check(restricted, screened, cudaSuccess, true, &certificate);
  auto retained_stream = retained;
  retained_stream.stream_frozen_windows = true;
  retained_stream.radial_tile = 64;
  check(spherical, retained_stream, cudaSuccess, true);
  auto fallback = wide_options();
  fallback.max_source_groups = 100'000;
  check(widened, fallback);  // Deferred ordered metadata is materialized on fallback.
  check(synthetic(76), wide_options(), cudaErrorInvalidValue);
  std::cout << "Exact J/K host inventories and binding descriptors match element by element\n";
}

void test_missing_closure() {
  omit_pppp_closure = true;
  auto options = wide_options();
  options.stream_frozen_windows = true;
  options.max_groups = 16;
  Topology topology;
  topology.shape.spins = 1;
  topology.add(0, 1, 1, false);
  topology.add(0, 0, 1, false);
  topology.add(1, 1, 1, false);
  check(topology, options, cudaErrorNotSupported);
}

template <class Plan, class Build, class Stage>
void benchmark(std::string_view label, const Topology& topology, Build build, Stage stage) {
  const auto options = wide_options();
  static double basis[32];
  Plan schedule;
  const auto start = Clock::now();
  if (build(topology.shape, topology.shells, options, schedule, nullptr) != cudaSuccess)
    throw std::runtime_error(schedule.refusal);
  const auto ready = Clock::now();
  std::unique_ptr<double[]> arena(new double[schedule.plan.bytes / sizeof(double)]);
  for (auto& window : schedule.windows) stage(window, arena.get(), basis);
  const auto bound = Clock::now();
  const auto ms = [](auto duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  };
  std::cout << label << " aos=" << topology.shape.nao
            << " canonical_sources=" << schedule.source_groups
            << " windows=" << schedule.windows.size() << " inventory_ms=" << ms(ready - start)
            << " bind_packing_ms=" << ms(bound - ready) << " total_ms=" << ms(bound - start)
            << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      test_inventory();
    } else if (std::string_view(argv[1]) == "missing-closure") {
      test_missing_closure();
    } else {
      const auto topology = argc == 3 && std::string_view(argv[2]) != "synthetic"
                                ? horm_shape(std::string_view(argv[2]) == "24151")
                                : synthetic();
      const std::string_view arm(argv[1]);
      if (arm == "verify") {
        auto options = wide_options();
        options.stream_frozen_windows = true;
        check(topology, options, cudaSuccess, true, nullptr, true);
        std::cout << "HORM " << argv[2]
                  << " shape matches the original planner element by element\n";
      } else if (arm == "baseline")
        benchmark<baseline::Schedule>(arm, topology, baseline::schedule, baseline::stage_schedule);
      else if (arm == "candidate")
        benchmark<candidate::Schedule>(arm, topology, candidate::schedule,
                                       candidate::stage_schedule);
      else if (arm == "streamed") {
        const auto stream = [](auto shape, auto shells, auto options, auto& plan, auto omissions) {
          options.stream_frozen_windows = true;
          return candidate::schedule(shape, shells, options, plan, omissions);
        };
        const auto stage = [](auto& window, auto* arena, auto* basis) {
          if (window.deferred_sources.empty()) candidate::stage_schedule(window, arena, basis);
        };
        benchmark<candidate::Schedule>(arm, topology, stream, stage);
      } else
        throw std::invalid_argument("unknown benchmark arm");
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
