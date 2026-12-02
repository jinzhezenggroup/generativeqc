#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#ifndef GENERATIVEQC_EXACT_JK_HOST_PROBE
#include <cuda/atomic>
#endif
#include <iterator>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "dft/contracted_coulomb.hpp"
#include "dft/cuda_wb97mv_nuclear_jk.hpp"
#include "dft/factorized_hessian_integral.hpp"
#include "dft/factorized_hessian_radial_pair.hpp"
#include "dft/frozen_jk_owner_segments.hpp"
#include "dft/hessian_aot.hpp"
#include "integrals/coulomb_derivative_envelope.hpp"
#ifndef GENERATIVEQC_EXACT_JK_HOST_PROBE
#include "integrals/eri_geometry.hpp"
#include "response/nuclear_integral_response.cuh"
#endif
#include "response/wb97mv_nuclear_jk.cuh"

namespace generativeqc::dft {
namespace {
namespace aot = hessian_aot;
namespace contracted = aot::contracted;
namespace maps = generativeqc_wb97mv_nuclear_jk_ad;
using Shell = integrals::CudaOneElectronShell;
using Quartet = std::array<std::size_t, 4>;
// A closure key encodes one generated selector followed by four shell momenta (s–f).
constexpr unsigned angular_count = 4;
constexpr unsigned frozen_fields = 20;
constexpr unsigned shared_frozen_quartets = 81;
constexpr std::size_t closure_count =
    std::size(maps::radial) * angular_count * angular_count * angular_count * angular_count;
constexpr std::size_t angular_closures = closure_count / std::size(maps::radial);
constexpr std::array<std::array<unsigned, 4>, 8> permutations{{{{0, 1, 2, 3}},
                                                               {{1, 0, 2, 3}},
                                                               {{0, 1, 3, 2}},
                                                               {{1, 0, 3, 2}},
                                                               {{2, 3, 0, 1}},
                                                               {{3, 2, 0, 1}},
                                                               {{2, 3, 1, 0}},
                                                               {{3, 2, 1, 0}}}};

struct WindowQuartet {
  std::array<std::uint32_t, 4> shells;
  std::size_t source;

  Quartet indices() const { return {shells[0], shells[1], shells[2], shells[3]}; }
};

struct WindowSelection {
  std::span<const WindowQuartet> ordered;
  std::size_t sources{};
};

Quartet quartet_at(std::size_t ordinal, std::size_t shells, const WindowSelection& selection) {
  if (!selection.ordered.empty()) return selection.ordered[ordinal].indices();
  Quartet indices{};
  for (unsigned slot = 4; slot-- > 0;) {
    indices[slot] = ordinal % shells;
    ordinal /= shells;
  }
  return indices;
}

/** Every canonical source owns a disjoint orbit. Skip repeated permutations
 * by testing the two pairs and their exchange, then order the union by shell
 * index. Carry the source ordinal so residency can bind it in one pass. */
std::vector<WindowQuartet> order_window(std::span<const Quartet> canonical, std::size_t shells) {
  std::vector<WindowQuartet> ordered;
  if (canonical.size() <= ordered.max_size() / permutations.size())
    ordered.reserve(canonical.size() * permutations.size());
  for (std::size_t source = 0; source < canonical.size(); ++source) {
    const auto& q = canonical[source];
    const bool equal_first = q[0] == q[1], equal_second = q[2] == q[3];
    const bool equal_pairs = q[0] == q[2] && q[1] == q[3];
    for (unsigned exchange = 0; exchange < (equal_pairs ? 1U : 2U); ++exchange)
      for (unsigned second = 0; second < (equal_second ? 1U : 2U); ++second)
        for (unsigned first = 0; first < (equal_first ? 1U : 2U); ++first) {
          const auto& slots = permutations[exchange ? 4 + 2 * first + second : 2 * second + first];
          ordered.push_back(
              {{static_cast<std::uint32_t>(q[slots[0]]), static_cast<std::uint32_t>(q[slots[1]]),
                static_cast<std::uint32_t>(q[slots[2]]), static_cast<std::uint32_t>(q[slots[3]])},
               source});
        }
  }
  if (shells > ordered.size()) {
    // Sparse windows can touch a large topology in just a few entries.
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.shells < b.shells; });
    return ordered;
  }
  std::vector<WindowQuartet> scratch(ordered.size());
  // Use a shell pair as one digit when its histogram fits the window.
  const bool pair_digits = shells <= ordered.size() / shells;
  std::vector<std::size_t> offsets(pair_digits ? shells * shells : shells);
  const unsigned stride = pair_digits ? 2 : 1;
  for (unsigned end_slot = 4; end_slot; end_slot -= stride) {
    const auto digit = [&](const WindowQuartet& item) -> std::size_t {
      const auto& q = item.shells;
      return pair_digits ? std::size_t{q[end_slot - 2]} * shells + q[end_slot - 1]
                         : q[end_slot - 1];
    };
    std::fill(offsets.begin(), offsets.end(), 0);
    for (const auto& item : ordered) ++offsets[digit(item)];
    std::size_t end{};
    for (auto& offset : offsets) {
      const auto count = offset;
      offset = end;
      end += count;
    }
    for (const auto& item : ordered) scratch[offsets[digit(item)]++] = item;
    scratch.swap(ordered);
  }
  return ordered;
}

unsigned orbit_size(const Quartet& q) {
  return (q[0] == q[1] ? 1 : 2) * (q[2] == q[3] ? 1 : 2) * (q[0] == q[2] && q[1] == q[3] ? 1 : 2);
}

/** Sort within each pair and then sort the pairs, retaining the first orbit
 * permutation for ties so both derivative incidence legs keep their order. */
std::array<unsigned, 4> canonical_slots(const Quartet& quartet) {
  std::array<unsigned, 4> slots{0, 1, 2, 3};
  if (quartet[1] < quartet[0]) std::swap(slots[0], slots[1]);
  if (quartet[3] < quartet[2]) std::swap(slots[2], slots[3]);
  const auto first = quartet[slots[0]], second = quartet[slots[2]];
  if (second < first || (second == first && quartet[slots[3]] < quartet[slots[1]])) {
    std::swap(slots[0], slots[2]);
    std::swap(slots[1], slots[3]);
  }
  return slots;
}

/** Index the immutable AOT inventory in registry order. Windows share only
 * selectors, not bound omega values or mutable schedule metadata. */
const auto& eri_program_index() {
  static const auto index = [] {
    std::array<std::vector<const aot::Program*>, closure_count> result;
    for (const auto& program : aot::programs()) {
      const auto& signature = program.signature;
      if (program.kind != aot::Kind::integral || signature.family != "eri" ||
          signature.angular.size() != 4 ||
          std::ranges::any_of(signature.angular,
                              [](unsigned order) { return order >= angular_count; }))
        continue;
      std::size_t angular{};
      for (const auto order : signature.angular) angular = angular * angular_count + order;
      for (std::size_t selector = 0; selector < std::size(maps::radial); ++selector)
        if (signature.radial == maps::radial[selector])
          result[selector * angular_closures + angular].push_back(&program);
    }
    return result;
  }();
  return index;
}

/** Validate each Cartesian component exactly once, in AOT registry order. */
template <class Visit>
bool visit_eri_closure(std::size_t key, double omega, std::size_t components, Visit&& visit) {
  std::array<bool, 10000> covered;
  std::fill_n(covered.begin(), components, false);
  for (const auto* indexed : eri_program_index()[key]) {
    const auto& program = *indexed;
    if (!program.accepts_omega(omega) || program.centers != 4 || program.record_stride != 17 ||
        program.outputs != 25 || program.components.empty() || program.components.size() > 16)
      return false;
    for (const auto component : program.components) {
      if (component >= components || covered[component]) return false;
      covered[component] = true;
    }
    if (!visit(program)) return false;
  }
  return std::all_of(covered.begin(), covered.begin() + components,
                     [](bool value) { return value; });
}

struct DeviceGroup {
  Shell shells[4];
  long long atoms[4];
  std::size_t components{}, quartets{};
  maps::Kernel kernel;
  std::size_t cache_strides[4]{};
  unsigned cache_slots[4]{0, 1, 2, 3};
  std::size_t resident_offset{}, records_offset{}, projected_offset{};
  std::size_t mixed_offset{};
  std::uint32_t mixed_component_end{}, mixed_source{};
  unsigned char mixed_slots[4]{};
  bool source{};
  double exchange_fraction{};
};
struct DeviceTile {
  unsigned components[16]{};
  unsigned count{};
};
struct Tile {
  const aot::Program* program{};
  DeviceTile device;
  double omega{};
};
struct Group {
  std::size_t radials{}, closure{}, resident_offset{}, resident_source{};
};
// The compiler's Coulomb map publishes (ab) and (cd). Its exchange incidences
// (ac) and (bd) are identically zero, not density- or geometry-screened.
__host__ __device__ unsigned fock_incidence_count(maps::Kernel kernel) {
  return kernel == maps::Kernel::k_coulomb ? 2 : 4;
}
__host__ __device__ unsigned frozen_motion_fields(const DeviceGroup& group, unsigned spins) {
  return spins * fock_incidence_count(group.kernel);
}
std::size_t quartet_reduction_bound(const DeviceGroup& group, std::size_t spins) {
  return 25 + 2 * spins * fock_incidence_count(group.kernel);
}
std::size_t projection_bound(const DeviceGroup& group) {
  auto terms = group.quartets;
  for (const auto& shell : group.shells)
    if (shell.angular > 1 && shell.ao_count != (shell.angular + 1) * (shell.angular + 2) / 2)
      terms *= 3;
  return terms;
}
struct Layout {
  std::size_t bytes{}, matrix{}, panels{}, basis_elements{}, groups{}, tiles{}, shells{}, records{},
      raw{}, cache{}, projected{}, candidates{}, status{}, max_components{}, max_quartets{},
      radial_records{}, candidate_count{}, resident{}, resident_direction{}, resident_bytes{};
  std::uint64_t components{}, projections{}, reductions{};
  std::size_t batch_records{}, batch_raw{}, batch_inputs{}, batch_reductions{}, batch_projected{},
      reduction_offsets{}, reduction_entries{}, batch_bytes{}, projection_run_count{};
  std::size_t frozen_owners{}, frozen_owner_capacity{}, frozen_owner_build_bytes{};
  std::size_t frozen_mixed{}, frozen_mixed_bytes{};
  std::size_t retained_window_source_bytes{};
  std::size_t prepared_geometry{}, prepared_count{};
  std::size_t active_components{}, active_component_capacity{};
  std::size_t window_radials{};
  bool paired_radial_cache{};
  bool operator==(const Layout&) const = default;
};
enum class WindowMetadata { complete, sizes_only, deferred };
struct RawBatch {
  std::size_t group{}, tile{}, begin{}, count{}, record{}, raw{};
};
struct BatchReduction {
  std::size_t group{}, tile{}, first{}, count{};
};
struct BatchRun {
  std::size_t tile{}, first{}, count{};
};
struct ProjectionRun {
  std::size_t first{}, count{}, offset{};
};
struct FrozenProjectionSpan {
  std::size_t first{}, end{};
  std::uint64_t projections{}, reductions{}, fields{};
};
struct ReductionEntry {
  std::uint32_t group;
  std::uint8_t incidence, first, second;
};
struct FrozenOwnerBin {
  FrozenProjectionSpan projection;
  std::uint32_t first{}, end{}, first_value{}, next_value{}, owner{UINT32_MAX};
};
struct FrozenGroupBins {
  std::array<std::uint32_t, 4> bins;
  std::uint32_t partial_base;
  unsigned count{};
  unsigned fock_base[4];
};
struct FrozenOwners {
  std::vector<FrozenOwnerBin> bins;
  std::vector<std::uint32_t> values;
  std::vector<frozen_jk::OwnerSegment> segments;
};
struct FrozenOwnerView {
  const FrozenOwnerBin* bins{};
  const std::uint32_t* values{};
  const frozen_jk::OwnerSegment* segments{};
};
enum class FrozenMixedAdmission {
  unconsidered,
  inactive,
  no_anchor,
  incomplete_callback,
  extent,
  footprint_limit,
  arena_lease,
  admitted
};
struct FrozenMixed {
  aot::IntegralMixedLaunch launch{};
  std::size_t components{}, sources{}, primitive_components{}, right_lanes{}, chunk_fields{};
  FrozenMixedAdmission admission{};
};
struct FrozenMixedColumn {
  const double* jets{};
  unsigned axis{};
};
struct ActiveComponentSpan {
  std::size_t offset{}, count{}, max_radials{};
  std::uint64_t evaluations{}, reduction_terms{};
};
using ActiveComponentAtom = std::array<ActiveComponentSpan, 5>;
struct ContractedPair {
  unsigned first{}, second{}, rank{};
};
struct ContractedGroup {
  unsigned left{}, right{};
};
struct ContractedClass {
  std::vector<ContractedPair> pairs;
  std::size_t metadata{}, geometry{}, weighted{}, unweighted{};
};
struct ContractedPlan {
  std::array<ContractedClass, 3> classes;
  std::array<std::array<std::size_t, 3>, 3> counts{};
  std::size_t pairs{}, window{}, raw{}, groups{}, local{}, keys{}, starts{}, incidences{};
};
struct Schedule {
  Layout plan;
  ContractedPlan contracted;
  FrozenMixed mixed;
  // Share device-ready group descriptors between the planner and upload.
  // Binding packs only the smaller tile list and pointer-bearing batch inputs.
  std::vector<Group> groups;
  std::vector<DeviceGroup> device_groups;
  std::vector<Tile> tiles;
  std::array<std::vector<std::size_t>, closure_count> closure;
  std::vector<RawBatch> batches;
  std::vector<BatchReduction> batch_reductions;
  std::vector<BatchRun> batch_runs;
  std::vector<ProjectionRun> projection_runs;
  std::vector<std::size_t> reduction_offsets;
  std::unique_ptr<ReductionEntry[]> reduction_storage;
  std::span<const ReductionEntry> reduction_entries;
  std::vector<Schedule> windows;
  // A deferred window keeps its exact admission and the canonical input of the
  // successful leaf. Its device descriptors are built on the submitting thread.
  std::vector<Quartet> deferred_sources;
  std::size_t window_group_count{}, batch_count{}, batch_reduction_count{},
      reduction_offset_count{}, reduction_entry_count{};
  std::size_t mixed_storage_bytes{}, deferred_active_tasks{};
  bool topology_validated{}, compact_census{};
  aot::IntegralMixedLaunch compact_mixed_launch{};
  std::size_t compact_frozen_entries{};
  std::vector<DeviceTile> device_tiles;
  std::vector<aot::FactorizedIntegralBatch> inputs;
  std::vector<std::size_t> frozen_atoms;
  std::vector<ActiveComponentAtom> active_atoms;
  std::vector<aot::FactorizedActiveComponent> active_tasks;
  std::vector<std::uint64_t> replay_source_words;
  std::size_t replay_windows{};
  std::size_t translation_anchor{SIZE_MAX};
  std::size_t ordered_groups{}, source_groups{};
  const char* refusal{"shape, topology, or options"};
  CudaWb97mvJkAdmissionFailure admission_failure{CudaWb97mvJkAdmissionFailure::other};
};

bool has_deferred_windows(const Schedule& schedule) {
  return !schedule.windows.empty() && !schedule.windows.front().deferred_sources.empty();
}

bool multiply(std::size_t first, std::size_t second, std::size_t& result) {
  if (second && first > SIZE_MAX / second) return false;
  result = first * second;
  return true;
}
template <class Counter>
bool add(Counter& value, std::size_t term) {
  if (term > std::numeric_limits<Counter>::max() - value) return false;
  value += term;
  return true;
}
bool append(Layout& plan, std::size_t count, std::size_t width, std::size_t& offset) {
  std::size_t bytes{};
  if (!multiply(count, width, bytes) || bytes > SIZE_MAX - 255 ||
      plan.bytes > SIZE_MAX - bytes - 255)
    return false;
  offset = plan.bytes;
  plan.bytes = (plan.bytes + bytes + 255) / 256 * 256;
  return true;
}
__host__ __device__ unsigned cartesian_count(unsigned angular) {
  return (angular + 1) * (angular + 2) / 2;
}
unsigned blocks(std::size_t count) { return std::min<std::size_t>((count - 1) / 128 + 1, 65535); }

constexpr unsigned fock_pairs[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};

void build_reduction_lists(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                           std::span<const maps::Kernel> kernels, const WindowSelection& selection,
                           std::size_t entries, Schedule& schedule) {
  const auto shell_pairs = shells.size() * shells.size();
  const auto visit = [&](auto&& emit) {
    const auto quartets = schedule.groups.size() / kernels.size();
    for (std::size_t ordinal = 0, index = 0; ordinal < quartets; ++ordinal) {
      const auto q = quartet_at(ordinal, shells.size(), selection);
      const std::size_t atoms[]{shells[q[0]].atom, shells[q[1]].atom, shells[q[2]].atom,
                                shells[q[3]].atom};
      for (const auto kernel : kernels) {
        for (unsigned incidence = 0; incidence < fock_incidence_count(kernel); ++incidence) {
          const auto& pair = fock_pairs[incidence];
          emit(q[pair[0]] * shells.size() + q[pair[1]], index, incidence);
        }
        for (unsigned center = 0; center < 4; ++center)
          if (std::find(atoms, atoms + center, atoms[center]) == atoms + center)
            emit(shell_pairs + atoms[center], index, center);
        ++index;
      }
    }
  };
  std::vector<std::size_t> starts(shell_pairs + shape.atoms + 1);
  visit([&](auto owner, auto, auto) { ++starts[owner + 1]; });
  for (std::size_t owner = 1; owner < starts.size(); ++owner) starts[owner] += starts[owner - 1];
  auto cursor = starts;
  auto incidences = std::make_unique_for_overwrite<ReductionEntry[]>(starts.back());
  visit([&](auto owner, auto index, auto incidence) {
    incidences[cursor[owner]++] = {static_cast<std::uint32_t>(index),
                                   static_cast<std::uint8_t>(incidence), 0, 0};
  });

  // Each AO pair within a shell pair has the same ordered incidence list.
  // Expand it directly into the final CSR span with contiguous writes.
  auto& offsets = schedule.reduction_offsets;
  offsets.reserve(2 + schedule.plan.panels + 3 * shape.atoms);
  schedule.reduction_storage = std::make_unique_for_overwrite<ReductionEntry[]>(entries);
  auto* const output = schedule.reduction_storage.get();
  schedule.reduction_entries = {output, entries};
  offsets.push_back(0);
  for (std::size_t index = 0; index < schedule.groups.size(); ++index)
    output[index] = {static_cast<std::uint32_t>(index), 0, 0, 0};
  auto* next = output + schedule.groups.size();
  const auto append_owner = [&](std::size_t owner, std::uint8_t first, std::uint8_t second) {
    offsets.push_back(next - output);
    next = std::transform(incidences.get() + starts[owner], incidences.get() + starts[owner + 1],
                          next, [&](const ReductionEntry& entry) {
                            return ReductionEntry{entry.group, entry.incidence, first, second};
                          });
  };
  for (unsigned spin = 0; spin < shape.spins; ++spin)
    for (std::size_t first = 0; first < shells.size(); ++first)
      for (std::uint8_t row = 0; row < shells[first].ao_count; ++row)
        for (std::size_t second = 0; second < shells.size(); ++second)
          for (std::uint8_t column = 0; column < shells[second].ao_count; ++column)
            append_owner(first * shells.size() + second, row, column);
  for (std::size_t atom = 0; atom < shape.atoms; ++atom)
    for (std::uint8_t axis = 0; axis < 3; ++axis) append_owner(shell_pairs + atom, axis, 0);
  offsets.push_back(next - output);
}

std::size_t append_batch_arena(Layout& candidate, const Layout& base,
                               const CudaWb97mvJkShape& shape, const CudaWb97mvJkOptions& options,
                               std::size_t records, std::size_t inputs, std::size_t reductions,
                               std::size_t entries, std::size_t raw, std::size_t projected,
                               std::size_t maximum_projected) {
  // Admit the entire optional layout before constructing its host metadata.
  // No partial batch replaces the already admitted ordered streaming schedule.
  if (!append(candidate, records, sizeof(double), candidate.batch_records) ||
      !append(candidate, inputs, sizeof(aot::FactorizedIntegralBatch), candidate.batch_inputs) ||
      !append(candidate, reductions, sizeof(BatchReduction), candidate.batch_reductions) ||
      !append(candidate, 2 + base.panels + 3 * shape.atoms, sizeof(std::size_t),
              candidate.reduction_offsets) ||
      !append(candidate, entries, sizeof(ReductionEntry), candidate.reduction_entries) ||
      candidate.bytes > options.max_workspace_bytes ||
      candidate.bytes - base.bytes > options.max_batch_workspace_bytes)
    return 0;
  const auto available =
      std::min(options.max_workspace_bytes - candidate.bytes,
               options.max_batch_workspace_bytes - (candidate.bytes - base.bytes));
  const auto projection_values =
      std::min({projected, options.max_batch_projection_bytes / sizeof(double),
                available / 256 * 256 / sizeof(double)});
  // Ordered radial folding finishes before any projection, on this same
  // stream. Projection may overwrite the raw outputs but not resident jets.
  const auto scratch_values = std::max(raw, projection_values);
  if (projection_values < maximum_projected || scratch_values > available / 256 * 32 ||
      !append(candidate, scratch_values, sizeof(double), candidate.batch_raw))
    return 0;
  candidate.batch_projected = candidate.batch_raw;
  candidate.batch_bytes = candidate.bytes - base.bytes;
  candidate.window_radials = records / 5;
  return projection_values;
}

void batch_schedule(const CudaWb97mvJkShape& shape, const CudaWb97mvJkOptions& options,
                    std::span<const Shell> shells, std::span<const maps::Kernel> kernels,
                    const WindowSelection& selection, std::span<const std::size_t> sources,
                    Schedule& schedule, WindowMetadata metadata) {
  auto& plan = schedule.plan;
  if (!plan.resident_bytes || !options.max_batch_workspace_bytes ||
      !options.max_batch_projection_bytes || schedule.groups.size() > UINT32_MAX)
    return;
  for (const auto& tile : schedule.tiles)
    if (!tile.program->integral_batch) return;
  auto candidate = plan;
  // Fuse only a complete window for which every source can use the same
  // two-chunk publisher. Keep the general tiled scheduler for everything else.
  candidate.paired_radial_cache =
      options.prefer_fresh_direction_batches && options.radial_tile == 64 &&
      std::all_of(schedule.tiles.begin(), schedule.tiles.end(),
                  [](const Tile& tile) {
                    return tile.program->signature.radial == "full_range" && tile.omega == 0 &&
                           std::ranges::all_of(tile.program->signature.angular,
                                               [](auto order) { return order <= 1; });
                  }) &&
      std::all_of(schedule.groups.begin(), schedule.groups.end(),
                  [](const Group& group) { return group.radials <= 128; });
  std::size_t records{}, raw{}, inputs{}, reductions{}, projected{}, entries{}, count{},
      maximum_projected{};
  for (std::size_t index = 0; index < schedule.groups.size(); ++index) {
    const auto& group = schedule.groups[index];
    auto& device = schedule.device_groups[index];
    device.resident_offset = group.resident_offset;
    device.projected_offset = projected;
    device.source = group.resident_source == index;
    if (!multiply(device.quartets, 41, count) || !add(projected, count) || !add(entries, 1)) return;
    maximum_projected = std::max(maximum_projected, count);
    for (unsigned incidence = 0; incidence < fock_incidence_count(device.kernel); ++incidence) {
      const auto& pair = fock_pairs[incidence];
      if (!multiply(device.shells[pair[0]].ao_count, device.shells[pair[1]].ao_count, count) ||
          !multiply(count, shape.spins, count) || !add(entries, count))
        return;
    }
    for (unsigned center = 0; center < 4; ++center) {
      bool first = true;
      for (unsigned previous = 0; previous < center; ++previous)
        first = first && device.atoms[previous] != device.atoms[center];
      if (first && !add(entries, 3)) return;
    }
    if (!device.source) continue;
    device.records_offset = records;
    const auto chunks = (group.radials - 1) / options.radial_tile + 1;
    const auto tiles = schedule.closure[group.closure].size();
    if (!multiply(group.radials, 5, count) || !add(records, count) ||
        !multiply(candidate.paired_radial_cache ? 1 : chunks, tiles, count) || !add(inputs, count))
      return;
    if (!candidate.paired_radial_cache &&
        (!multiply(device.components, 25, count) || !multiply(count, chunks, count) ||
         !add(raw, count) || !add(reductions, tiles)))
      return;
  }
  const auto projection_values =
      append_batch_arena(candidate, plan, shape, options, records, inputs, reductions, entries, raw,
                         projected, maximum_projected);
  if (!projection_values) return;
  // Projection and publication reduction consume one ordered group interval at
  // a time. Retaining a full public quartet tensor must not be a prerequisite
  // for batching the much smaller immutable integral source.
  for (std::size_t first = 0; first < schedule.groups.size();) {
    const auto offset = schedule.device_groups[first].projected_offset;
    auto end = first;
    std::size_t used{};
    while (end < schedule.groups.size()) {
      const auto values = schedule.device_groups[end].quartets * 41;
      if (values > projection_values - used) break;
      used += values;
      ++end;
    }
    if (metadata == WindowMetadata::complete)
      schedule.projection_runs.push_back({first, end - first, offset});
    ++candidate.projection_run_count;
    first = end;
  }
  schedule.batch_count = inputs;
  schedule.batch_reduction_count = reductions;
  schedule.reduction_offset_count = 2 + plan.panels + 3 * shape.atoms;
  schedule.reduction_entry_count = entries;
  // Certified replay rebuilds each window under the same layout. Admission
  // only needs the extents; it never uploads these incidence lists.
  if (metadata == WindowMetadata::sizes_only) {
    plan = candidate;
    return;
  }
  struct TileCursor {
    std::size_t batches{}, reductions{};
  };
  std::vector<TileCursor> cursors(schedule.tiles.size());
  for (const auto index : sources) {
    const auto& group = schedule.groups[index];
    const auto chunks =
        candidate.paired_radial_cache ? 1 : (group.radials - 1) / options.radial_tile + 1;
    for (const auto tile : schedule.closure[group.closure]) {
      cursors[tile].batches += chunks;
      ++cursors[tile].reductions;
    }
  }
  std::size_t first{}, first_reduction{};
  for (std::size_t tile = 0; tile < cursors.size(); ++tile) {
    auto& cursor = cursors[tile];
    const auto end = first + cursor.batches;
    for (auto begin = first; begin < end; begin += 65535)
      schedule.batch_runs.push_back({tile, begin, std::min<std::size_t>(65535, end - begin)});
    cursor.batches = first;
    first = end;
    const auto next_reduction = first_reduction + cursor.reductions;
    cursor.reductions = first_reduction;
    first_reduction = next_reduction;
  }
  schedule.batches.resize(inputs);
  schedule.batch_reductions.resize(reductions);
  raw = 0;
  for (const auto index : sources) {
    const auto& group = schedule.groups[index];
    const auto& device = schedule.device_groups[index];
    for (const auto tile : schedule.closure[group.closure]) {
      auto& cursor = cursors[tile];
      if (candidate.paired_radial_cache) {
        schedule.batches[cursor.batches++] = {index, tile, 0, group.radials, device.records_offset,
                                              0};
        continue;
      }
      const auto begin_batch = cursor.batches;
      for (std::size_t begin = 0; begin < group.radials; begin += options.radial_tile) {
        schedule.batches[cursor.batches++] = {index,
                                              tile,
                                              begin,
                                              std::min(options.radial_tile, group.radials - begin),
                                              device.records_offset + 5 * begin,
                                              raw};
        raw += schedule.tiles[tile].device.count * 25;
      }
      schedule.batch_reductions[cursor.reductions++] = {index, tile, begin_batch,
                                                        cursor.batches - begin_batch};
    }
  }
  build_reduction_lists(shape, shells, kernels, selection, entries, schedule);
  plan = candidate;
}

void retain_window_sources(Schedule& schedule, const CudaWb97mvJkOptions& options) {
  if (!options.max_retained_window_source_bytes) return;
  auto& plan = schedule.plan;
  const auto reserve = [](Layout& tail, const Schedule& window, Layout& placement) {
    const auto& scratch = window.plan;
    // Deferred quotes keep the padded tile extent up to the next arena block.
    return append(tail, window.window_group_count, sizeof(DeviceGroup), placement.groups) &&
           append(tail, scratch.shells - scratch.tiles, 1, placement.tiles) &&
           append(tail, scratch.batch_inputs - scratch.batch_records, 1, placement.batch_records) &&
           append(tail, window.batch_count, sizeof(aot::FactorizedIntegralBatch),
                  placement.batch_inputs) &&
           append(tail, window.batch_reduction_count, sizeof(BatchReduction),
                  placement.batch_reductions) &&
           append(tail, window.reduction_offset_count, sizeof(std::size_t),
                  placement.reduction_offsets) &&
           append(tail, window.reduction_entry_count, sizeof(ReductionEntry),
                  placement.reduction_entries);
  };
  // Source metadata and compact primitive records are independent of the
  // direction. Admit the complete read-only tail before changing any binding;
  // raw jets, projected quartets and reductions still reuse a single window.
  auto candidate = plan;
  for (const auto& window : schedule.windows) {
    auto placement = window.plan;
    if (!reserve(candidate, window, placement) || candidate.bytes > options.max_workspace_bytes ||
        candidate.bytes - plan.bytes >
            std::min(options.max_retained_window_source_bytes,
                     options.max_batch_workspace_bytes - plan.batch_bytes))
      return;
  }
  const auto retained = candidate.bytes - plan.bytes;
  for (auto& window : schedule.windows) {
    auto placement = window.plan;
    (void)reserve(plan, window, placement);
    window.plan = placement;
  }
  plan.retained_window_source_bytes = retained;
}

// Count the Cartesian components of unordered pairs of unordered shell pairs.
// If jets alone exceed their lease, the ordered plan can only stream.
bool ordered_residency_exceeds(std::span<const Shell> shells, std::size_t kernels,
                               std::size_t bytes) {
  std::size_t pair_sum{}, pair_squares{}, sum{}, squares{}, fourth{};
  for (const auto& shell : shells) {
    const std::size_t cart = cartesian_count(shell.angular);
    if (!add(sum, cart) || !add(squares, cart * cart) || !add(fourth, cart * cart * cart * cart))
      return false;
  }
  if (!multiply(sum, sum, pair_sum) || !add(pair_sum, squares) ||
      !multiply(squares, squares, pair_squares) || !add(pair_squares, fourth))
    return false;
  pair_sum /= 2;
  pair_squares /= 2;
  std::size_t components{};
  if (!multiply(pair_sum, pair_sum, components) || !add(components, pair_squares)) return false;
  return components / 2 > bytes / (kernels * 25 * sizeof(double));
}

bool append_ordered_arena(Layout& plan, const CudaWb97mvJkShape& shape,
                          const CudaWb97mvJkOptions& options, std::size_t groups, std::size_t tiles,
                          std::size_t shells) {
  plan.candidate_count = 1;
  std::size_t count{};
  return multiply(plan.panels, 2, count) && add(plan.candidate_count, count) &&
         multiply(shape.atoms, 6, count) && add(plan.candidate_count, count) &&
         append(plan, groups, sizeof(DeviceGroup), plan.groups) &&
         append(plan, tiles, sizeof(DeviceTile), plan.tiles) &&
         append(plan, shells, sizeof(Shell), plan.shells) &&
         append(plan, options.radial_tile * 17, sizeof(double), plan.records) &&
         append(plan, 16 * 25, sizeof(double), plan.raw) &&
         append(plan, plan.max_components * 25, sizeof(double), plan.cache) &&
         append(plan, plan.max_quartets * 41, sizeof(double), plan.projected) &&
         append(plan, plan.candidate_count, sizeof(double), plan.candidates) &&
         append(plan, 2, sizeof(int), plan.status) && plan.bytes <= options.max_workspace_bytes;
}

cudaError_t ordered_schedule(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                             const CudaWb97mvJkOptions& options, Schedule& result,
                             WindowSelection selection = {},
                             WindowMetadata metadata = WindowMetadata::complete,
                             bool* deferred_streaming = nullptr) {
  auto& plan = result.plan;
  if (options.part == CudaWb97mvJkPart::full_hybrid
          ? !(options.full_exchange_fraction > 0 && options.full_exchange_fraction <= 1)
          : options.full_exchange_fraction != 0)
    return cudaErrorInvalidValue;
  const auto range = options.range_exchange;
  if (range &&
      ((options.part != CudaWb97mvJkPart::exact && options.part != CudaWb97mvJkPart::correction) ||
       !(range->short_fraction >= 0 && range->short_fraction <= 1) ||
       !(range->long_minus_short >= -1 && range->long_minus_short <= 1) ||
       !std::isfinite(range->omega) || range->omega <= 0))
    return cudaErrorInvalidValue;
  if (!shape.atoms || !shape.primitives || !shape.nao || shells.empty() ||
      (shape.spins != 1 && shape.spins != 2) || !options.radial_tile || options.radial_tile > 64 ||
      shape.atoms > static_cast<std::size_t>(std::numeric_limits<long long>::max()) / 3 ||
      !std::isfinite(options.symmetry_absolute_tolerance) ||
      options.symmetry_absolute_tolerance < 0 ||
      !std::isfinite(options.symmetry_relative_tolerance) ||
      options.symmetry_relative_tolerance < 0 || !multiply(shape.nao, shape.nao, plan.matrix) ||
      !multiply(plan.matrix, shape.spins, plan.panels) ||
      !multiply(shape.atoms, 3, plan.basis_elements))
    return cudaErrorInvalidValue;
  std::size_t count{};
  if (!multiply(shape.primitives, 2, count) || !add(plan.basis_elements, count) ||
      !multiply(shape.nao, 16, count) || !add(plan.basis_elements, count) ||
      plan.basis_elements > SIZE_MAX / sizeof(double))
    return cudaErrorInvalidValue;
  std::size_t primitive_begin{}, ao_begin{}, max_primitives{};
  for (const auto& shell : shells) {
    if (shell.atom >= shape.atoms || shell.angular >= angular_count || !shell.primitive_count ||
        shell.primitive_begin != primitive_begin || shell.ao_begin != ao_begin ||
        (shell.ao_count != cartesian_count(shell.angular) &&
         shell.ao_count != 2 * shell.angular + 1) ||
        !add(primitive_begin, shell.primitive_count) || !add(ao_begin, shell.ao_count) ||
        primitive_begin > shape.primitives || ao_begin > shape.nao)
      return cudaErrorInvalidValue;
    max_primitives = std::max(max_primitives, shell.primitive_count);
  }
  if (primitive_begin != shape.primitives || ao_begin != shape.nao) return cudaErrorInvalidValue;
  result.refusal = "ordered group bound";
  std::vector<maps::Kernel> kernels;
  switch (options.part) {
    case CudaWb97mvJkPart::exact:
      kernels = range ? std::vector{range->short_fraction ? maps::Kernel::k_full_hybrid
                                                          : maps::Kernel::k_coulomb,
                                    maps::Kernel::k_range_hybrid}
                      : std::vector{maps::Kernel::k_primary, maps::Kernel::k_correction};
      break;
    case CudaWb97mvJkPart::primary:
      kernels = {maps::Kernel::k_primary};
      break;
    case CudaWb97mvJkPart::correction:
      kernels = {range ? maps::Kernel::k_range_hybrid : maps::Kernel::k_correction};
      break;
    case CudaWb97mvJkPart::coulomb:
      kernels = {maps::Kernel::k_coulomb};
      break;
    case CudaWb97mvJkPart::short_range:
      kernels = {maps::Kernel::k_short};
      break;
    case CudaWb97mvJkPart::long_range:
      kernels = {maps::Kernel::k_long};
      break;
    case CudaWb97mvJkPart::full_hybrid:
      kernels = {maps::Kernel::k_full_hybrid};
      break;
    default:
      return cudaErrorInvalidValue;
  }
  result.topology_validated = true;
  count = kernels.size();
  if (selection.ordered.empty()) {
    for (unsigned slot = 0; slot < 4; ++slot)
      if (!multiply(count, shells.size(), count)) return cudaErrorInvalidValue;
  } else if (!multiply(count, selection.ordered.size(), count)) {
    return cudaErrorInvalidValue;
  }
  if (count > options.max_groups) return cudaErrorInvalidValue;
  // The group slab alone can prove that even the minimum ordered arena
  // cannot fit. Still run the ordered checks in their original order: work
  // limits and missing AOT closure can preempt the arena refusal.
  const bool group_slab_exceeds = count > options.max_workspace_bytes / sizeof(DeviceGroup);
  // For a large census, delay allocating a valid streaming fallback if
  // canonical tiling may replace it. Small owners avoid a second traversal.
  constexpr std::size_t defer_threshold = 100'000;
  const bool defer =
      deferred_streaming && count >= defer_threshold &&
      ordered_residency_exceeds(shells, kernels.size(), options.max_resident_integral_bytes);
  const bool measure_only = group_slab_exceeds || defer;
  if (!measure_only) {
    result.groups.reserve(count);
    result.device_groups.reserve(count);
  }
  // Complete ordered closure, not symmetry reconstruction. Retain all
  // component/omega checks when binding a bucket to the current window.
  const auto quartets = count / kernels.size();
  std::size_t max_radials{};
  const bool bounded_radials = multiply(max_primitives, max_primitives, max_radials) &&
                               multiply(max_radials, max_radials, max_radials);
  const auto radial_shift = std::countr_zero(options.radial_tile);
  const bool power_of_two_tile = std::has_single_bit(options.radial_tile);
  const bool measure_residency = !measure_only && options.max_resident_integral_bytes;
  std::vector<std::size_t> source_indices(measure_residency ? selection.sources : 0);
  std::vector<std::size_t> sources;
  if (measure_residency && selection.sources) sources.reserve(selection.sources * kernels.size());
  std::size_t resident_fields{};
  Layout resident_work;
  bool representable = true;
  for (std::size_t index = 0; index < quartets; ++index)
    for (const auto kernel : kernels) {
      const auto indices = quartet_at(index, shells.size(), selection);
      Group group{1, 0};
      DeviceGroup device{
          {shells[indices[0]], shells[indices[1]], shells[indices[2]], shells[indices[3]]},
          {},
          1,
          1,
          kernel};
      device.exchange_fraction = options.full_exchange_fraction;
      if (range)
        device.exchange_fraction = kernel == maps::Kernel::k_range_hybrid ? range->long_minus_short
                                                                          : range->short_fraction;
      const auto selected = static_cast<std::size_t>(kernel);
      const double omega =
          kernel == maps::Kernel::k_range_hybrid ? range->omega : maps::omega[selected];
      auto key = selected;
      for (unsigned slot = 0; slot < 4; ++slot) {
        const auto& shell = device.shells[slot];
        device.atoms[slot] = shell.atom;
        key = key * angular_count + shell.angular;
        if (!bounded_radials && group.radials > SIZE_MAX / shell.primitive_count)
          return cudaErrorInvalidValue;
        group.radials *= shell.primitive_count;
        // Validated through-f shell widths are at most ten.
        device.components *= cartesian_count(shell.angular);
        device.quartets *= shell.ao_count;
      }
      group.closure = key;
      auto& closure = result.closure[key];
      if (closure.empty()) {
        if (!visit_eri_closure(key, omega, device.components, [&](const aot::Program& program) {
              Tile tile{&program, {}, omega};
              tile.device.count = program.components.size();
              std::copy(program.components.begin(), program.components.end(),
                        tile.device.components);
              closure.push_back(result.tiles.size());
              result.tiles.push_back(tile);
              return true;
            }))
          return cudaErrorNotSupported;
      }
      const auto chunks = 1 + (power_of_two_tile ? (group.radials - 1) >> radial_shift
                                                 : (group.radials - 1) / options.radial_tile);
      const auto group_reductions = device.quartets * quartet_reduction_bound(device, shape.spins);
      result.refusal = "primitive, projection, or reduction work bound";
      if (!multiply(group.radials, device.components, count) || !add(plan.components, count) ||
          !add(plan.projections, projection_bound(device)) ||
          !add(plan.reductions, group_reductions) ||
          !multiply(device.components * 25, chunks, count) || !add(plan.reductions, count) ||
          !multiply(group.radials, closure.size(), count) || !add(plan.radial_records, count) ||
          (selection.ordered.empty() &&
           plan.components > options.max_primitive_component_evaluations) ||
          plan.projections > options.max_projection_terms ||
          plan.reductions > options.max_reduction_terms)
        return cudaErrorInvalidValue;
      plan.max_components = std::max(plan.max_components, device.components);
      plan.max_quartets = std::max(plan.max_quartets, device.quartets);
      if (measure_only) continue;
      std::array<unsigned, 4> slots{0, 1, 2, 3};
      if (measure_residency) {
        slots = canonical_slots(indices);
        const Quartet canonical{indices[slots[0]], indices[slots[1]], indices[slots[2]],
                                indices[slots[3]]};
        const bool is_source = canonical == indices;
        auto source = index;
        if (!selection.ordered.empty()) {
          // Complete orbits are disjoint, and their canonical row sorts first.
          auto& first = source_indices[selection.ordered[index].source];
          if (is_source) first = index;
          source = first;
        } else if (!is_source) {
          source = 0;
          for (const auto shell : canonical) source = source * shells.size() + shell;
        }
        const auto group_index = result.groups.size();
        group.resident_source = source * kernels.size() + group_index % kernels.size();
        resident_work.reductions += group_reductions;
        if (is_source) {
          sources.push_back(group_index);
          group.resident_offset = resident_fields;
          representable = representable && add(resident_fields, device.components * 25);
          resident_work.components += group.radials * device.components;
          resident_work.radial_records += group.radials * closure.size();
          resident_work.reductions += 25 * device.components * chunks;
        } else {
          group.resident_offset = result.groups[group.resident_source].resident_offset;
        }
      }
      // Cache identity follows the canonical shell and both derivative legs.
      std::size_t stride = 1;
      for (unsigned slot = 4; slot-- > 0;) {
        const auto original = slots[slot];
        device.cache_slots[original] = slot;
        device.cache_strides[original] = stride;
        stride *= cartesian_count(device.shells[original].angular);
      }
      result.groups.push_back(group);
      result.device_groups.push_back(device);
    }
  result.refusal = "minimum ordered arena bound";
  if (!append_ordered_arena(plan, shape, options, quartets * kernels.size(), result.tiles.size(),
                            shells.size()))
    return cudaErrorInvalidValue;
  if (defer) {
    *deferred_streaming = true;
    return cudaSuccess;
  }
  // Optional residency never changes minimum admission or the streaming bound.
  // Jets contain a right-direction HVP, so a basis identity alone is not a key.
  if (!options.max_resident_integral_bytes) return cudaSuccess;
  auto resident_plan = plan;
  if (representable &&
      append(resident_plan, resident_fields, sizeof(double), resident_plan.resident) &&
      append(resident_plan, 3 * shape.atoms, sizeof(double), resident_plan.resident_direction) &&
      resident_plan.bytes <= options.max_workspace_bytes &&
      resident_plan.bytes - plan.bytes <= options.max_resident_integral_bytes) {
    resident_plan.resident_bytes = resident_plan.bytes - plan.bytes;
    resident_plan.components = resident_work.components;
    resident_plan.radial_records = resident_work.radial_records;
    resident_plan.reductions = resident_work.reductions;
    plan = resident_plan;
  } else {
    for (auto& device : result.device_groups) {
      std::size_t stride = 1;
      for (unsigned slot = 4; slot-- > 0;) {
        device.cache_slots[slot] = slot;
        device.cache_strides[slot] = stride;
        stride *= cartesian_count(device.shells[slot].angular);
      }
    }
  }
  if (plan.resident_bytes)
    batch_schedule(shape, options, shells, kernels, selection, sources, result, metadata);
  result.source_groups = plan.resident_bytes ? sources.size() : result.groups.size();
  return cudaSuccess;
}

bool canonical_window_options(const CudaWb97mvJkShape& shape, const CudaWb97mvJkOptions& options,
                              std::size_t panels, CudaWb97mvJkOptions& tile_options) {
  Layout shared;
  shared.candidate_count = 1;
  std::size_t matrix_values{}, vector_values{};
  if (!multiply(panels, 2, matrix_values) || !multiply(shape.atoms, 6, vector_values) ||
      !add(shared.candidate_count, matrix_values) || !add(shared.candidate_count, vector_values) ||
      !append(shared, shared.candidate_count, sizeof(double), shared.candidates) ||
      !append(shared, 2, sizeof(int), shared.status) || shared.bytes >= options.max_workspace_bytes)
    return false;
  tile_options = options;
  tile_options.max_workspace_bytes -= shared.bytes;
  tile_options.max_resident_integral_bytes = tile_options.max_workspace_bytes;
  return true;
}

/** Exact success-only quote for the bounded, full-range dense window. The
 * ordered planner still owns diagnostics, recursive splitting and descriptors.
 * Orbit-invariant counts need only one visit to each canonical source. */
class DenseWindowCensus {
 public:
  DenseWindowCensus(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                    const CudaWb97mvJkOptions& options)
      : shell_count_(shells.size()),
        atom_count_(shape.atoms),
        nao_(shape.nao),
        primitives_(shape.primitives),
        options_(options) {
    if (shells.size() > 64 || shape.atoms > 64 || shape.spins != 1 || options.range_exchange ||
        options.radial_tile != 64 || !options.prefer_fresh_direction_batches ||
        (options.part != CudaWb97mvJkPart::full_hybrid &&
         options.part != CudaWb97mvJkPart::coulomb) ||
        std::ranges::any_of(shells, [](const Shell& shell) {
          return shell.angular > 2 || shell.primitive_count > 16;
        }))
      return;
    pairs_.reserve(shells.size() * shells.size());
    shell_ao_.reserve(shells.size());
    for (const auto& first : shells) {
      shell_ao_.push_back(first.ao_count);
      for (const auto& second : shells) {
        const auto a = first.angular, b = second.angular;
        pairs_.push_back(
            {first.ao_count * second.ao_count, first.primitive_count * second.primitive_count,
             cartesian_count(a) * cartesian_count(b),
             (first.ao_count != cartesian_count(a) ? 3U : 1U) *
                 (second.ao_count != cartesian_count(b) ? 3U : 1U),
             (a << 2) | b, (std::uint64_t{1} << first.atom) | (std::uint64_t{1} << second.atom)});
      }
    }
    const auto kernel = options.part == CudaWb97mvJkPart::coulomb ? maps::Kernel::k_coulomb
                                                                  : maps::Kernel::k_full_hybrid;
    const auto selector = static_cast<unsigned>(kernel);
    for (unsigned key = 0; key < classes_.size(); ++key) {
      auto& entry = classes_[key];
      const unsigned orders[]{key >> 6, (key >> 4) & 3, (key >> 2) & 3, key & 3};
      if (std::ranges::any_of(orders, [](auto order) { return order > 2; })) continue;
      entry.paired = std::ranges::all_of(orders, [](auto order) { return order <= 1; });
      const auto components = cartesian_count(orders[0]) * cartesian_count(orders[1]) *
                              cartesian_count(orders[2]) * cartesian_count(orders[3]);
      const auto& programs = eri_program_index()[selector * angular_closures + key];
      if (programs.empty()) continue;
      entry.mixed = programs.front()->integral_mixed;
      if (visit_eri_closure(selector * angular_closures + key, maps::omega[selector], components,
                            [&](const aot::Program& program) {
                              if (program.integral_mixed != entry.mixed) entry.mixed = nullptr;
                              return program.integral_batch != nullptr;
                            }))
        entry.tiles = programs.size();

      for (const auto& perm : permutations) {
        unsigned ordered{};
        for (const auto slot : perm) ordered = (ordered << 2) | orders[slot];
        entry.orbit[ordered / 64] |= std::uint64_t{1} << (ordered % 64);
      }
    }
  }

  bool quote(std::span<const Quartet> canonical, std::size_t anchor, const CudaWb97mvJkShape& shape,
             Schedule& window) const {
    if (pairs_.empty() || canonical.size() > 4096) return false;
    // At most eight rows per source, with <=16 primitives and <=6 Cartesian
    // components per shell. All unpadded intermediate counts fit in 64 bits.
    std::array<std::uint64_t, 4> used_classes{};
    std::size_t groups{}, tiles{}, cart_values{}, records{}, batch_count{}, batch_chunks{},
        entries{}, frozen_entries{}, active_tasks{}, fold{}, ordered_fold{}, quartet_rows{};
    std::uint64_t atoms{}, common_atoms{UINT64_MAX};
    std::size_t max_radials{};
    Layout plan;
    plan.matrix = plan.panels = nao_ * nao_;
    plan.basis_elements = 3 * atom_count_ + 2 * primitives_ + 16 * nao_;
    const bool exchange = options_.part == CudaWb97mvJkPart::full_hybrid;
    const auto reduction_fields =
        25 +
        2 * fock_incidence_count(exchange ? maps::Kernel::k_full_hybrid : maps::Kernel::k_coulomb);
    const auto right_mask = ~(std::uint64_t{1} << anchor);
    for (const auto& q : canonical) {
      const auto& ab = pairs_[q[0] * shell_count_ + q[1]];
      const auto& cd = pairs_[q[2] * shell_count_ + q[3]];
      const auto& closure = classes_[(ab.angular << 4) | cd.angular];
      if (!closure.tiles) return false;
      for (unsigned word = 0; word < used_classes.size(); ++word)
        used_classes[word] |= closure.orbit[word];
      const auto orbit = orbit_size(q);
      const auto components = ab.cart * cd.cart;
      const auto quartets = ab.ao * cd.ao;
      const auto radials = ab.radials * cd.radials;
      const auto chunks = 1 + (radials - 1) / 64;
      const auto incidences = ab.atoms | cd.atoms;
      const auto rights = std::popcount(incidences & right_mask);
      atoms |= incidences;
      common_atoms &= incidences;
      max_radials = std::max(max_radials, radials);
      plan.max_components = std::max(plan.max_components, components);
      plan.max_quartets = std::max(plan.max_quartets, quartets);
      plan.components += components * radials;
      plan.projections += orbit * quartets * ab.projection * cd.projection;
      quartet_rows += orbit * quartets;
      plan.radial_records += radials * closure.tiles;
      groups += orbit;
      cart_values += components;
      records += radials;
      batch_count += closure.tiles;
      batch_chunks += closure.tiles * chunks;
      fold += components * 25 * chunks;
      ordered_fold += orbit * components * 25 * chunks;
      auto fock = orbit * (ab.ao + cd.ao);
      if (exchange)
        fock +=
            orbit * (shell_ao_[q[0]] + shell_ao_[q[1]]) * (shell_ao_[q[2]] + shell_ao_[q[3]]) / 2;
      const auto incidence_entries = 3 * std::popcount(incidences) * orbit + fock;
      entries += orbit + incidence_entries;
      frozen_entries += rights * incidence_entries;
      active_tasks += rights * components;
    }
    // The fresh unscreened visitor flushes before the first atom changes.
    // Prove the shared anchor before using any counts relative to it.
    if (!(common_atoms & ~right_mask) || groups > options_.max_groups ||
        plan.projections > options_.max_projection_terms ||
        quartet_rows * reduction_fields + ordered_fold > options_.max_reduction_terms)
      return false;
    const auto projected = 41 * quartet_rows;
    plan.reductions = quartet_rows * reduction_fields + fold;
    bool paired = max_radials <= 128;
    aot::IntegralMixedLaunch mixed{};
    bool first = true;
    for (unsigned word = 0; word < used_classes.size(); ++word)
      for (auto live = used_classes[word]; live; live &= live - 1) {
        const auto& entry = classes_[64 * word + std::countr_zero(live)];
        if (!entry.tiles) return false;
        tiles += entry.tiles;
        paired = paired && entry.paired;
        if (first)
          mixed = entry.mixed;
        else if (mixed != entry.mixed)
          mixed = nullptr;
        first = false;
      }
    if (!append_ordered_arena(plan, shape, options_, groups, tiles, shell_count_)) return false;
    const auto previous = plan.bytes;
    if (!append(plan, cart_values * 25, sizeof(double), plan.resident) ||
        !append(plan, 3 * shape.atoms, sizeof(double), plan.resident_direction) ||
        plan.bytes > options_.max_workspace_bytes ||
        plan.bytes - previous > options_.max_resident_integral_bytes)
      return false;
    plan.resident_bytes = plan.bytes - previous;
    auto batch = plan;
    batch.paired_radial_cache = paired;
    const auto inputs = paired ? batch_count : batch_chunks;
    const auto reductions = paired ? 0 : batch_count;
    const auto raw = paired ? 0 : fold;
    const auto projection =
        append_batch_arena(batch, plan, shape, options_, records * 5, inputs, reductions, entries,
                           raw, projected, plan.max_quartets * 41);
    if (!projection) return false;
    batch.projection_run_count = 1;
    if (projection < projected) {
      std::size_t used{};
      for (const auto& row : order_window(canonical, shell_count_)) {
        const auto& q = row.shells;
        const auto width =
            41 * pairs_[q[0] * shell_count_ + q[1]].ao * pairs_[q[2] * shell_count_ + q[3]].ao;
        if (width > projection - used) {
          ++batch.projection_run_count;
          used = 0;
        }
        used += width;
      }
    }
    window.plan = batch;
    window.refusal = "minimum ordered arena bound";
    window.window_group_count = groups;
    window.batch_count = inputs;
    window.batch_reduction_count = reductions;
    window.reduction_offset_count = 2 + plan.panels + 3 * atom_count_;
    window.reduction_entry_count = entries;
    window.compact_census = true;
    window.compact_mixed_launch = mixed;
    window.compact_frozen_entries = frozen_entries;
    window.deferred_active_tasks = active_tasks;
    window.translation_anchor = anchor;
    for (auto live = atoms & right_mask; live; live &= live - 1)
      window.frozen_atoms.push_back(std::countr_zero(live));
    return true;
  }

 private:
  struct Pair {
    std::size_t ao, radials, cart, projection, angular;
    std::uint64_t atoms;
  };
  struct Closure {
    std::array<std::uint64_t, 4> orbit{};
    std::size_t tiles{};
    aot::IntegralMixedLaunch mixed{};
    bool paired{};
  };
  std::size_t shell_count_, atom_count_, nao_, primitives_;
  const CudaWb97mvJkOptions& options_;
  std::vector<std::size_t> shell_ao_;
  std::vector<Pair> pairs_;
  std::array<Closure, angular_closures> classes_{};
};

template <class Visit>
cudaError_t visit_canonical_windows(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                                    const CudaWb97mvJkOptions& tile_options,
                                    std::span<const std::uint64_t> source_words,
                                    const char*& refusal, Visit&& visit,
                                    WindowMetadata metadata = WindowMetadata::complete) {
  std::optional<DenseWindowCensus> census;
  if (metadata == WindowMetadata::deferred) census.emplace(shape, shells, tile_options);
  std::vector<Quartet> pending;
  const auto flush = [&](auto&& self, std::span<const Quartet> canonical) -> cudaError_t {
    if (canonical.empty()) return cudaSuccess;
    Schedule window;
    if (census && census->quote(canonical, shells[canonical.front()[0]].atom, shape, window))
      return visit(std::move(window), canonical);
    auto selected = order_window(canonical, shells.size());
    auto error = ordered_schedule(
        shape, shells, tile_options, window, {selected, canonical.size()},
        metadata == WindowMetadata::deferred ? WindowMetadata::sizes_only : metadata);
    refusal = window.refusal;
    // A tile must reuse each canonical source. Never turn a capacity fallback
    // into eightfold primitive replay or hundreds of thousands of launches.
    if (error == cudaSuccess && (!window.plan.resident_bytes || !window.plan.batch_bytes)) {
      refusal = "canonical tile resident/batch arena admission";
      error = cudaErrorInvalidValue;
    }
    if (error == cudaErrorInvalidValue && canonical.size() > 1) {
      const auto half = canonical.size() / 2;
      // Release a failed expanded window before planning its children.
      window = {};
      std::vector<WindowQuartet>{}.swap(selected);
      error = self(self, canonical.first(half));
      return error == cudaSuccess ? self(self, canonical.subspan(half)) : error;
    }
    if (error != cudaSuccess) return error;
    if (tile_options.prefer_fresh_direction_batches) {
      // All ordered permutations preserve the source's atom incidences.
      // Use a common anchor only when every source in the window has it.
      for (const auto slot : canonical.front()) {
        const auto atom = shells[slot].atom;
        if (std::all_of(canonical.begin(), canonical.end(), [&](const Quartet& source) {
              return std::any_of(source.begin(), source.end(),
                                 [&](std::size_t shell) { return shells[shell].atom == atom; });
            })) {
          window.translation_anchor = atom;
          break;
        }
      }
      // Deduplicate repeated atom incidences before materializing the active
      // list. For sparse IDs, use the sorted list if the bitmap would exceed
      // the scratch for four incidences per source.
      std::array<std::uint64_t, 4> inline_presence{};
      std::vector<std::uint64_t> wide_presence;
      std::span<std::uint64_t> present;
      const auto words = (shape.atoms - 1) / 64 + 1;
      if (words <= inline_presence.size()) {
        present = std::span{inline_presence}.first(words);
      } else if (words <= 4 * canonical.size()) {
        try {
          wide_presence.resize(words);
          present = wide_presence;
        } catch (const std::bad_alloc&) {
          // The sparse list is already covered by the window's source bound.
        }
      }
      for (const auto& source : canonical) {
        const long long atoms[]{static_cast<long long>(shells[source[0]].atom),
                                static_cast<long long>(shells[source[1]].atom),
                                static_cast<long long>(shells[source[2]].atom),
                                static_cast<long long>(shells[source[3]].atom)};
        for (const auto atom : atoms) {
          const auto owner = static_cast<std::size_t>(atom);
          const auto word = owner / 64;
          const auto bit = std::uint64_t{1} << (owner % 64);
          if (owner == window.translation_anchor || (!present.empty() && (present[word] & bit)) ||
              !aot::active_eri_centers(atoms, atom))
            continue;
          if (present.empty())
            window.frozen_atoms.push_back(owner);
          else
            present[word] |= bit;
        }
      }
      if (!present.empty()) {
        for (std::size_t word = 0; word < present.size(); ++word)
          for (auto live = present[word]; live; live &= live - 1)
            window.frozen_atoms.push_back(64 * word + std::countr_zero(live));
      } else {
        std::sort(window.frozen_atoms.begin(), window.frozen_atoms.end());
        window.frozen_atoms.erase(
            std::unique(window.frozen_atoms.begin(), window.frozen_atoms.end()),
            window.frozen_atoms.end());
      }
    }
    window.window_group_count = window.groups.size();
    return visit(std::move(window), canonical);
  };
  // Partition only the certified, dense-only replay. Keep a common first atom
  // for translation recovery, but avoid replaying a window across nearly the
  // entire molecule just because its canonical shell pairs are adjacent.
  constexpr std::size_t max_blocks = 6;
  const auto atom_block = tile_options.frozen_atom_block_size;
  const auto blocks = atom_block && shape.atoms ? 1 + (shape.atoms - 1) / atom_block : 0;
  const bool bucket = blocks > 1 && blocks <= max_blocks && !source_words.empty() &&
                      tile_options.prefer_fresh_direction_batches;
  std::vector<std::vector<Quartet>> buckets(bucket ? blocks * blocks * blocks : 0);
  std::size_t previous_anchor = SIZE_MAX;
  const auto submit = [&](std::vector<Quartet>& sources) {
    const auto error = flush(flush, sources);
    sources.clear();
    return error;
  };
  const auto submit_buckets = [&] {
    for (auto& sources : buckets)
      if (const auto error = submit(sources); error != cudaSuccess) return error;
    return cudaSuccess;
  };
  const auto emit = [&](const Quartet& quartet) {
    if (bucket) {
      const auto anchor = shells[quartet[0]].atom;
      if (anchor != previous_anchor) {
        if (const auto error = submit_buckets(); error != cudaSuccess) return error;
        previous_anchor = anchor;
      }
      std::array<std::size_t, 3> owners{};
      for (unsigned slot = 1; slot < 4; ++slot) {
        const auto owner = shells[quartet[slot]].atom;
        if (owner >= shape.atoms) return cudaErrorInvalidValue;
        owners[slot - 1] = owner / atom_block;
      }
      std::sort(owners.begin(), owners.end());
      auto& sources = buckets[(owners[0] * blocks + owners[1]) * blocks + owners[2]];
      sources.push_back(quartet);
      return sources.size() == tile_options.source_tile ? submit(sources) : cudaSuccess;
    }
    // Keep a shared translation anchor within a window; don't combine
    // different first atoms just to fill the last tile.
    if (tile_options.prefer_fresh_direction_batches && !pending.empty() &&
        shells[pending.front()[0]].atom != shells[quartet[0]].atom) {
      const auto error = flush(flush, pending);
      if (error != cudaSuccess) return error;
      pending.clear();
    }
    pending.push_back(quartet);
    if (pending.size() == tile_options.source_tile) {
      const auto error = flush(flush, pending);
      if (error != cudaSuccess) return error;
      pending.clear();
    }
    return cudaSuccess;
  };
  if (source_words.empty()) {
    for (std::size_t first = 0; first < shells.size(); ++first)
      for (std::size_t second = first; second < shells.size(); ++second)
        for (std::size_t third = first; third < shells.size(); ++third)
          for (std::size_t fourth = third == first ? second : third; fourth < shells.size();
               ++fourth) {
            const auto error = emit({first, second, third, fourth});
            if (error != cudaSuccess) return error;
          }
  } else {
    // Visit only set bits in canonical order. Decode triangular rows once
    // as they advance, rather than deriving shell indices for skipped entries.
    std::vector<std::array<std::size_t, 2>> pairs;
    pairs.reserve(shells.size() * (shells.size() + 1) / 2);
    for (std::size_t first = 0; first < shells.size(); ++first)
      for (std::size_t second = first; second < shells.size(); ++second)
        pairs.push_back({first, second});
    std::size_t row{}, row_begin{}, row_end = pairs.size();
    for (std::size_t word = 0; word < source_words.size(); ++word)
      for (auto live = source_words[word]; live; live &= live - 1) {
        const auto index = 64 * word + std::countr_zero(live);
        while (index >= row_end) {
          row_begin = row_end;
          if (++row == pairs.size()) return cudaErrorInvalidValue;
          row_end += pairs.size() - row;
        }
        const auto& right = pairs[row + index - row_begin];
        const auto error = emit({pairs[row][0], pairs[row][1], right[0], right[1]});
        if (error != cudaSuccess) return error;
      }
  }
  return bucket ? submit_buckets() : flush(flush, pending);
}

template <class Emit>
bool visit_active_atoms(const Schedule& window, const DeviceGroup& group, Emit&& emit) {
  for (unsigned slot = 0; slot < 4; ++slot) {
    const auto atom = group.atoms[slot];
    if (std::find(group.atoms, group.atoms + slot, atom) != group.atoms + slot ||
        !aot::active_eri_centers(group.atoms, atom))
      continue;
    const auto position = std::lower_bound(window.frozen_atoms.begin(), window.frozen_atoms.end(),
                                           static_cast<std::size_t>(atom));
    if (position != window.frozen_atoms.end() && *position == static_cast<std::size_t>(atom) &&
        !emit(position - window.frozen_atoms.begin()))
      return false;
  }
  return true;
}

unsigned mixed_slots(const DeviceGroup& group, std::size_t anchor, unsigned char* slots) {
  unsigned count{};
  for (unsigned slot = 0; slot < 4; ++slot) {
    slots[slot] = 3;  // The anchor has no stored right lane.
    if (static_cast<std::size_t>(group.atoms[slot]) == anchor) continue;
    const auto* previous = std::find(group.atoms, group.atoms + slot, group.atoms[slot]);
    slots[slot] = previous != group.atoms + slot ? slots[previous - group.atoms] : count++;
  }
  return count;
}

// Account for both the device and live host sides of C2's optional segments
// before spending the remaining budget on the generated window.
void reserve_frozen_owners(Layout& plan, const CudaWb97mvJkOptions& options, std::size_t lists,
                           std::size_t build) {
  if (!lists || plan.retained_window_source_bytes) return;
  const auto spare =
      std::min({options.max_frozen_owner_bytes, options.max_workspace_bytes - plan.bytes,
                options.max_batch_workspace_bytes - plan.batch_bytes});
  if (build >= spare) return;
  const auto slot = (spare - build) / 2 / 256 * 256;
  const auto capacity = std::min(slot, (lists + 255) / 256 * 256);
  if (capacity && append(plan, capacity, 1, plan.frozen_owners)) {
    plan.frozen_owner_capacity = capacity;
    plan.frozen_owner_build_bytes = build;
    plan.batch_bytes += capacity;
  }
}

void measure_frozen_mixed(Schedule& window, const CudaWb97mvJkOptions& options,
                          std::span<const Shell> shells, std::span<const Quartet> sources) {
  window.mixed = {};
  window.mixed_storage_bytes = 0;
  if (!options.max_frozen_multi_right_bytes) return;
  if (window.frozen_atoms.empty()) {
    window.mixed.admission = FrozenMixedAdmission::inactive;
    return;
  }
  if (window.translation_anchor == SIZE_MAX) {
    window.mixed.admission = FrozenMixedAdmission::no_anchor;
    return;
  }
  auto launch = window.compact_mixed_launch;
  if (!window.compact_census && !window.tiles.empty()) {
    launch = window.tiles.front().program->integral_mixed;
    if (std::any_of(window.tiles.begin(), window.tiles.end(),
                    [&](const Tile& tile) { return tile.program->integral_mixed != launch; })) {
      window.mixed.admission = FrozenMixedAdmission::incomplete_callback;
      return;
    }
  }
  if (!launch) {
    window.mixed.admission = FrozenMixedAdmission::incomplete_callback;
    return;
  }
  FrozenMixed mixed{launch};
  // The dense producer invalidates the last-direction state before it writes.
  // It can reuse that window's resident jets while C2 projection uses its
  // separate scratch. Keep each source fully contiguous in one of the slots.
  const auto resident_limit =
      (window.plan.resident_direction - window.plan.resident) / sizeof(double);
  std::size_t resident_values{}, tail_values{};
  const auto fits_resident = [&](std::size_t width) {
    return width <= resident_limit - resident_values;
  };
  const auto measure = [&](std::size_t cart, std::size_t radials, unsigned rights) {
    if (!rights) return true;
    const auto fields = aot::mixed_right_fields(rights);
    const auto chunks = (radials - 1) / options.radial_tile + 1;
    std::size_t width{}, primitives{}, lanes{}, fold{};
    return multiply(cart, fields, width) &&
           add(fits_resident(width) ? resident_values : tail_values, width) &&
           multiply(cart, radials, primitives) && multiply(primitives, 3 * rights, lanes) &&
           multiply(width, chunks, fold) && add(mixed.components, cart) && add(mixed.sources, 1) &&
           add(mixed.primitive_components, primitives) && add(mixed.right_lanes, lanes) &&
           add(mixed.chunk_fields, fold);
  };
  bool fits = true;
  if (window.compact_census) {
    // This quote has one full-range kernel, at most 64 atoms, and a shared
    // anchor. Canonical sources are already in the first ordered row order.
    const auto anchor_mask = std::uint64_t{1} << window.translation_anchor;
    for (const auto& q : sources) {
      std::uint64_t atoms{};
      std::size_t cart = 1, radials = 1;
      for (const auto index : q) {
        const auto& shell = shells[index];
        atoms |= std::uint64_t{1} << shell.atom;
        cart *= cartesian_count(shell.angular);
        radials *= shell.primitive_count;
      }
      if (!measure(cart, radials, std::popcount(atoms & ~anchor_mask))) {
        fits = false;
        break;
      }
    }
  } else {
    for (std::size_t index = 0; index < window.groups.size(); ++index) {
      const auto& device = window.device_groups[index];
      if (!device.source) continue;
      unsigned char slots[4];
      if (!measure(device.components, window.groups[index].radials,
                   mixed_slots(device, window.translation_anchor, slots))) {
        fits = false;
        break;
      }
    }
  }
  Layout storage;
  std::size_t descriptors{}, tail_offset{};
  if (!fits || !mixed.sources || mixed.components > UINT32_MAX || mixed.sources > UINT32_MAX ||
      !append(storage, mixed.sources, sizeof(aot::FactorizedMixedSource), descriptors)) {
    window.mixed.admission = FrozenMixedAdmission::extent;
    return;
  }
  auto full = storage;
  if (!append(full, resident_values, sizeof(double), tail_offset) ||
      !append(full, tail_values, sizeof(double), tail_offset) ||
      !append(storage, tail_values, sizeof(double), tail_offset)) {
    window.mixed.admission = FrozenMixedAdmission::extent;
    return;
  }
  if (full.bytes > options.max_frozen_multi_right_bytes) {
    window.mixed.admission = FrozenMixedAdmission::footprint_limit;
    return;
  }
  window.mixed_storage_bytes = storage.bytes;
  mixed.admission = FrozenMixedAdmission::admitted;
  window.mixed = mixed;
}

void place_frozen_mixed(Schedule& window, const Layout& plan) {
  if (!window.mixed.launch) return;
  const auto resident_limit =
      (window.plan.resident_direction - window.plan.resident) / sizeof(double);
  Layout storage;
  std::size_t descriptors{}, tail_offset{};
  (void)append(storage, window.mixed.sources, sizeof(aot::FactorizedMixedSource), descriptors);
  // The descriptor block is aligned by append. Jets that do not fit in the
  // resident slot immediately follow it in the shared tail.
  tail_offset = storage.bytes;
  const auto resident_begin = window.plan.resident / sizeof(double);
  const auto tail_begin = (plan.frozen_mixed + tail_offset) / sizeof(double);
  std::size_t resident_values{}, tail_values{};
  const auto fits_resident = [&](std::size_t width) {
    return width <= resident_limit - resident_values;
  };
  std::uint32_t components{}, source{};
  for (std::size_t index = 0; index < window.groups.size(); ++index) {
    const auto& entry = window.groups[index];
    auto& group = window.device_groups[index];
    if (!group.source) {
      const auto& canonical = window.device_groups[entry.resident_source];
      group.mixed_offset = canonical.mixed_offset;
      for (unsigned slot = 0; slot < 4; ++slot)
        group.mixed_slots[slot] = canonical.mixed_slots[group.cache_slots[slot]];
      continue;
    }
    const auto rights = mixed_slots(group, window.translation_anchor, group.mixed_slots);
    if (!rights) continue;
    const auto width = group.components * aot::mixed_right_fields(rights);
    if (fits_resident(width)) {
      group.mixed_offset = resident_begin + resident_values;
      resident_values += width;
    } else {
      group.mixed_offset = tail_begin + tail_values;
      tail_values += width;
    }
    group.mixed_source = source++;
    components += static_cast<std::uint32_t>(group.components);
    group.mixed_component_end = components;
  }
}

void admit_frozen_multi_right(Schedule& schedule, const CudaWb97mvJkOptions& options,
                              std::size_t owner_lists, std::size_t owner_build) {
  if (!options.max_frozen_multi_right_bytes) return;
  auto candidate = schedule.plan;
  reserve_frozen_owners(candidate, options, owner_lists, owner_build);
  const auto host = candidate.frozen_owner_capacity + candidate.frozen_owner_build_bytes;
  const auto spare = std::min(options.max_workspace_bytes - candidate.bytes,
                              options.max_batch_workspace_bytes - candidate.batch_bytes);
  const auto limit = host < spare ? spare - host : 0;
  std::size_t largest{};
  for (auto& window : schedule.windows) {
    if (window.deferred_sources.empty()) measure_frozen_mixed(window, options, {}, {});
    if (!window.mixed.launch) continue;
    if (window.mixed_storage_bytes <= limit) {
      largest = std::max(largest, window.mixed_storage_bytes);
    } else {
      window.mixed = {};
      window.mixed.admission = FrozenMixedAdmission::arena_lease;
    }
  }
  if (!largest) return;
  candidate.frozen_mixed = candidate.bytes;
  candidate.frozen_mixed_bytes = largest;
  candidate.bytes += largest;
  candidate.batch_bytes += largest;
  schedule.plan = candidate;
  for (auto& window : schedule.windows)
    if (window.deferred_sources.empty()) place_frozen_mixed(window, candidate);
}

std::size_t frozen_bin_count(const Schedule& window) {
  constexpr std::size_t bin_limit = 1ULL << 14;
  const auto runs = window.plan.projection_run_count;
  if (!runs || window.frozen_atoms.size() > bin_limit / runs) return 0;
  return window.frozen_atoms.size() * runs;
}

std::size_t frozen_owner_count(const Schedule& window, const CudaWb97mvJkShape& shape) {
  // Segment owners carry the full flattened Fock or HVP output index.
  return window.plan.panels + 3 * shape.atoms;
}

bool frozen_field_plane_reserved(const Layout& plan) {
  return plan.max_quartets > shared_frozen_quartets;
}

/** Size one reusable window slot, before allocating either copy of the lists.
 * Use the active incidence count and the maximum possible segment count. */
bool frozen_owner_extent(const Schedule& window, const CudaWb97mvJkShape& shape,
                         std::span<const Shell> shells, std::span<const Quartet> canonical,
                         const CudaWb97mvJkOptions& options, std::size_t& list_bound,
                         std::size_t& build_bytes) {
  const auto bins = frozen_bin_count(window);
  const auto owners = frozen_owner_count(window, shape);
  if (!bins || owners > UINT32_MAX) return false;
  const unsigned kernels = options.part == CudaWb97mvJkPart::exact ? 2 : 1;
  const bool range_coulomb =
      kernels == 2 && options.range_exchange && !options.range_exchange->short_fraction;
  const unsigned exchange_kernels =
      options.part == CudaWb97mvJkPart::coulomb ? 0 : kernels - range_coulomb;
  auto entries = window.compact_frozen_entries;
  if (!window.compact_census) {
    for (const auto& q : canonical) {
      const auto& a = shells[q[0]];
      const auto& b = shells[q[1]];
      const auto& c = shells[q[2]];
      const auto& d = shells[q[3]];
      const std::size_t atoms[]{a.atom, b.atom, c.atom, d.atom};
      const unsigned distinct = 1 + (b.atom != a.atom) + (c.atom != a.atom && c.atom != b.atom) +
                                (d.atom != a.atom && d.atom != b.atom && d.atom != c.atom);
      if (distinct == 1) continue;
      const auto active =
          distinct - (std::find(atoms, atoms + 4, window.translation_anchor) != atoms + 4);
      const auto orbit = orbit_size(q);
      // Coulomb incidences keep their combined width under the orbit.
      // Each exchange pairing occurs equally often, or has the same width
      // when the orbit collapses to one member.
      const auto coulomb = orbit * (a.ao_count * b.ao_count + c.ao_count * d.ao_count);
      const auto exchange = orbit * (a.ao_count + b.ao_count) * (c.ao_count + d.ao_count) / 2;
      const auto slots = 3 * distinct * orbit * kernels +
                         shape.spins * (kernels * coulomb + exchange_kernels * exchange);
      if (!add(entries, active * slots)) return false;
    }
  }
  std::size_t segments{};
  if (!multiply(bins, owners, segments)) segments = entries;
  return entries &&
         frozen_jk::list_bytes(entries, std::min(entries, segments), SIZE_MAX, list_bound) &&
         multiply(window.window_group_count, sizeof(FrozenGroupBins), build_bytes) &&
         add(build_bytes, bins * sizeof(FrozenOwnerBin));
}

/** Compile one streamed window's CSR into sparse (atom, projection run) lists.
 * Walking the existing owners twice preserves group/incidence order without
 * sorting expanded references or allocating dense bin-by-owner storage. */
bool build_frozen_owners(const Schedule& window, const CudaWb97mvJkShape& shape,
                         const Layout& arena, FrozenOwners& result) {
  const auto bin_count = frozen_bin_count(window);
  const auto owners = frozen_owner_count(window, shape);
  std::size_t build_bytes{};
  if (!bin_count || owners > UINT32_MAX ||
      !multiply(window.groups.size(), sizeof(FrozenGroupBins), build_bytes) ||
      !add(build_bytes, bin_count * sizeof(FrozenOwnerBin)) ||
      build_bytes > arena.frozen_owner_build_bytes)
    return false;
  FrozenOwners candidate;
  candidate.bins.resize(bin_count);
  std::vector<FrozenGroupBins> groups(window.groups.size());
  const auto runs = window.projection_runs.size();
  constexpr unsigned column_slot[] = {1, 3, 2, 3};
  constexpr unsigned row_slot[] = {0, 2, 0, 1};
  for (std::size_t index = 0; index < runs; ++index) {
    const auto& run = window.projection_runs[index];
    for (auto group_index = run.first; group_index < run.first + run.count; ++group_index) {
      auto& entry = groups[group_index];
      const auto& group = window.device_groups[group_index];
      const auto fields = group.quartets * (12 + frozen_motion_fields(group, shape.spins));
      visit_active_atoms(window, group, [&](auto atom) {
        const auto bin_index = atom * runs + index;
        entry.bins[entry.count++] = static_cast<std::uint32_t>(bin_index);
        auto& span = candidate.bins[bin_index].projection;
        if (!span.end) span.first = group_index;
        span.end = group_index + 1;
        span.projections += projection_bound(group);
        span.reductions += group.quartets * quartet_reduction_bound(group, shape.spins);
        span.fields += fields;
        return true;
      });
      if (!entry.count) continue;
      unsigned slots = 12;
      for (unsigned incidence = 0; incidence < fock_incidence_count(group.kernel); ++incidence) {
        entry.fock_base[incidence] = slots;
        slots += shape.spins * group.shells[row_slot[incidence]].ao_count *
                 group.shells[column_slot[incidence]].ao_count;
      }
      const auto relative = group.projected_offset - run.offset;
      const auto field_offset = frozen_field_plane_reserved(window.plan) ? fields : 0;
      std::uint32_t last{};
      if (field_offset + slots > group.quartets * 41 ||
          !frozen_jk::partial_offset(relative, field_offset, slots - 1, last))
        return false;
      entry.partial_base = last - (slots - 1);
    }
  }
  const auto visit = [&](auto&& emit) {
    for (std::size_t owner = 0; owner < owners; ++owner)
      for (auto index = window.reduction_offsets[owner + 1];
           index < window.reduction_offsets[owner + 2]; ++index) {
        const auto& entry = window.reduction_entries[index];
        const auto& group = groups[entry.group];
        if (group.count && !emit(static_cast<std::uint32_t>(owner), entry, group)) return false;
      }
    return true;
  };
  const auto entry_limit =
      std::min<std::size_t>(UINT32_MAX, arena.frozen_owner_capacity / sizeof(std::uint32_t));
  std::size_t entries{}, segments{}, bytes{};
  if (!visit([&](auto owner, const auto&, const auto& group) {
        for (unsigned i = 0; i < group.count; ++i) {
          if (entries == entry_limit) return false;
          auto& bin = candidate.bins[group.bins[i]];
          if (bin.owner != owner) {
            bin.owner = owner;
            ++segments;
            ++bin.end;
          }
          ++entries;
          ++bin.next_value;
        }
        return true;
      }) ||
      !frozen_jk::list_bytes(entries, segments, arena.frozen_owner_capacity, bytes) || !entries)
    return false;
  candidate.values.resize(entries);
  candidate.segments.resize(segments);
  std::uint32_t value_head{}, segment_head{};
  for (auto& bin : candidate.bins) {
    const auto values = bin.next_value;
    const auto owners = bin.end;
    bin.first_value = bin.next_value = value_head;
    bin.first = bin.end = segment_head;
    bin.owner = UINT32_MAX;
    value_head += values;
    segment_head += owners;
  }
  visit([&](auto owner, const ReductionEntry& entry, const FrozenGroupBins& group) {
    const auto local = owner < window.plan.panels
                           ? group.fock_base[entry.incidence] +
                                 (entry.first * window.device_groups[entry.group]
                                                    .shells[column_slot[entry.incidence]]
                                                    .ao_count +
                                  entry.second) *
                                     shape.spins +
                                 owner / window.plan.matrix
                           : 3 * entry.incidence + entry.first;
    const auto offset = group.partial_base + static_cast<std::uint32_t>(local);
    for (unsigned i = 0; i < group.count; ++i) {
      auto& bin = candidate.bins[group.bins[i]];
      if (bin.owner != owner) {
        bin.owner = owner;
        candidate.segments[bin.end++] = {owner, bin.next_value, bin.next_value};
      }
      candidate.values[bin.next_value++] = offset;
      ++candidate.segments[bin.end - 1].end;
    }
    return true;
  });
  result = std::move(candidate);
  return true;
}

template <class Emit>
bool visit_active_batches(const Schedule& window, Emit&& emit) {
  if (window.batches.size() > UINT32_MAX) return false;
  for (std::size_t index = 0; index < window.batches.size(); ++index) {
    const auto& batch = window.batches[index];
    const auto& group = window.device_groups[batch.group];
    const auto& tile = window.tiles[batch.tile].device;
    unsigned mask = 0;
    for (unsigned slot = 0; slot < 4; ++slot) mask |= group.shells[slot].angular << slot;
    if (!visit_active_atoms(window, group,
                            [&](auto atom) { return emit(atom, index, batch, tile, mask); }))
      return false;
  }
  return true;
}

/** The paired writer visits every component in the disjoint closure once
 * per active atom. Count those entries without constructing the tasks. */
std::size_t replay_task_extent(const Schedule& window, std::size_t capacity) {
  std::size_t tasks{};
  for (const auto& group : window.device_groups) {
    if (!group.source) continue;
    if (!visit_active_atoms(window, group, [&](auto) {
          if (group.components > capacity - tasks) return false;
          tasks += group.components;
          return true;
        }))
      return 0;
  }
  return tasks;
}

/** The radial cache fields have one writer per canonical component. Index
 * only the writers relevant to each frozen atom, sharing the index across
 * its Cartesian axes. Reordering the independent writes cannot reorder a
 * radial fold or the later density contraction. */
void build_active_components(Schedule& window, std::size_t capacity) {
  if (!capacity) return;
  std::vector<ActiveComponentAtom> atoms(window.frozen_atoms.size());
  std::size_t total{};
  if (!visit_active_batches(window,
                            [&](auto atom, auto, const auto& batch, const auto& tile, auto mask) {
                              if (tile.count > capacity - total) return false;
                              auto& span = atoms[atom][std::popcount(mask)];
                              total += tile.count;
                              span.count += tile.count;
                              span.max_radials = std::max(span.max_radials, batch.count);
                              span.evaluations += batch.count * tile.count;
                              span.reduction_terms += (batch.count > 64 ? 50 : 25) * tile.count;
                              return true;
                            }) ||
      !total)
    return;
  std::size_t end{};
  for (auto& atom : atoms) {
    for (auto& span : atom) {
      span.offset = end;
      end += span.count;
    }
  }
  window.active_tasks.resize(total);
  visit_active_batches(
      window, [&](auto atom, auto index, const auto&, const auto& tile, auto mask) {
        auto& span = atoms[atom][std::popcount(mask)];
        for (unsigned component = 0; component < tile.count; ++component)
          window.active_tasks[span.offset++] = {static_cast<std::uint32_t>(index),
                                                (mask << 7) | tile.components[component]};
        return true;
      });
  for (auto& atom : atoms)
    for (auto& span : atom) span.offset -= span.count;
  window.active_atoms = std::move(atoms);
}

void bind_window_tail(Schedule& window, const Layout& plan) {
  window.plan.candidates = plan.candidates;
  window.plan.status = plan.status;
}

constexpr std::array<unsigned, 3> pair_components{1, 3, 9};
constexpr std::array<unsigned, 3> pair_states{1, 4, 10};

std::size_t triangular_prefix(std::size_t row, std::size_t width) {
  return row * (2 * width - row + 1) / 2;
}

/** Enumerate each certificate bit once, in stable pair-class order. The left
 * and right lists are individually sorted by their original shell-pair rank. */
template <class Visit>
bool visit_contracted(const ContractedPlan& plan, std::span<const std::uint64_t> words,
                      unsigned left_class, unsigned right_class, Visit&& visit) {
  const auto& left = plan.classes[left_class].pairs;
  const auto& right = plan.classes[right_class].pairs;
  for (unsigned first = 0; first < left.size(); ++first) {
    const std::size_t left_rank = left[first].rank;
    for (unsigned second = left_class == right_class ? first : 0; second < right.size(); ++second) {
      const std::size_t right_rank = right[second].rank;
      const auto low = std::min(left_rank, right_rank);
      const auto bit = triangular_prefix(low, plan.pairs) + std::max(left_rank, right_rank) - low;
      if (((words[bit / 64] >> (bit % 64)) & 1U) && !visit(ContractedGroup{first, second}))
        return false;
    }
  }
  return true;
}

/** Derivative-only contraction needs no expanded eightfold group inventory.
 * Charge prepared pair jets and a reusable, bounded source/owner-fold window. */
bool admit_contracted(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                      const CudaWb97mvJkOptions& options, std::size_t panels, std::size_t pairs,
                      std::size_t retained, std::vector<std::uint64_t>& words, Schedule& result) {
  if (!options.contract_frozen_coulomb || options.part != CudaWb97mvJkPart::coulomb ||
      options.full_exchange_fraction != 0 || words.empty() || !shape.atoms || !shape.nao ||
      options.symmetry_absolute_tolerance < 0 ||
      !std::isfinite(options.symmetry_absolute_tolerance) ||
      options.symmetry_relative_tolerance < 0 ||
      !std::isfinite(options.symmetry_relative_tolerance) || pairs > UINT32_MAX ||
      panels > UINT32_MAX || shape.atoms > UINT32_MAX / std::max(pairs, shape.atoms))
    return false;
  std::size_t ao{}, primitive{};
  for (const auto& shell : shells) {
    if (shell.angular > 1 || shell.atom >= shape.atoms || shell.primitive_count != 3 ||
        shell.primitive_begin != primitive || shell.ao_begin != ao ||
        shell.ao_count != cartesian_count(shell.angular))
      return false;
    ao += shell.ao_count;
    primitive += shell.primitive_count;
  }
  if (ao != shape.nao || primitive != shape.primitives) return false;
  Schedule candidate;
  auto& contracted_plan = candidate.contracted;
  auto& layout = candidate.plan;
  contracted_plan.pairs = pairs;
  for (unsigned first = 0, rank = 0; first < shells.size(); ++first)
    for (unsigned second = first; second < shells.size(); ++second, ++rank) {
      const auto left = shells[first].angular, right = shells[second].angular;
      const auto pair =
          left <= right ? ContractedPair{first, second, rank} : ContractedPair{second, first, rank};
      contracted_plan.classes[left + right].pairs.push_back(pair);
    }
  std::size_t visited{}, window_count{};
  contracted_plan.window = std::min<std::size_t>(32768, retained);
  for (unsigned left = 0; left < 3; ++left)
    for (unsigned right = 0; right <= left; ++right) {
      auto& count = contracted_plan.counts[left][right];
      visit_contracted(contracted_plan, words, left, right, [&](ContractedGroup) {
        ++count;
        return true;
      });
      visited += count;
      if (count) window_count += (count - 1) / contracted_plan.window + 1;
      const auto components = pair_components[left] * pair_components[right];
      // Charge primitive Cartesian-equivalent work; the generated kernel
      // shares that work in Hermite space. Each relative derivative has at
      // most two atom incidences (four per second-derivative field).
      std::size_t term{};
      if (!multiply(count, 81, term) || !add(layout.radial_records, term) ||
          !multiply(term, components, term) || !add(layout.components, term) ||
          !multiply(count, components, term) || !add(layout.projections, term) ||
          !multiply(count, 324 + 18 * (pair_components[left] + pair_components[right]), term) ||
          !add(layout.reductions, term))
        return false;
    }
  if (visited != retained || layout.components > options.max_primitive_component_evaluations ||
      layout.projections > options.max_projection_terms ||
      layout.reductions > options.max_reduction_terms)
    return false;
  layout.matrix = layout.panels = panels;
  layout.basis_elements = 3 * shape.atoms + 2 * primitive + 16 * ao;
  if (!append(layout, shells.size(), sizeof(Shell), layout.shells) ||
      !append(layout, 2, sizeof(int), layout.status))
    return false;
  std::size_t largest{};
  for (unsigned degree = 0; degree < 3; ++degree) {
    auto& entry = contracted_plan.classes[degree];
    const auto count = entry.pairs.size();
    if (!count) continue;
    largest = std::max(largest, count);
    if (!append(layout, count, sizeof(ContractedPair), entry.metadata) ||
        !append(layout, count, 9 * 6 * sizeof(double), entry.geometry) ||
        !append(layout, count, 9 * 13 * pair_states[degree] * sizeof(double), entry.weighted) ||
        !append(layout, count,
                9 * 4 * pair_states[degree] * pair_components[degree] * sizeof(double),
                entry.unweighted))
      return false;
  }
  const auto window = contracted_plan.window;
  if (!append(layout, largest, 27 * sizeof(double), contracted_plan.raw) ||
      !append(layout, window, sizeof(ContractedGroup), contracted_plan.groups) ||
      !append(layout, window,
              (contracted::hessian_fields + 18 * pair_components.back()) * sizeof(double),
              contracted_plan.local) ||
      !append(layout, 16 * window, sizeof(unsigned), contracted_plan.keys) ||
      !append(layout, 16 * window + 1, sizeof(unsigned), contracted_plan.starts) ||
      !append(layout, 16 * window, sizeof(unsigned), contracted_plan.incidences) ||
      layout.bytes > options.max_workspace_bytes)
    return false;
  layout.batch_bytes = layout.bytes;
  candidate.replay_windows = window_count;
  candidate.source_groups = retained;
  candidate.replay_source_words = std::move(words);
  result = std::move(candidate);
  return true;
}

cudaError_t canonical_schedule(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                               const CudaWb97mvJkOptions& options, std::size_t ordered_panels,
                               Schedule& result,
                               const integrals::CoulombDerivativeOmissions* certificate = nullptr) {
  CudaWb97mvJkOptions tile_options;
  if (!canonical_window_options(shape, options, ordered_panels, tile_options))
    return cudaErrorInvalidValue;
  result.refusal = "canonical source group bound";
  std::size_t pairs{}, sources{};
  if (!multiply(shells.size(), shells.size() + 1, pairs)) return cudaErrorInvalidValue;
  pairs /= 2;
  if (!multiply(pairs, pairs + 1, sources)) return cudaErrorInvalidValue;
  sources /= 2;
  const auto kernels = options.part == CudaWb97mvJkPart::exact ? 2 : 1;
  const auto omitted = certificate ? certificate->size() : 0;
  if (!multiply(sources, kernels, sources) || omitted >= sources) return cudaErrorInvalidValue;
  const auto retained = sources - omitted;
  const bool replay = retained > options.max_source_groups;
  const bool directional_replay =
      options.replay_unscreened_sources && !options.prefer_fresh_direction_batches;
  if (replay && (omitted ? retained > options.max_frozen_replay_candidates : !directional_replay)) {
    result.admission_failure = CudaWb97mvJkAdmissionFailure::canonical_source_limit;
    return cudaErrorInvalidValue;
  }
  // Even an all-s single-primitive source evaluates one component per group.
  // Fail before enumerating a surface that already exceeds the work budget.
  if (!omitted && retained > options.max_primitive_component_evaluations) {
    result.refusal = "aggregate canonical primitive work bound";
    return cudaErrorInvalidValue;
  }
  std::vector<std::uint64_t> source_words;
  if (omitted) {
    const auto count = sources / 64 + (sources % 64 != 0);
    const auto limit = replay ? options.max_frozen_replay_candidates : options.max_source_groups;
    if (kernels != 1 || count > limit / 32 + (limit % 32 != 0)) {
      result.admission_failure = CudaWb97mvJkAdmissionFailure::canonical_source_limit;
      result.refusal = "canonical source bitmap bound";
      return cudaErrorInvalidValue;
    }
    const auto tail = sources % 64;
    const auto last_mask = tail ? (std::uint64_t{1} << tail) - 1 : UINT64_MAX;
    if (!certificate->omitted_rank_words.empty()) {
      const auto& excluded = certificate->omitted_rank_words;
      if (!certificate->sources.empty() || certificate->rank_count != sources ||
          excluded.size() != count || (excluded.back() & ~last_mask))
        return cudaErrorInvalidValue;
      source_words.resize(count);
      std::size_t marked{};
      for (std::size_t word = 0; word < count; ++word) {
        marked += std::popcount(excluded[word]);
        source_words[word] = ~excluded[word];
      }
      if (marked != omitted) return cudaErrorInvalidValue;
      source_words.back() &= last_mask;
    } else {
      source_words.assign(count, UINT64_MAX);
      source_words.back() = last_mask;
      for (const auto& quartet : certificate->sources) {
        if (quartet[0] > quartet[1] || quartet[2] > quartet[3] || quartet[1] >= shells.size() ||
            quartet[3] >= shells.size())
          return cudaErrorInvalidValue;
        const auto first = triangular_prefix(quartet[0], shells.size()) + quartet[1] - quartet[0];
        const auto second = triangular_prefix(quartet[2], shells.size()) + quartet[3] - quartet[2];
        if (first > second) return cudaErrorInvalidValue;
        const auto index = triangular_prefix(first, pairs) + second - first;
        source_words[index / 64] &= ~(std::uint64_t{1} << (index % 64));
      }
    }
  }
  if (replay && omitted) {
    try {
      if (admit_contracted(shape, shells, options, ordered_panels, pairs, retained, source_words,
                           result))
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
      // The certified legacy replay does not need contracted pair metadata.
    }
  }
  const bool defer_windows = options.stream_frozen_windows && !certificate && !replay &&
                             options.prefer_fresh_direction_batches;
  auto& plan = result.plan;
  std::size_t frozen_list_bound{}, frozen_build_bound{};
  using Task = aot::FactorizedActiveComponent;
  constexpr std::size_t max_task_slot = 4ULL << 20;
  std::vector<std::pair<std::size_t, std::size_t>> geometry_windows;
  const auto error = visit_canonical_windows(
      shape, shells, tile_options, source_words, result.refusal,
      [&](Schedule&& window, std::span<const Quartet> canonical) {
        if (!result.ordered_groups) {
          plan.matrix = window.plan.matrix;
          plan.panels = window.plan.panels;
          plan.basis_elements = window.plan.basis_elements;
          plan.candidate_count = window.plan.candidate_count;
          plan.shells = window.plan.shells;
        }
        result.refusal = "aggregate canonical primitive, projection, or reduction work bound";
        if (!add(plan.components, window.plan.components) ||
            !add(plan.projections, window.plan.projections) ||
            !add(plan.reductions, window.plan.reductions) ||
            !add(plan.radial_records, window.plan.radial_records) ||
            !add(result.ordered_groups, window.window_group_count) ||
            plan.components > options.max_primitive_component_evaluations ||
            plan.projections > options.max_projection_terms ||
            plan.reductions > options.max_reduction_terms)
          return cudaErrorInvalidValue;
        plan.bytes = std::max(plan.bytes, window.plan.bytes);
        plan.batch_bytes = std::max(plan.batch_bytes, window.plan.batch_bytes);
        if (options.prefer_fresh_direction_batches && options.max_frozen_owner_bytes) {
          std::size_t lists{}, build{};
          if (frozen_owner_extent(window, shape, shells, canonical, options, lists, build)) {
            frozen_list_bound = std::max(frozen_list_bound, lists);
            frozen_build_bound = std::max(frozen_build_bound, build);
          }
        }
        if (window.plan.paired_radial_cache && window.frozen_atoms.size() >= 2) {
          const auto tasks = replay ? replay_task_extent(window, max_task_slot / sizeof(Task)) : 0;
          geometry_windows.emplace_back(window.plan.window_radials, tasks);
        }
        if (replay) {
          ++result.replay_windows;
        } else {
          if (defer_windows) {
            measure_frozen_mixed(window, options, shells, canonical);
            window.deferred_sources.assign(canonical.begin(), canonical.end());
            if (!window.compact_census && window.plan.paired_radial_cache &&
                window.frozen_atoms.size() >= 2)
              window.deferred_active_tasks =
                  replay_task_extent(window, max_task_slot / sizeof(Task));
            std::vector<Group>{}.swap(window.groups);
            std::vector<DeviceGroup>{}.swap(window.device_groups);
            std::vector<Tile>{}.swap(window.tiles);
            for (auto& closure : window.closure) std::vector<std::size_t>{}.swap(closure);
          }
          result.windows.push_back(std::move(window));
        }
        return cudaSuccess;
      },
      defer_windows ? WindowMetadata::deferred
                    : (replay ? WindowMetadata::sizes_only : WindowMetadata::complete));
  if (error != cudaSuccess) return error;
  if (!result.ordered_groups) return cudaErrorInvalidValue;
  result.refusal = "aggregate tiled arena bound";
  if (!append(plan, plan.candidate_count, sizeof(double), plan.candidates) ||
      !append(plan, 2, sizeof(int), plan.status) || plan.bytes > options.max_workspace_bytes)
    return cudaErrorInvalidValue;
  for (auto& window : result.windows) bind_window_tail(window, plan);
  if (options.prefer_fresh_direction_batches) {
    if (!omitted) retain_window_sources(result, options);
    if (defer_windows && plan.retained_window_source_bytes) {
      // This route uploads all windows at bind. Use its eager metadata.
      auto eager = options;
      eager.stream_frozen_windows = false;
      result = {};
      return canonical_schedule(shape, shells, eager, ordered_panels, result);
    }
    if (!plan.retained_window_source_bytes) {
      if (!certificate)
        admit_frozen_multi_right(result, options, frozen_list_bound, frozen_build_bound);
      // One typed cache can serve all directions of the current window. Only
      // spend spare arena capacity; never split a window to fit this option.
      // Certified large replays use wider windows to amortize projection and
      // upload. Reserve room for a whole window's geometry under the existing
      // batch lease; otherwise those same primitives rebuild their Boys
      // moments for every active axis. Leave the narrow resident tier alone.
      const auto cache_limit =
          replay && shape.nao > 96 ? options.max_batch_workspace_bytes / 2 : std::size_t{32} << 20;
      const auto available = [&] {
        const auto spare = std::min(options.max_workspace_bytes - plan.bytes,
                                    options.max_batch_workspace_bytes - plan.batch_bytes);
        const auto host = plan.frozen_owner_capacity + plan.frozen_owner_build_bytes;
        return host < spare ? spare - host : 0;
      };
      const auto spare = std::min(cache_limit, available());
      auto prepared = plan;
      const auto capacity = spare / 256 * 256 / sizeof(aot::FactorizedPairGeometry);
      if (replay) {
        for (const auto& [count, unused_tasks] : geometry_windows)
          if (count <= capacity) prepared.prepared_count = std::max(prepared.prepared_count, count);
      } else {
        for (const auto& window : result.windows)
          if (!window.mixed.launch && window.plan.paired_radial_cache &&
              window.frozen_atoms.size() >= 2 && window.plan.window_radials <= capacity)
            prepared.prepared_count = std::max(prepared.prepared_count, window.plan.window_radials);
      }
      if (prepared.prepared_count &&
          append(prepared, prepared.prepared_count, sizeof(aot::FactorizedPairGeometry),
                 prepared.prepared_geometry)) {
        prepared.batch_bytes += prepared.bytes - plan.bytes;
        plan = prepared;
      }
      // Both source schedules share one device slot. Replay retains only
      // its extent and regenerates the index with the window metadata.
      if (plan.prepared_count) {
        const auto slack = std::min(max_task_slot, available());
        const auto capacity = slack / 256 * 256 / sizeof(Task);
        std::size_t host_bytes = 24ULL << 20, largest{};
        if (replay)
          for (const auto& [radials, tasks] : geometry_windows)
            if (radials <= plan.prepared_count && tasks <= capacity)
              largest = std::max(largest, tasks);
        for (auto& window : result.windows) {
          const auto tasks = std::exchange(window.deferred_active_tasks, 0);
          if (window.mixed.launch || !window.plan.paired_radial_cache ||
              window.frozen_atoms.size() < 2 || window.plan.window_radials > plan.prepared_count)
            continue;
          if (window.frozen_atoms.size() > host_bytes / sizeof(ActiveComponentAtom)) continue;
          const auto spans = window.frozen_atoms.size() * sizeof(ActiveComponentAtom);
          if (defer_windows) {
            if (!tasks || tasks > std::min((host_bytes - spans) / sizeof(Task), capacity)) continue;
            window.deferred_active_tasks = tasks;
            largest = std::max(largest, tasks);
            host_bytes -= spans + tasks * sizeof(Task);
            continue;
          }
          try {
            build_active_components(window,
                                    std::min((host_bytes - spans) / sizeof(Task), capacity));
          } catch (const std::bad_alloc&) {
            break;
          }
          if (window.active_tasks.empty()) continue;
          largest = std::max(largest, window.active_tasks.size());
          host_bytes -= spans + window.active_tasks.size() * sizeof(Task);
        }
        const auto before = plan.bytes;
        if (largest && append(plan, largest, sizeof(Task), plan.active_components)) {
          plan.active_component_capacity = largest;
          plan.batch_bytes += plan.bytes - before;
        }
      }
    }
  }
  if (!plan.active_component_capacity)
    for (auto& window : result.windows) window.deferred_active_tasks = 0;
  if (!plan.frozen_mixed_bytes)
    reserve_frozen_owners(plan, options, frozen_list_bound, frozen_build_bound);
  if (replay) result.replay_source_words = std::move(source_words);
  result.source_groups = retained;
  return cudaSuccess;
}

cudaError_t schedule(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                     const CudaWb97mvJkOptions& options, Schedule& result,
                     const integrals::CoulombDerivativeOmissions* omissions = nullptr) {
  if (omissions) {
    result.refusal = "screened dense Cartesian source certificate";
    const std::span<const Quartet> omitted = omissions->sources;
    std::size_t panels{};
    if (!options.prefer_fresh_direction_batches || !options.source_tile ||
        !options.max_batch_workspace_bytes || !options.max_batch_projection_bytes ||
        shape.spins != 1 || options.range_exchange ||
        (options.part != CudaWb97mvJkPart::coulomb &&
         options.part != CudaWb97mvJkPart::full_hybrid) ||
        !omissions->size() || !(omissions->bound > 0 && omissions->bound <= omissions->max_bound) ||
        !std::is_sorted(omitted.begin(), omitted.end()) ||
        std::adjacent_find(omitted.begin(), omitted.end()) != omitted.end() ||
        !multiply(shape.nao, shape.nao, panels))
      return cudaErrorInvalidValue;
    return canonical_schedule(shape, shells, options, panels, result, omissions);
  }
  const bool can_tile = options.source_tile && options.max_source_groups &&
                        options.max_batch_workspace_bytes && options.max_batch_projection_bytes;
  bool deferred_streaming{};
  const auto ordered = ordered_schedule(
      shape, shells, options, result, {}, WindowMetadata::complete,
      can_tile && options.max_resident_integral_bytes && shells.size() >= 2 ? &deferred_streaming
                                                                            : nullptr);
  if (!can_tile) return ordered;
  // Paired HVP actions can reuse a resident direction. A dense frozen-column
  // sweep builds each direction once, so retaining unbatched jets does not pay
  // for the per-group launches. Try the same bounded canonical windows that
  // preserve eightfold source sharing when residency does not fit.
  const bool unbatched_fresh = ordered == cudaSuccess && result.plan.resident_bytes &&
                               !result.plan.batch_bytes && options.prefer_fresh_direction_batches;
  if (ordered == cudaSuccess && ((result.plan.resident_bytes && !unbatched_fresh) ||
                                 !options.max_resident_integral_bytes || shells.size() < 2))
    return ordered;
  if (ordered != cudaSuccess && ordered != cudaErrorInvalidValue) return ordered;
  const auto ordered_panels = result.plan.panels;
  if (ordered != cudaSuccess) {
    const auto* ordered_refusal = result.refusal;
    auto tiled_options = options;
    tiled_options.stream_frozen_windows &= result.topology_validated;
    result = {};
    result.refusal = ordered_refusal;
    return canonical_schedule(shape, shells, tiled_options, ordered_panels, result);
  }
  try {
    auto optional_tiling = options;
    // Replanning is an admission fallback, not an optimization for an
    // already admissible ordered action.
    optional_tiling.replay_unscreened_sources = false;
    Schedule tiled;
    if (canonical_schedule(shape, shells, optional_tiling, ordered_panels, tiled) == cudaSuccess &&
        (tiled.plan.components < result.plan.components ||
         (unbatched_fresh && tiled.plan.components == result.plan.components))) {
      result = std::move(tiled);
      return cudaSuccess;
    }
  } catch (const std::bad_alloc&) {
    // Optional metadata must not invalidate the already admitted ordered plan.
  }
  if (deferred_streaming) {
    result = {};
    return ordered_schedule(shape, shells, options, result);
  }
  return cudaSuccess;
}

cudaError_t materialize_frozen_window(const Schedule& quote, std::span<const Shell> shells,
                                      const CudaWb97mvJkShape& shape,
                                      const CudaWb97mvJkOptions& tile_options, const Layout& plan,
                                      Schedule& window) {
  const auto ordered = order_window(quote.deferred_sources, shells.size());
  const auto error = ordered_schedule(shape, shells, tile_options, window,
                                      {ordered, quote.deferred_sources.size()});
  if (error != cudaSuccess) return error;
  bind_window_tail(window, plan);
  if (window.plan != quote.plan || window.groups.size() != quote.window_group_count ||
      window.batch_count != quote.batch_count ||
      window.batch_reduction_count != quote.batch_reduction_count ||
      window.reduction_entry_count != quote.reduction_entry_count)
    return cudaErrorInvalidValue;
  window.translation_anchor = quote.translation_anchor;
  window.frozen_atoms = quote.frozen_atoms;
  window.mixed = quote.mixed;
  place_frozen_mixed(window, plan);
  if (quote.deferred_active_tasks) {
    try {
      build_active_components(window, quote.deferred_active_tasks);
    } catch (const std::bad_alloc&) {
      // Optional index. The complete unindexed tile schedule is available.
    }
  }
  return cudaSuccess;
}

void stage_schedule(Schedule& schedule, void* workspace, const double* basis) {
  auto* base = static_cast<char*>(workspace);
  const auto& plan = schedule.plan;
  schedule.device_tiles.reserve(schedule.tiles.size());
  schedule.inputs.reserve(schedule.batches.size());
  for (const auto& tile : schedule.tiles) schedule.device_tiles.push_back(tile.device);
  for (const auto& batch : schedule.batches) {
    aot::FactorizedIntegralBatch input;
    input.records = reinterpret_cast<double*>(base + plan.batch_records) + batch.record;
    input.count = batch.count;
    const auto& group = schedule.device_groups[batch.group];
    if (plan.paired_radial_cache) {
      input.output = reinterpret_cast<double*>(base + plan.resident) + group.resident_offset;
    } else {
      input.output = reinterpret_cast<double*>(base + plan.batch_raw) + batch.raw;
    }
    input.coordinates = basis;
    std::copy_n(group.atoms, 4, input.atoms);
    schedule.inputs.push_back(input);
  }
}

// The host probe compiles admission and descriptor packing without CUDA launches.
#ifdef GENERATIVEQC_EXACT_JK_HOST_PROBE
}  // namespace
#else
// This is a sticky failure flag, not a lock or publication fence. A relaxed
// device-scope read avoids serializing the projection CTAs on an atomic RMW.
__device__ __forceinline__ bool projection_failed(int* status) {
  return cuda::atomic_ref<int, cuda::thread_scope_device>(*status).load(cuda::memory_order_relaxed);
}

bool disjoint(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) {
  if (!first || !second) return false;
  const auto left = reinterpret_cast<std::uintptr_t>(first),
             right = reinterpret_cast<std::uintptr_t>(second);
  return left <= right ? right - left >= first_bytes : left - right >= second_bytes;
}
cudaError_t device_buffer(const void* pointer, int device) {
  if (!pointer || reinterpret_cast<std::uintptr_t>(pointer) % alignof(double))
    return cudaErrorInvalidValue;
  cudaPointerAttributes attributes{};
  const auto error = cudaPointerGetAttributes(&attributes, pointer);
  if (error != cudaSuccess) return error;
  return attributes.type == cudaMemoryTypeDevice && attributes.device == device
             ? cudaSuccess
             : cudaErrorInvalidValue;
}
cudaError_t drain(cudaError_t error, cudaStream_t stream) {
  const auto completed = cudaStreamSynchronize(stream);
  return error == cudaSuccess ? completed : error;
}
cudaError_t gate(int* status, cudaStream_t stream, bool* same_direction = nullptr) {
  std::array<int, 2> flags{};
  auto error = cudaMemcpyAsync(flags.data(), status, same_direction ? sizeof(flags) : sizeof(int),
                               cudaMemcpyDeviceToHost, stream);
  error = drain(error, stream);
  if (same_direction) *same_direction = flags[1] == 0;
  return error == cudaSuccess && flags[0] ? cudaErrorInvalidValue : error;
}
__global__ void compare_direction(const double* current, const double* saved, std::size_t count,
                                  int* different) {
  for (std::size_t index = threadIdx.x; index < count; index += blockDim.x)
    if (current[index] != saved[index]) atomicExch(different, 1);
}
__global__ void accumulate_failure(const int* status, int* transaction_status) {
  if (*status) atomicOr(transaction_status, 1);
}
__global__ void publish_private_panel(const double* candidate, double* output, std::size_t count,
                                      const int* status) {
  if (*status) return;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    output[index] = candidate[index];
}
__global__ void finite_values(const double* values, std::size_t count, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    if (!isfinite(values[index])) atomicExch(status, 1);
}

__global__ void screen_density_bound(const double* density, std::size_t count, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    if (!(fabs(density[index]) <= integrals::CoulombDerivativeOmissions::max_density_element))
      atomicExch(status, 1);
}
__global__ void frozen_unit(double* direction, std::size_t coordinates, std::size_t column) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < coordinates;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    direction[index] = static_cast<double>(index == column);
}
__global__ void validate_frozen_column(const double* direction, std::size_t coordinates,
                                       const double* delta_density, std::size_t panels,
                                       std::size_t column, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < max(coordinates, panels);
       index += std::size_t(blockDim.x) * gridDim.x)
    if ((index < coordinates && direction[index] != static_cast<double>(index == column)) ||
        (index < panels && delta_density[index] != 0.0))
      atomicExch(status, 1);
}
__global__ void symmetric(const double* values, std::size_t nao, std::size_t spins, double absolute,
                          double relative, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < spins * nao * nao;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto within = index % (nao * nao), spin = index / (nao * nao);
    const auto value = values[index],
               other = values[spin * nao * nao + (within % nao) * nao + within / nao];
    if (!isfinite(value) || !isfinite(other) ||
        fabs(value - other) > absolute + relative * fmax(fabs(value), fabs(other)))
      atomicExch(status, 1);
  }
}
__global__ void validate_basis(CudaWb97mvJkShape shape, const Shell* shells, std::size_t count,
                               const double* basis, int* status) {
  const auto* primitives = basis + 3 * shape.atoms;
  const auto* aos = primitives + 2 * shape.primitives;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < max(count, shape.primitives);
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    if (index < shape.primitives && !(primitives[2 * index] > 0)) atomicExch(status, 1);
    if (index >= count) continue;
    const auto shell = shells[index];
    for (std::size_t orbital = 0; orbital < shell.ao_count; ++orbital) {
      const auto* record = aos + 16 * (shell.ao_begin + orbital);
      const auto terms =
          shell.angular > 1 && shell.ao_count != cartesian_count(shell.angular) ? 3 : 1;
      if (record[0] != shell.atom || record[1] != shell.primitive_begin ||
          record[2] != shell.primitive_count || record[3] < 1 || record[3] > terms ||
          floor(record[3]) != record[3]) {
        atomicExch(status, 1);
        continue;
      }
      for (unsigned term = 0; term < static_cast<unsigned>(record[3]); ++term) {
        double degree{};
        for (unsigned axis = 0; axis < 3; ++axis) {
          const auto power = record[4 + 4 * term + axis];
          if (!isfinite(power) || power < 0 || power > 3 || floor(power) != power)
            atomicExch(status, 1);
          degree += power;
        }
        if (degree != shell.angular) atomicExch(status, 1);
      }
    }
  }
}
__device__ const double* packed_ao(CudaWb97mvJkShape shape, const double* basis, std::size_t ao) {
  return basis + 3 * shape.atoms + 2 * shape.primitives + 16 * ao;
}

/** Convert authenticated compact AoBasis records to the generated pair ABI.
 * The weighted jet gets both AO factors through D; the unweighted leg gets
 * the factors at publication. Off-diagonal shell pairs own both AO orders. */
__global__ void pack_contracted_pairs(CudaWb97mvJkShape shape, const Shell* shells,
                                      const ContractedPair* pairs, unsigned count,
                                      const double* basis, const double* density, double* raw,
                                      int* status) {
  for (unsigned index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += blockDim.x * gridDim.x) {
    const auto pair = pairs[index];
    const Shell members[]{shells[pair.first], shells[pair.second]};
    const auto* primitives = basis + 3 * shape.atoms;
    auto* record = raw + 27ULL * index;
    for (unsigned leg = 0; leg < 2; ++leg) {
      const auto shell = members[leg];
      for (unsigned slot = 0; slot < 3; ++slot) {
        const auto primitive = shell.primitive_begin + slot;
        record[3 * leg + slot] = basis[3 * shell.atom + slot];
        record[6 + 3 * leg + slot] = primitives[2 * primitive];
        record[12 + 3 * leg + slot] = primitives[2 * primitive + 1];
      }
      // The generated Cartesian order is s or (x,y,z). The general
      // topology gate checks degree but does not constrain the AO order.
      for (unsigned ao = 0; ao < shell.ao_count; ++ao) {
        const auto* term = packed_ao(shape, basis, shell.ao_begin + ao) + 4;
        for (unsigned axis = 0; axis < 3; ++axis)
          if (term[axis] != (shell.angular == 1 && ao == axis)) atomicExch(status, 1);
      }
    }
    const auto bra = members[0];
    const auto ket = members[1];
    for (unsigned first = 0; first < bra.ao_count; ++first)
      for (unsigned second = 0; second < ket.ao_count; ++second) {
        const auto row = bra.ao_begin + first, column = ket.ao_begin + second;
        auto weight = density[row * shape.nao + column];
        if (pair.first != pair.second) weight += density[column * shape.nao + row];
        record[18 + first * ket.ao_count + second] =
            weight * packed_ao(shape, basis, row)[7] * packed_ao(shape, basis, column)[7];
      }
  }
}

/** A block owns one output tile; stable incidence order gives a reproducible
 * FP64 fold without global atomics or materializing the eightfold orbit. */
template <bool Fock>
__global__ void fold_contracted(CudaWb97mvJkShape shape, const Shell* shells,
                                const ContractedPair* left_pairs, const ContractedPair* right_pairs,
                                const ContractedGroup* groups, const unsigned* keys,
                                const unsigned* offsets, const unsigned* incidences,
                                const double* basis, const double* local, unsigned left_components,
                                unsigned right_components, unsigned shell_pairs, bool same_class,
                                double* output) {
  const unsigned owner = blockIdx.x;
  const unsigned key = keys[owner];
  const auto first_atom = key / (Fock ? shell_pairs : shape.atoms);
  const auto second_atom = key % shape.atoms;
  const auto width = Fock ? max(left_components, right_components) : 3U;
  const auto fields = contracted::hessian_fields + 9 * (left_components + right_components);
  for (unsigned field = threadIdx.x; field < 3 * width; field += blockDim.x) {
    double sum{};
    Shell bra, ket;
    for (auto entry = offsets[owner]; entry < offsets[owner + 1]; ++entry) {
      const auto incidence = incidences[entry];
      const auto group = groups[incidence / 2];
      const auto left = left_pairs[group.left], right = right_pairs[group.right];
      const auto* jet = local + static_cast<std::size_t>(incidence / 2) * fields;
      const std::size_t atoms[]{shells[left.first].atom, shells[left.second].atom,
                                shells[right.first].atom, shells[right.second].atom};
      double derivative{};
      if constexpr (Fock) {
        const auto pair = incidence % 2 ? right : left;
        bra = shells[pair.first];
        ket = shells[pair.second];
        if (field >= 3 * bra.ao_count * ket.ao_count) break;
        const auto component = field / 3 + (incidence % 2 ? left_components : 0);
        for (unsigned slot = 0; slot < 3; ++slot) {
          const auto sign = int(atoms[slot] == first_atom) - int(atoms[3] == first_atom);
          if (sign)
            derivative +=
                sign * jet[contracted::hessian_fields + 9 * component + 3 * slot + field % 3];
        }
      } else {
        for (unsigned lhs = 0; lhs < 3; ++lhs) {
          const auto first_sign = int(atoms[lhs] == first_atom) - int(atoms[3] == first_atom);
          if (!first_sign) continue;
          for (unsigned rhs = 0; rhs < 3; ++rhs) {
            const auto second_sign = int(atoms[rhs] == second_atom) - int(atoms[3] == second_atom);
            if (second_sign) {
              const auto left_coordinate = 3 * lhs + field / 3;
              const auto right_coordinate = 3 * rhs + field % 3;
              const auto row = max(left_coordinate, right_coordinate);
              const auto column = min(left_coordinate, right_coordinate);
              derivative += first_sign * second_sign * jet[row * (row + 1) / 2 + column];
            }
          }
        }
      }
      // Both source orientations coincide on a diagonal canonical pair.
      sum += same_class && group.left == group.right ? 0.5 * derivative : derivative;
    }
    if constexpr (Fock) {
      if (field >= 3 * bra.ao_count * ket.ao_count) continue;
      const auto row = bra.ao_begin + field / 3 / ket.ao_count;
      const auto column = ket.ao_begin + field / 3 % ket.ao_count;
      auto* panel = output + (3 * first_atom + field % 3) * shape.nao * shape.nao;
      const auto value = sum * packed_ao(shape, basis, row)[7] * packed_ao(shape, basis, column)[7];
      panel[row * shape.nao + column] += value;
      if (bra.ao_begin != ket.ao_begin) panel[column * shape.nao + row] += value;
    } else {
      // The resident table is column-major in the nuclear coordinates.
      output[(3 * second_atom + field % 3) * 3 * shape.atoms + 3 * first_atom + field / 3] += sum;
    }
  }
}

__device__ void fill_records(CudaWb97mvJkShape shape, const DeviceGroup* group, const double* basis,
                             std::size_t begin, std::size_t count, double* records, int* status,
                             bool compact = false) {
  if (atomicAdd(status, 0)) return;
  const auto* primitives = basis + 3 * shape.atoms;
  for (std::size_t index = threadIdx.x; index < count; index += blockDim.x) {
    auto radial = begin + index;
    auto* record = records + (compact ? 5 : 17) * index;
    double scale = 1;
    for (unsigned slot = 4; slot-- > 0;) {
      const auto shell = group->shells[slot];
      const auto primitive = shell.primitive_begin + radial % shell.primitive_count;
      radial /= shell.primitive_count;
      record[slot] = primitives[2 * primitive];
      scale *= primitives[2 * primitive + 1];
      if (!compact)
        for (unsigned axis = 0; axis < 3; ++axis)
          record[4 + 3 * slot + axis] = basis[3 * shell.atom + axis];
    }
    if (!isfinite(scale)) {
      atomicExch(status, 1);
      scale = 0;
    }
    record[compact ? 4 : 16] = scale;
  }
}
__global__ void build_records(CudaWb97mvJkShape shape, const DeviceGroup* group,
                              const double* basis, std::size_t begin, std::size_t count,
                              double* records, int* status) {
  fill_records(shape, group, basis, begin, count, records, status);
}
__global__ void build_batch_records(CudaWb97mvJkShape shape, const DeviceGroup* groups,
                                    std::size_t count, const double* basis, double* records,
                                    int* status) {
  for (std::size_t index = blockIdx.x; index < count; index += gridDim.x) {
    const auto* group = groups + index;
    if (!group->source) continue;
    std::size_t radials = 1;
    for (const auto& shell : group->shells) radials *= shell.primitive_count;
    fill_records(shape, group, basis, 0, radials, records + group->records_offset, status, true);
  }
}

/** Bind the same degree-specific geometry as the primitive producer. The
 * canonical record offset is shared by all of a shell quartet's components. */
__global__ void prepare_batch_geometry(const DeviceGroup* groups, std::size_t count,
                                       const double* basis, const double* records,
                                       aot::FactorizedPairGeometry* geometry, int* status) {
  for (std::size_t index = blockIdx.x; index < count; index += gridDim.x) {
    const auto& group = groups[index];
    if (!group.source || !aot::active_eri_centers(group.atoms, group.atoms[0])) continue;
    double coordinates[12];
    unsigned degree = 0;
    std::size_t radials = 1;
    for (unsigned slot = 0; slot < 4; ++slot) {
      degree += group.shells[slot].angular;
      radials *= group.shells[slot].primitive_count;
      for (unsigned axis = 0; axis < 3; ++axis)
        coordinates[3 * slot + axis] = basis[3 * group.atoms[slot] + axis];
    }
    for (std::size_t radial = threadIdx.x; radial < radials; radial += blockDim.x) {
      const auto offset = group.records_offset / 5 + radial;
      auto& target = geometry[offset];
      const auto* exponents = records + 5 * offset;
      constexpr auto range = integrals::CoulombRange::Full;
      bool valid = false;
      switch (degree) {
#define GQC_PREPARE_DEGREE(value)                                                          \
  case value:                                                                              \
    valid = integrals::make_eri_geometry<aot::FactorizedPairGeometry, value + 2, 0, true>( \
        exponents, coordinates, value + 2, range, 0, target);                              \
    break
        GQC_PREPARE_DEGREE(0);
        GQC_PREPARE_DEGREE(1);
        GQC_PREPARE_DEGREE(2);
        GQC_PREPARE_DEGREE(3);
        GQC_PREPARE_DEGREE(4);
#undef GQC_PREPARE_DEGREE
      }
      if (!valid) {
        target = {};
        atomicExch(status, 1);
      }
    }
  }
}
__global__ void bind_mixed_sources(const DeviceGroup* groups, std::size_t count,
                                   const double* basis, aot::FactorizedMixedSource* sources) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto& group = groups[index];
    if (!group.mixed_component_end) continue;
    auto& source = sources[group.mixed_source];
    source.component_begin = group.mixed_component_end - group.components;
    source.component_end = group.mixed_component_end;
    source.records = group.records_offset;
    source.radials = 1;
    source.output = group.mixed_offset;
    source.right_atoms = 0;
    for (auto& mask : source.masks) mask = 0;
    for (unsigned slot = 0; slot < 4; ++slot) {
      source.angular[slot] = group.shells[slot].angular;
      source.radials *= group.shells[slot].primitive_count;
      for (unsigned axis = 0; axis < 3; ++axis)
        source.coordinates[3 * slot + axis] = basis[3 * group.atoms[slot] + axis];
      const auto right = group.mixed_slots[slot];
      if (right < 3) {
        source.masks[right] |= 1u << slot;
        if (source.right_atoms <= right) source.right_atoms = right + 1;
      }
    }
  }
}

__global__ void accumulate_batches(const DeviceGroup* groups, const DeviceTile* tiles,
                                   const aot::FactorizedIntegralBatch* batches,
                                   const BatchReduction* reductions, std::size_t count,
                                   double* resident, long long frozen_atom, int* status) {
  if (atomicAdd(status, 0)) return;
  for (std::size_t index = blockIdx.x; index < count; index += gridDim.x) {
    const auto reduction = reductions[index];
    const auto group = groups[reduction.group];
    if (!aot::active_eri_centers(group.atoms, frozen_atom)) continue;
    const auto tile = tiles[reduction.tile];
    for (unsigned field = threadIdx.x; field < tile.count * 25; field += blockDim.x) {
      double value{};
      for (std::size_t chunk = 0; chunk < reduction.count; ++chunk)
        value += batches[reduction.first + chunk].output[field];
      resident[group.resident_offset + (field % 25) * group.components +
               tile.components[field / 25]] = value;
    }
  }
}
__global__ void accumulate(const DeviceGroup* group, const DeviceTile* tile, const double* raw,
                           double* cache, int* status) {
  if (atomicAdd(status, 0)) return;
  for (unsigned index = threadIdx.x; index < tile->count * 25; index += blockDim.x) {
    const auto component = tile->components[index / 25], field = index % 25;
    cache[field * group->components + component] += raw[index];
  }
}
__device__ std::size_t cartesian_index(const double* term, unsigned angular) {
  const auto remainder = angular - static_cast<unsigned>(term[0]);
  return remainder * (remainder + 1) / 2 + static_cast<unsigned>(term[2]);
}
__device__ void quartet_coordinates(std::size_t linear, const DeviceGroup* group,
                                    std::size_t* local) {
  for (unsigned slot = 4; slot-- > 0;) {
    local[slot] = linear % group->shells[slot].ao_count;
    linear /= group->shells[slot].ao_count;
  }
}
__device__ std::size_t quartet_index(const std::size_t* local, const DeviceGroup* group) {
  std::size_t result{};
  for (unsigned slot = 0; slot < 4; ++slot)
    result = result * group->shells[slot].ao_count + local[slot];
  return result;
}
// A nonzero field stride selects only the directional Fock and HVP fields.
template <bool Frozen = false>
__device__ void project_values(CudaWb97mvJkShape shape, const DeviceGroup* group,
                               const double* basis, const double* direction, const double* density,
                               const double* delta_density, const double* cache, double* projected,
                               int* status, std::size_t first, std::size_t stride,
                               std::size_t field_stride = 0, const double* mixed_jvp = nullptr) {
  // The packed caller checks status uniformly before entering a shared-memory tile.
  if (!Frozen && projection_failed(status)) return;
  const auto* jvp = mixed_jvp ? mixed_jvp : cache + 13 * group->components;
  for (std::size_t quartet = first; quartet < group->quartets; quartet += stride) {
    std::size_t local[4], ao[4];
    quartet_coordinates(quartet, group, local);
    const double* records[4];
    for (unsigned slot = 0; slot < 4; ++slot) {
      ao[slot] = group->shells[slot].ao_begin + local[slot];
      records[slot] = basis + 3 * shape.atoms + 2 * shape.primitives + 16 * ao[slot];
    }
    double integral[25]{};
    // Public AO polynomials gather the cached raw fields. Component factors
    // appear here exactly once, including real-spherical expansion coefficients.
    for (unsigned first = 0; first < static_cast<unsigned>(records[0][3]); ++first)
      for (unsigned second = 0; second < static_cast<unsigned>(records[1][3]); ++second)
        for (unsigned third = 0; third < static_cast<unsigned>(records[2][3]); ++third)
          for (unsigned fourth = 0; fourth < static_cast<unsigned>(records[3][3]); ++fourth) {
            const unsigned terms[] = {first, second, third, fourth};
            std::size_t component{};
            double coefficient = 1;
            for (unsigned slot = 0; slot < 4; ++slot) {
              const auto angular = static_cast<unsigned>(group->shells[slot].angular);
              const auto* term = records[slot] + 4 + 4 * terms[slot];
              component += group->cache_strides[slot] * cartesian_index(term, angular);
              coefficient *= term[3];
            }
            integral[0] += coefficient * cache[component];
            for (unsigned coordinate = 0; coordinate < 12; ++coordinate) {
              const auto source = 3 * group->cache_slots[coordinate / 3] + coordinate % 3;
              integral[1 + coordinate] +=
                  coefficient * cache[(1 + source) * group->components + component];
              integral[13 + coordinate] +=
                  coefficient * jvp[source * group->components + component];
            }
          }
    double motion{};
    for (unsigned coordinate = 0; coordinate < 12; ++coordinate)
      motion +=
          integral[1 + coordinate] * direction[3 * group->atoms[coordinate / 3] + coordinate % 3];
    maps::Result result;
    if (!maps::evaluate(group->kernel, shape.spins, density, delta_density, shape.nao, ao,
                        integral[0], motion, result, group->exchange_fraction))
      atomicExch(status, 1);
    const auto incidences = fock_incidence_count(group->kernel);
    if constexpr (Frozen) {
      for (unsigned incidence = 0; incidence < incidences; ++incidence)
        for (unsigned spin = 0; spin < shape.spins; ++spin)
          projected[(incidence * shape.spins + spin) * field_stride + quartet] =
              result.motion[2 * incidence + spin];
    } else {
      auto* output = projected + 41 * quartet;
      output[0] = result.energy;
      for (unsigned incidence = 0; incidence < 8; ++incidence) {
        output[1 + incidence] = result.fock[incidence];
        output[9 + incidence] = result.motion[incidence];
      }
    }
    for (unsigned coordinate = 0; coordinate < 12; ++coordinate) {
      double contraction[4];
      if (!generativeqc_nuclear_integral_ad::contract(integral[0], integral[1 + coordinate],
                                                      integral[13 + coordinate], result.weight,
                                                      result.delta_weight, 1, 0, contraction))
        atomicExch(status, 1);
      if constexpr (Frozen) {
        projected[(shape.spins * incidences + coordinate) * field_stride + quartet] =
            contraction[3];
      } else {
        projected[41 * quartet + 17 + coordinate] = contraction[2];
        projected[41 * quartet + 29 + coordinate] = contraction[3];
      }
    }
  }
}
__global__ void project(CudaWb97mvJkShape shape, const DeviceGroup* group, const double* basis,
                        const double* direction, const double* density, const double* delta_density,
                        const double* cache, double* projected, int* status) {
  project_values(shape, group, basis, direction, density, delta_density, cache, projected, status,
                 blockIdx.x * blockDim.x + threadIdx.x,
                 static_cast<std::size_t>(blockDim.x) * gridDim.x);
}
struct FrozenJet {
  const double* value_gradient;
  const double* jvp;
};
__device__ FrozenJet frozen_jet(const DeviceGroup& group, const double* resident,
                                FrozenMixedColumn mixed, long long atom) {
  if (!mixed.jets) return {resident + group.resident_offset, nullptr};
  unsigned slot = 0;
  while (group.atoms[slot] != atom) ++slot;  // Projection already checked incidence.
  const auto* fields = mixed.jets + group.mixed_offset;
  const auto lane = 3 * group.mixed_slots[slot] + mixed.axis;
  return {fields, fields + (13 + 12 * lane) * group.components};
}

__global__ void project_batches(CudaWb97mvJkShape shape, const DeviceGroup* groups,
                                std::size_t first, std::size_t count, std::size_t offset,
                                const double* basis, const double* direction, const double* density,
                                const double* delta_density, const double* resident,
                                double* projected, long long frozen_atom, int* status,
                                FrozenMixedColumn mixed) {
  for (std::size_t index = first + blockIdx.x; index < first + count; index += gridDim.x) {
    const auto* group = groups + index;
    if (!aot::active_eri_centers(group->atoms, frozen_atom)) continue;
    const auto jet = frozen_jet(*group, resident, mixed, frozen_atom);
    project_values(shape, group, basis, direction, density, delta_density, jet.value_gradient,
                   projected + (group->projected_offset - offset), status, threadIdx.x, blockDim.x,
                   0, jet.jvp);
  }
}

// The per-group orders match the generic reducer: lexicographic rest AO for
// Fock, and lexicographic quartet followed by matching center slot for HVP.
__device__ void fold_frozen_group(CudaWb97mvJkShape shape, const DeviceGroup* group,
                                  const double* fields, std::size_t stride, double* output) {
  const auto motion_fields = frozen_motion_fields(*group, shape.spins);
  if (threadIdx.x < 12) {
    const auto center = threadIdx.x / 3, axis = threadIdx.x % 3;
    bool first = true;
    for (unsigned previous = 0; previous < center; ++previous)
      first = first && group->atoms[previous] != group->atoms[center];
    if (first) {
      const auto* hvp = fields + (motion_fields + axis) * stride;
      unsigned matching{};
      for (unsigned slot = center; slot < 4; ++slot)
        if (group->atoms[slot] == group->atoms[center]) matching |= 1U << slot;
      double value{};
      if (matching == (1U << center)) {
        const auto* field = hvp + 3 * center * stride;
        for (std::size_t quartet = 0; quartet < group->quartets; ++quartet) value += field[quartet];
      } else {
        for (std::size_t quartet = 0; quartet < group->quartets; ++quartet) {
#pragma unroll
          for (unsigned slot = 0; slot < 4; ++slot)
            if (matching & (1U << slot)) value += hvp[3 * slot * stride + quartet];
        }
      }
      output[threadIdx.x] = value;
    }
  }
  // The trailing slots are the two rest axes in lexicographic order.
  constexpr unsigned pairs[4][4] = {{0, 1, 2, 3}, {2, 3, 0, 1}, {0, 2, 1, 3}, {1, 3, 0, 2}};
  const auto incidences = fock_incidence_count(group->kernel);
  const std::size_t c = group->shells[2].ao_count, d = group->shells[3].ao_count;
  const std::size_t steps[] = {group->shells[1].ao_count * c * d, c * d, d, 1};
  unsigned slots = 12;
  for (unsigned incidence = 0; incidence < incidences; ++incidence)
    slots += shape.spins * group->shells[pairs[incidence][0]].ao_count *
             group->shells[pairs[incidence][1]].ao_count;
  const auto first_pair = threadIdx.x < 12 ? threadIdx.x + blockDim.x : threadIdx.x;
  for (unsigned slot = first_pair; slot < slots; slot += blockDim.x) {
    auto pair = slot - 12;
    for (unsigned incidence = 0; incidence < incidences; ++incidence) {
      const auto row = pairs[incidence][0], column = pairs[incidence][1];
      const auto width = group->shells[column].ao_count;
      const auto size = shape.spins * group->shells[row].ao_count * width;
      if (pair < size) {
        const auto spin = pair % shape.spins, local_pair = pair / shape.spins;
        const auto first = pairs[incidence][2], second = pairs[incidence][3];
        const auto* motion = fields + (incidence * shape.spins + spin) * stride +
                             (local_pair / width) * steps[row] +
                             (local_pair % width) * steps[column];
        double value{};
        for (std::size_t i = 0; i < group->shells[first].ao_count; ++i)
          for (std::size_t j = 0; j < group->shells[second].ao_count; ++j)
            value += motion[i * steps[first] + j * steps[second]];
        output[slot] = value;
        break;
      }
      pair -= size;
    }
  }
}

// The same CTA owns projection and local folding. Small groups keep their
// fields in shared memory even in a wide window. Segment offsets retain the
// original window layout. Large groups use their reserved arena field plane.
template <bool FieldPlaneReserved>
__global__ void project_frozen_batches(CudaWb97mvJkShape shape, const DeviceGroup* groups,
                                       std::size_t first, std::size_t count, std::size_t offset,
                                       const double* basis, const double* direction,
                                       const double* density, const double* delta_density,
                                       const double* resident, double* projected,
                                       long long frozen_atom, int* status,
                                       FrozenMixedColumn mixed) {
  __shared__ double shared[frozen_fields * shared_frozen_quartets];
  for (std::size_t index = first + blockIdx.x; index < first + count; index += gridDim.x) {
    const auto* group = groups + index;
    if (!aot::active_eri_centers(group->atoms, frozen_atom)) continue;
    // Also fences the preceding group's reads before reusing shared fields.
    if (__syncthreads_or(threadIdx.x == 0 && projection_failed(status))) return;
    auto* output = projected + (group->projected_offset - offset);
    const bool use_shared = !FieldPlaneReserved || group->quartets <= shared_frozen_quartets;
    auto* fields = use_shared ? shared : output;
    if constexpr (FieldPlaneReserved)
      output += (frozen_motion_fields(*group, shape.spins) + 12) * group->quartets;
    const auto jet = frozen_jet(*group, resident, mixed, frozen_atom);
    project_values<true>(shape, group, basis, direction, density, delta_density, jet.value_gradient,
                         fields, status, threadIdx.x, blockDim.x, group->quartets, jet.jvp);
    __syncthreads();
    fold_frozen_group(shape, group, fields, group->quartets, output);
  }
}

// All-s windows have one public component per group, so no CTA communication
// is needed. Keep coincident-center folding identical to the s/p block path.
__global__ void project_single_frozen_batches(CudaWb97mvJkShape shape, const DeviceGroup* groups,
                                              std::size_t first, std::size_t count,
                                              std::size_t offset, const double* basis,
                                              const double* direction, const double* density,
                                              const double* delta_density, const double* resident,
                                              double* projected, long long frozen_atom, int* status,
                                              FrozenMixedColumn mixed) {
  if (projection_failed(status)) return;
  for (std::size_t item = blockIdx.x * blockDim.x + threadIdx.x; item < count;
       item += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const auto* group = groups + first + item;
    if (!aot::active_eri_centers(group->atoms, frozen_atom)) continue;
    double fields[frozen_fields];
    const auto jet = frozen_jet(*group, resident, mixed, frozen_atom);
    project_values<true>(shape, group, basis, direction, density, delta_density, jet.value_gradient,
                         fields, status, 0, 1, 1, jet.jvp);
    const auto motion_fields = frozen_motion_fields(*group, shape.spins);
    auto* output = projected + (group->projected_offset - offset);
    for (unsigned center = 0; center < 4; ++center) {
      bool first = true;
      for (unsigned previous = 0; previous < center; ++previous)
        first = first && group->atoms[previous] != group->atoms[center];
      if (!first) continue;
      for (unsigned axis = 0; axis < 3; ++axis) {
        double value{};
        for (unsigned slot = center; slot < 4; ++slot)
          if (group->atoms[slot] == group->atoms[center])
            value += fields[motion_fields + 3 * slot + axis];
        output[3 * center + axis] = value;
      }
    }
    for (unsigned i = 0; i < motion_fields; ++i) output[12 + i] = fields[i];
  }
}

__device__ std::size_t lower_group(const ReductionEntry* entries, std::size_t begin,
                                   std::size_t end, std::size_t group) {
  while (begin < end) {
    const auto middle = begin + (end - begin) / 2;
    if (entries[middle].group < group)
      begin = middle + 1;
    else
      end = middle;
  }
  return begin;
}

// One warp owns each nonempty output span. Lanes are relative to the
// compacted span, so its tree is deterministic even with inactive CSR gaps.
__global__ void reduce_frozen_segments(const frozen_jk::OwnerSegment* segments, std::size_t count,
                                       const std::uint32_t* values, const double* projected,
                                       std::size_t panels, double* fock, double* hvp,
                                       double* anchor_fock, double* anchor_hvp, int* status) {
  if (projection_failed(status)) return;
  const unsigned lane = threadIdx.x % 32;
  for (std::size_t index = (blockIdx.x * blockDim.x + threadIdx.x) / 32; index < count;
       index += static_cast<std::size_t>(gridDim.x) * blockDim.x / 32) {
    const auto segment = segments[index];
    double value{};
    for (std::size_t entry = std::size_t{segment.begin} + lane; entry < segment.end; entry += 32)
      value += projected[values[entry]];
    for (unsigned stride = 16; stride; stride /= 2)
      value += __shfl_down_sync(0xffffffffU, value, stride);
    if (!lane) {
      if (segment.owner < panels) {
        fock[segment.owner] += value;
        if (anchor_fock) anchor_fock[segment.owner] -= value;
      } else {
        const auto owner = segment.owner - panels;
        hvp[owner] += value;
        if (anchor_hvp) anchor_hvp[owner] -= value;
      }
    }
  }
}

__global__ void reduce_batches(CudaWb97mvJkShape shape, const DeviceGroup* groups,
                               const std::size_t* offsets, const ReductionEntry* entries,
                               const double* projected, std::size_t first_group,
                               std::size_t group_count, std::size_t projected_offset,
                               std::size_t count, double* candidate, long long frozen_atom,
                               int* status, double* frozen_fock, double* frozen_hvp,
                               double* anchor_fock, double* anchor_hvp) {
  if (atomicAdd(status, 0)) return;
  const auto panels = shape.spins * shape.nao * shape.nao;
  const auto vector_begin = 1 + 2 * panels;
  constexpr unsigned pairs[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
  const auto lane = threadIdx.x % 32;
  for (std::size_t target = (blockIdx.x * blockDim.x + threadIdx.x) / 32; target < count;
       target += static_cast<std::size_t>(gridDim.x) * blockDim.x / 32) {
    if (frozen_atom >= 0 &&
        (target <= panels || (target >= vector_begin && target < vector_begin + 3 * shape.atoms)))
      continue;
    auto* destination = frozen_fock ? (target < vector_begin
                                           ? frozen_fock + (target - 1 - panels)
                                           : frozen_hvp + (target - vector_begin - 3 * shape.atoms))
                                    : candidate + target;
    double total = *destination;
    // One warp owns an output. Public arbitrary-direction actions keep the
    // original sparse-list order. Dense unit columns use a fixed FP64 lane
    // reduction; no atomics or race-dependent sums enter the column.
    double lane_total{};
    const auto owner = !target ? 0
                       : target < vector_begin
                           ? 1 + (target - 1) % panels
                           : 1 + panels + (target - vector_begin) % (3 * shape.atoms);
    const auto first = lower_group(entries, offsets[owner], offsets[owner + 1], first_group);
    const auto end = lower_group(entries, first, offsets[owner + 1], first_group + group_count);
    for (auto begin = first; begin < end; begin += 32) {
      const auto index = begin + lane;
      double value{};
      if (index < end) {
        const auto entry = entries[index];
        const auto* group = groups + entry.group;
        const auto* values = projected + (group->projected_offset - projected_offset);
        if (!aot::active_eri_centers(group->atoms, frozen_atom)) {
          // Inactive groups have no projected data in this column.
        } else if (!target) {
          for (std::size_t quartet = 0; quartet < group->quartets; ++quartet)
            value += values[41 * quartet];
        } else if (target < vector_begin) {
          const auto motion = target > panels;
          const auto spin = ((target - 1) % panels) / (shape.nao * shape.nao);
          const auto first = pairs[entry.incidence][0], second = pairs[entry.incidence][1];
          unsigned rest[2], used{};
          std::size_t local[4]{};
          local[first] = entry.first;
          local[second] = entry.second;
          for (unsigned slot = 0; slot < 4; ++slot)
            if (slot != first && slot != second) rest[used++] = slot;
          for (local[rest[0]] = 0; local[rest[0]] < group->shells[rest[0]].ao_count;
               ++local[rest[0]])
            for (local[rest[1]] = 0; local[rest[1]] < group->shells[rest[1]].ao_count;
                 ++local[rest[1]])
              value += values[41 * quartet_index(local, group) + (motion ? 9 : 1) +
                              2 * entry.incidence + spin];
        } else {
          const auto motion = target >= vector_begin + 3 * shape.atoms;
          for (std::size_t quartet = 0; quartet < group->quartets; ++quartet)
            for (unsigned slot = entry.incidence; slot < 4; ++slot)
              if (group->atoms[slot] == group->atoms[entry.incidence])
                value += values[41 * quartet + (motion ? 29 : 17) + 3 * slot + entry.first];
        }
      }
      if (frozen_atom >= 0) {
        lane_total += value;
      } else {
        const auto active = static_cast<unsigned>(end - begin < 32 ? end - begin : 32);
        for (unsigned source = 0; source < active; ++source) {
          const auto contribution = __shfl_sync(0xffffffffU, value, source);
          if (!lane) total += contribution;
        }
      }
    }
    if (frozen_atom >= 0) {
      for (unsigned stride = 16; stride; stride /= 2)
        lane_total += __shfl_down_sync(0xffffffffU, lane_total, stride);
      total += lane_total;
    }
    if (!lane) {
      *destination = total;
      if (anchor_fock) {
        auto* anchor = target < vector_begin
                           ? anchor_fock + (target - 1 - panels)
                           : anchor_hvp + (target - vector_begin - 3 * shape.atoms);
        *anchor -= lane_total;
      }
    }
  }
}
__device__ void reduce_fock(CudaWb97mvJkShape shape, const DeviceGroup* group, unsigned incidence,
                            const double* projected, double* candidate, int* status) {
  if (atomicAdd(status, 0)) return;
  const unsigned pairs[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
  const auto first = pairs[incidence][0], second = pairs[incidence][1];
  unsigned rest[2], used{};
  for (unsigned slot = 0; slot < 4; ++slot)
    if (slot != first && slot != second) rest[used++] = slot;
  const auto width = group->shells[second].ao_count;
  const auto pairs_count = group->shells[first].ao_count * width;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < shape.spins * pairs_count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto spin = index / pairs_count, pair = index % pairs_count;
    std::size_t local[4]{};
    local[first] = pair / width;
    local[second] = pair % width;
    double value{}, motion{};
    for (local[rest[0]] = 0; local[rest[0]] < group->shells[rest[0]].ao_count; ++local[rest[0]])
      for (local[rest[1]] = 0; local[rest[1]] < group->shells[rest[1]].ao_count; ++local[rest[1]]) {
        const auto* output = projected + 41 * quartet_index(local, group);
        value += output[1 + 2 * incidence + spin];
        motion += output[9 + 2 * incidence + spin];
      }
    const auto target = spin * shape.nao * shape.nao +
                        (group->shells[first].ao_begin + local[first]) * shape.nao +
                        group->shells[second].ao_begin + local[second];
    candidate[1 + target] += value;
    candidate[1 + shape.spins * shape.nao * shape.nao + target] += motion;
  }
}
__device__ void reduce_vectors(CudaWb97mvJkShape shape, const DeviceGroup* group,
                               const double* projected, double* candidate, int* status) {
  if (atomicAdd(status, 0)) return;
  const auto coordinate = threadIdx.x;
  if (coordinate >= 12) return;
  const auto center = coordinate / 3, axis = coordinate % 3;
  // Only the first mathematical occurrence owns a physical atom-axis. Retain
  // all coincident centers inside its reduction, without floating atomics.
  for (unsigned previous = 0; previous < center; ++previous)
    if (group->atoms[previous] == group->atoms[center]) return;
  double gradient{}, hvp{};
  for (std::size_t quartet = 0; quartet < group->quartets; ++quartet)
    for (unsigned slot = center; slot < 4; ++slot)
      if (group->atoms[slot] == group->atoms[center]) {
        gradient += projected[41 * quartet + 17 + 3 * slot + axis];
        hvp += projected[41 * quartet + 29 + 3 * slot + axis];
      }
  const auto base = 1 + 2 * shape.spins * shape.nao * shape.nao;
  candidate[base + 3 * group->atoms[center] + axis] += gradient;
  candidate[base + 3 * shape.atoms + 3 * group->atoms[center] + axis] += hvp;
}
__device__ void reduce_energy(const DeviceGroup* group, const double* projected, double* candidate,
                              int* status) {
  if (atomicAdd(status, 0)) return;
  double value{};
  for (std::size_t quartet = 0; quartet < group->quartets; ++quartet)
    value += projected[41 * quartet];
  candidate[0] += value;
}
__global__ void reduce_group(CudaWb97mvJkShape shape, const DeviceGroup* group,
                             const double* projected, double* candidate, int* status) {
  // One CTA preserves the old incidence order and its inter-incidence barriers.
  // Energy and nuclear vectors own disjoint outputs; no floating atomics enter.
  for (unsigned incidence = 0; incidence < fock_incidence_count(group->kernel); ++incidence) {
    reduce_fock(shape, group, incidence, projected, candidate, status);
    __syncthreads();
  }
  reduce_vectors(shape, group, projected, candidate, status);
  if (threadIdx.x == 0) reduce_energy(group, projected, candidate, status);
}

cudaError_t upload_schedule(const Schedule& schedule, CudaWb97mvJkShape shape, const double* basis,
                            void* workspace, int* status, cudaStream_t stream,
                            bool frozen_segments = false) {
  auto* base = static_cast<char*>(workspace);
  const auto& plan = schedule.plan;
  auto error = cudaSuccess;
  const auto upload = [&](const auto& values, std::size_t offset) {
    if (error == cudaSuccess && !values.empty())
      error = cudaMemcpyAsync(base + offset, values.data(), values.size() * sizeof(values[0]),
                              cudaMemcpyHostToDevice, stream);
  };
  upload(schedule.device_groups, plan.groups);
  upload(schedule.device_tiles, plan.tiles);
  if (plan.batch_bytes) {
    upload(schedule.inputs, plan.batch_inputs);
    upload(schedule.batch_reductions, plan.batch_reductions);
    if (!frozen_segments) {
      upload(schedule.reduction_offsets, plan.reduction_offsets);
      upload(schedule.reduction_entries, plan.reduction_entries);
    }
    if (error == cudaSuccess) {
      build_batch_records<<<std::min<std::size_t>(schedule.groups.size(), 65535), 128, 0, stream>>>(
          shape, reinterpret_cast<const DeviceGroup*>(base + plan.groups), schedule.groups.size(),
          basis, reinterpret_cast<double*>(base + plan.batch_records), status);
      error = cudaGetLastError();
    }
  }
  return error;
}
// Both dense traversal orders use the same primitive, projection and FP64 fold.
cudaError_t run_batched(const Schedule& selected, CudaWb97mvJkShape shape, char* base,
                        const double* basis, const double* direction, const double* density,
                        const double* delta_density, double* candidate, long long atom, bool reuse,
                        int* status, cudaStream_t stream, CudaWb97mvJkWork& work,
                        double* frozen_fock = nullptr, double* frozen_hvp = nullptr,
                        double* anchor_fock = nullptr, double* anchor_hvp = nullptr,
                        const aot::FactorizedPairGeometry* prepared = nullptr,
                        const ActiveComponentAtom* active_atom = nullptr,
                        const aot::FactorizedActiveComponent* active_tasks = nullptr,
                        FrozenOwnerView frozen = {}, FrozenMixedColumn mixed = {}) {
  auto error = cudaSuccess;
  const auto& plan = selected.plan;
  const auto* groups = reinterpret_cast<const DeviceGroup*>(base + plan.groups);
  const auto* tiles = reinterpret_cast<const DeviceTile*>(base + plan.tiles);
  auto* batches = reinterpret_cast<aot::FactorizedIntegralBatch*>(base + plan.batch_inputs);
  auto* resident = reinterpret_cast<double*>(base + plan.resident);
  const auto* offsets = reinterpret_cast<const std::size_t*>(base + plan.reduction_offsets);
  const auto* entries = reinterpret_cast<const ReductionEntry*>(base + plan.reduction_entries);
  if (active_atom && !reuse) {
    const auto* records = reinterpret_cast<const double*>(base + plan.batch_records);
    for (unsigned degree = 0; degree < active_atom->size(); ++degree) {
      const auto& span = (*active_atom)[degree];
      for (std::size_t offset = 0; offset < span.count;) {
        const auto count = std::min<std::size_t>(span.count - offset, 65535);
        error = static_cast<cudaError_t>(aot::launch_factorized_active_components(
            degree, active_tasks + span.offset + offset, count, span.max_radials, batches,
            direction, status, stream, prepared, records));
        if (error != cudaSuccess) return error;
        offset += count;
        ++work.integral_launches;
      }
      work.component_evaluations += span.evaluations;
      work.prepared_geometry_components += span.evaluations;
      work.indexed_component_blocks += span.count;
      work.reduction_terms += span.reduction_terms;
    }
  } else if (!reuse && !mixed.jets) {
    for (const auto& run : selected.batch_runs) {
      const auto& tile = selected.tiles[run.tile];
      auto first = run.first + run.count;
      auto last = run.first;
      std::uint64_t components{}, radial_terms{};
      for (std::size_t index = run.first; index < run.first + run.count; ++index) {
        const auto& batch = selected.batches[index];
        if (aot::active_eri_centers(selected.device_groups[batch.group].atoms, atom)) {
          first = std::min(first, index);
          last = index + 1;
          components += batch.count * tile.device.count;
          if (plan.paired_radial_cache)
            radial_terms += (batch.count > 64 ? 50 : 25) * tile.device.count;
        }
      }
      // The paired kernel writes independent cache slots. Inactive groups
      // never reach projection, so their leading/trailing blocks (and empty
      // runs) need not launch. Keep interior holes to avoid extra launches.
      if (plan.paired_radial_cache) {
        if (first >= last) continue;
        error = static_cast<cudaError_t>(aot::launch_factorized_radial_pair(
            tile.program->signature.angular.data(), tile.program->components.data(),
            tile.program->components.size(), batches + first, last - first, direction, atom, status,
            stream, prepared,
            prepared ? reinterpret_cast<const double*>(base + plan.batch_records) : nullptr));
      } else {
        error = static_cast<cudaError_t>(tile.program->integral_batch(
            tile.omega, batches + run.first, run.count, direction, atom, status, stream));
      }
      if (error != cudaSuccess) break;
      ++work.integral_launches;
      work.component_evaluations += components;
      if (prepared)
        work.prepared_geometry_components += components;
      else
        work.primitive_geometry_evaluations += components;
      work.reduction_terms += radial_terms;
    }
    if (error == cudaSuccess && !plan.paired_radial_cache) {
      accumulate_batches<<<std::min<std::size_t>(selected.batch_reductions.size(), 65535), 128, 0,
                           stream>>>(
          groups, tiles, batches,
          reinterpret_cast<const BatchReduction*>(base + plan.batch_reductions),
          selected.batch_reductions.size(), resident, atom, status);
      error = cudaGetLastError();
      for (const auto& batch : selected.batches)
        if (aot::active_eri_centers(selected.device_groups[batch.group].atoms, atom))
          work.reduction_terms += 25 * selected.tiles[batch.tile].device.count;
    }
  }
  for (std::size_t index = 0; index < selected.projection_runs.size(); ++index) {
    if (error != cudaSuccess) break;
    const auto& run = selected.projection_runs[index];
    const auto* bin = frozen.bins ? frozen.bins + index : nullptr;
    if (bin && bin->first == bin->end) continue;
    const auto* span = bin ? &bin->projection : nullptr;
    const auto first = span ? span->first : run.first;
    const auto count = span ? span->end - first : run.count;
    auto* projected = reinterpret_cast<double*>(base + plan.batch_projected);
    const auto projection_blocks = std::min<std::size_t>(count, 65535);
    if (bin && plan.max_quartets == 1)
      project_single_frozen_batches<<<blocks(count), 128, 0, stream>>>(
          shape, groups, first, count, run.offset, basis, direction, density, delta_density,
          resident, projected, atom, status, mixed);
    else if (bin) {
      if (frozen_field_plane_reserved(plan))
        project_frozen_batches<true><<<projection_blocks, 64, 0, stream>>>(
            shape, groups, first, count, run.offset, basis, direction, density, delta_density,
            resident, projected, atom, status, mixed);
      else
        project_frozen_batches<false><<<projection_blocks, 64, 0, stream>>>(
            shape, groups, first, count, run.offset, basis, direction, density, delta_density,
            resident, projected, atom, status, mixed);
    } else
      project_batches<<<projection_blocks, 128, 0, stream>>>(
          shape, groups, first, count, run.offset, basis, direction, density, delta_density,
          resident, projected, atom, status, mixed);
    error = cudaGetLastError();
    ++work.projection_launches;
    if (error != cudaSuccess) break;
    if (bin) {
      const std::size_t segments = bin->end - bin->first;
      reduce_frozen_segments<<<std::min<std::size_t>((segments + 3) / 4, 65535), 128, 0, stream>>>(
          frozen.segments + bin->first, segments, frozen.values, projected, plan.panels,
          frozen_fock, frozen_hvp, anchor_fock, anchor_hvp, status);
      work.frozen_field_values += span->fields;
      work.frozen_local_values += bin->next_value - bin->first_value;
      work.frozen_owner_segments += segments;
    } else {
      reduce_batches<<<std::min<std::size_t>((plan.candidate_count + 3) / 4, 65535), 128, 0,
                       stream>>>(shape, groups, offsets, entries, projected, run.first, run.count,
                                 run.offset, plan.candidate_count, candidate, atom, status,
                                 frozen_fock, frozen_hvp, anchor_fock, anchor_hvp);
    }
    error = cudaGetLastError();
    ++work.reduction_launches;
    if (span) {
      work.projection_terms_bound += span->projections;
      work.reduction_terms += span->reductions;
      continue;
    }
    for (std::size_t group_index = run.first; group_index < run.first + run.count; ++group_index) {
      const auto& group = selected.device_groups[group_index];
      if (aot::active_eri_centers(group.atoms, atom)) {
        work.projection_terms_bound += projection_bound(group);
        work.reduction_terms += group.quartets * quartet_reduction_bound(group, shape.spins);
      }
    }
  }
  return error;
}
/** Stable CSR of output owners. Large key domains need only the indices
 * emitted for the current window, not a cursor for every possible owner. */
struct ContractedOwners {
  std::vector<unsigned> keys, offsets, incidence, cursors;
  std::vector<std::pair<unsigned, unsigned>> active;

  explicit ContractedOwners(std::size_t domain, std::size_t capacity) {
    keys.reserve(capacity);
    offsets.reserve(capacity + 1);
    incidence.reserve(capacity);
    // Keep the existing dense cursor memory envelope and O(window) walk where
    // it used to fit. Beyond it, storage is bounded by the admitted window.
    constexpr std::size_t dense_cursor_bytes = 32ULL << 20;
    if (domain <= dense_cursor_bytes / sizeof(unsigned))
      cursors.resize(domain);
    else
      active.reserve(capacity);
  }
  template <class Visit>
  void build(Visit&& visit) {
    keys.clear();
    offsets.clear();
    if (cursors.empty()) {
      active.clear();
      visit([&](unsigned key, unsigned record) { active.emplace_back(key, record); });
      // Visits emit monotonically increasing record indices per key. Sorting
      // by (owner, record) preserves each owner's original addition order.
      std::sort(active.begin(), active.end());
      incidence.clear();
      for (const auto& [key, record] : active) {
        if (keys.empty() || keys.back() != key) {
          keys.push_back(key);
          offsets.push_back(static_cast<unsigned>(incidence.size()));
        }
        incidence.push_back(record);
      }
      offsets.push_back(static_cast<unsigned>(incidence.size()));
      return;
    }
    visit([&](unsigned key, unsigned) {
      if (!cursors[key]++) keys.push_back(key);
    });
    unsigned end{};
    for (const auto key : keys) {
      offsets.push_back(end);
      const auto count = cursors[key];
      cursors[key] = end;
      end += count;
    }
    offsets.push_back(end);
    incidence.resize(end);
    visit([&](unsigned key, unsigned record) { incidence[cursors[key]++] = record; });
    for (const auto key : keys) cursors[key] = 0;
  }
};

/** Two bounded pinned windows decouple the host incidence census from the
 * device sweep. Device scratch remains single-buffered on the owning stream;
 * only the source of an in-flight H2D copy needs another slot. */
struct ContractedUpload {
  cudaStream_t stream;
  std::array<cudaEvent_t, 2> copied{};
  std::array<bool, 2> recorded{};
  char* storage{};
  std::size_t page_bytes{}, page{}, offset{};
  bool pending{};

  ~ContractedUpload() {
    if (pending) (void)cudaStreamSynchronize(stream);
    for (auto event : copied)
      if (event) (void)cudaEventDestroy(event);
    if (storage) (void)cudaFreeHost(storage);
  }

  cudaError_t prepare(std::size_t window) {
    // 16 Hessian and 8 Fock owner incidences per group, each with an
    // incidence, key, and offset in the worst case, plus final offsets.
    const auto bytes =
        window * (sizeof(ContractedGroup) + 72 * sizeof(unsigned)) + 2 * sizeof(unsigned);
    if (bytes > (10ULL << 20)) return cudaSuccess;
    auto error = cudaMallocHost(reinterpret_cast<void**>(&storage), 2 * bytes);
    if (error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      return cudaSuccess;
    }
    if (error != cudaSuccess) return error;
    page_bytes = bytes;
    for (auto& event : copied)
      if ((error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming)) != cudaSuccess)
        return error;
    return cudaSuccess;
  }

  cudaError_t begin() {
    offset = 0;
    return recorded[page] ? cudaEventSynchronize(copied[page]) : cudaSuccess;
  }

  template <class T>
  cudaError_t copy(T* target, const std::vector<T>& source) {
    const auto bytes = source.size() * sizeof(T);
    const void* data = source.data();
    if (storage) {
      if (bytes > page_bytes - offset) return cudaErrorInvalidValue;
      auto* stage = storage + page * page_bytes + offset;
      std::memcpy(stage, data, bytes);
      data = stage;
      offset += bytes;
      pending = true;
    }
    return cudaMemcpyAsync(target, data, bytes, cudaMemcpyHostToDevice, stream);
  }

  cudaError_t finish(cudaEvent_t pageable) {
    auto error = cudaEventRecord(storage ? copied[page] : pageable, stream);
    if (storage) {
      recorded[page] = error == cudaSuccess;
      page ^= 1;
    } else if (error == cudaSuccess) {
      error = cudaEventSynchronize(pageable);
    }
    return error;
  }
};

cudaError_t run_contracted(const Schedule& schedule, const CudaWb97mvJkShape& shape,
                           std::span<const Shell> shells, char* base, const double* basis,
                           const double* density, double* fock, double* hvp, int* status,
                           cudaStream_t stream, CudaWb97mvJkWork& work) {
  constexpr contracted::PairLaunch prepare[]{contracted::prepare_0_0, contracted::prepare_0_1,
                                             contracted::prepare_1_1};
  constexpr contracted::QuartetLaunch contract[3][3]{
      {contracted::launch_0_0},
      {contracted::launch_1_0, contracted::launch_1_1},
      {contracted::launch_2_0, contracted::launch_2_1, contracted::launch_2_2}};
  constexpr contracted::QuartetConfigure configure[3][3]{
      {contracted::configure_0_0},
      {contracted::configure_1_0, contracted::configure_1_1},
      {contracted::configure_2_0, contracted::configure_2_1, contracted::configure_2_2}};
  const auto& plan = schedule.contracted;
  for (unsigned left = 0; left < 3; ++left)
    for (unsigned right = 0; right <= left; ++right)
      if (plan.counts[left][right]) {
        const auto error = configure[left][right]();
        if (error != cudaSuccess) return error;
      }
  ContractedOwners hessian_owners(shape.atoms * shape.atoms, 16 * plan.window);
  ContractedOwners fock_owners(shape.atoms * plan.pairs, 8 * plan.window);
  std::vector<ContractedGroup> groups;
  groups.reserve(plan.window);
  std::array<contracted::PairJets, 3> jets{};
  std::array<ContractedPair*, 3> device_pairs{};
  const auto* device_shells = reinterpret_cast<const Shell*>(base + schedule.plan.shells);
  auto* raw = reinterpret_cast<double*>(base + plan.raw);
  auto* local = reinterpret_cast<double*>(base + plan.local);
  auto* device_groups = reinterpret_cast<ContractedGroup*>(base + plan.groups);
  auto* keys = reinterpret_cast<unsigned*>(base + plan.keys);
  auto* starts = reinterpret_cast<unsigned*>(base + plan.starts);
  auto* incidence = reinterpret_cast<unsigned*>(base + plan.incidences);
  const auto upload = [stream](auto* target, const auto& source) {
    return cudaMemcpyAsync(target, source.data(), source.size() * sizeof(*target),
                           cudaMemcpyHostToDevice, stream);
  };
  auto error = cudaSuccess;
  for (unsigned degree = 0; degree < 3 && error == cudaSuccess; ++degree) {
    const auto& entry = plan.classes[degree];
    if (entry.pairs.empty()) continue;
    auto*& pairs = device_pairs[degree];
    pairs = reinterpret_cast<ContractedPair*>(base + entry.metadata);
    jets[degree] = {reinterpret_cast<double*>(base + entry.geometry),
                    reinterpret_cast<double*>(base + entry.weighted),
                    reinterpret_cast<double*>(base + entry.unweighted)};
    error = upload(pairs, entry.pairs);
    if (error != cudaSuccess) break;
    const auto count = static_cast<unsigned>(entry.pairs.size());
    pack_contracted_pairs<<<blocks(count), 128, 0, stream>>>(shape, device_shells, pairs, count,
                                                             basis, density, raw, status);
    error = cudaGetLastError();
    if (error == cudaSuccess) error = prepare[degree](raw, count, jets[degree], status, stream);
  }
  ContractedUpload staging{stream};
  cudaEvent_t uploaded{};
  if (error == cudaSuccess) error = staging.prepare(plan.window);
  if (error == cudaSuccess && !staging.storage)
    error = cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming);
  if (error != cudaSuccess) return drain(error, stream);
  std::size_t visited{};
  for (unsigned left = 0; left < 3 && error == cudaSuccess; ++left)
    for (unsigned right = 0; right <= left && error == cudaSuccess; ++right) {
      const auto& bra = plan.classes[left].pairs;
      const auto& ket = plan.classes[right].pairs;
      const auto count = plan.counts[left][right];
      if (!count) continue;
      const auto start = visited;
      const auto visit_owners = [&](bool fock_owners_only, auto&& emit) {
        for (unsigned index = 0; index < groups.size(); ++index) {
          const auto first = bra[groups[index].left], second = ket[groups[index].right];
          const std::size_t centers[]{shells[first.first].atom, shells[first.second].atom,
                                      shells[second.first].atom, shells[second.second].atom};
          unsigned unique[4], size{};
          for (const auto atom : centers)
            if (std::find(unique, unique + size, atom) == unique + size) unique[size++] = atom;
          if (size == 1) continue;  // A common translation has no relative derivatives.
          for (unsigned row = 0; row < size; ++row) {
            if (fock_owners_only) {
              const auto prefix = unique[row] * plan.pairs;
              emit(prefix + first.rank, 2 * index);
              emit(prefix + second.rank, 2 * index + 1);
            } else {
              const auto prefix = unique[row] * shape.atoms;
              for (unsigned column = 0; column < size; ++column)
                emit(prefix + unique[column], 2 * index);
            }
          }
        }
      };
      const auto flush = [&]() {
        if (groups.empty()) return cudaSuccess;
        hessian_owners.build([&](auto&& emit) { visit_owners(false, emit); });
        fock_owners.build([&](auto&& emit) { visit_owners(true, emit); });
        auto result = staging.begin();
        if (result == cudaSuccess) result = staging.copy(device_groups, groups);
        if (result == cudaSuccess) {
          result = contract[left][right](jets[left], jets[right],
                                         reinterpret_cast<const unsigned*>(device_groups),
                                         groups.size(), local, status, stream);
          ++work.integral_launches;
        }
        const auto fold = [&]<bool Fock>(const ContractedOwners& owners, double* output) {
          if (result != cudaSuccess || owners.keys.empty()) return;
          result = staging.copy(keys, owners.keys);
          if (result == cudaSuccess) result = staging.copy(starts, owners.offsets);
          if (result == cudaSuccess) result = staging.copy(incidence, owners.incidence);
          if (result != cudaSuccess) return;
          fold_contracted<Fock><<<owners.keys.size(), 32, 0, stream>>>(
              shape, device_shells, device_pairs[left], device_pairs[right], device_groups, keys,
              starts, incidence, basis, local, pair_components[left], pair_components[right],
              plan.pairs, left == right, output);
          result = cudaGetLastError();
          ++work.reduction_launches;
        };
        fold.template operator()<false>(hessian_owners, hvp);
        fold.template operator()<true>(fock_owners, fock);
        if (result == cudaSuccess) result = staging.finish(uploaded);
        groups.clear();
        return result;
      };
      visit_contracted(plan, schedule.replay_source_words, left, right, [&](ContractedGroup group) {
        ++visited;
        groups.push_back(group);
        if (groups.size() == plan.window) error = flush();
        return error == cudaSuccess;
      });
      if (error == cudaSuccess && visited - start != count) error = cudaErrorInvalidValue;
      if (error == cudaSuccess) error = flush();
    }
  // Metadata must outlive pending copies even on failure.
  if (error != cudaSuccess || staging.pending) {
    error = drain(error, stream);
    staging.pending = false;
  }
  const auto destroy = uploaded ? cudaEventDestroy(uploaded) : cudaSuccess;
  if (error == cudaSuccess && destroy == cudaSuccess) {
    ++work.integral_source_builds;
    work.component_evaluations += schedule.plan.components;
    work.projection_terms_bound += schedule.plan.projections;
    work.reduction_terms += schedule.plan.reductions;
  }
  return error == cudaSuccess ? destroy : error;
}
}  // namespace

struct CudaWb97mvNuclearJk::Impl {
  CudaWb97mvJkShape shape;
  CudaWb97mvJkOptions options;
  CudaWb97mvJkReference reference;
  CudaWb97mvJkWork work;
  Schedule schedule;
  std::vector<Shell> replay_shells;
  void* workspace{};
  bool ready{}, resident_valid{};
  cudaError_t authenticate(cudaStream_t stream) noexcept {
    if (!ready || stream != reference.stream) return cudaErrorInvalidResourceHandle;
    int device{-1};
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    if (device != reference.device_id) return cudaErrorInvalidResourceHandle;
    cudaStreamCaptureStatus capture{};
    error = cudaStreamIsCapturing(stream, &capture);
    if (error != cudaSuccess) return error;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    error = reference.authenticate(reference.owner);
    if (error != cudaSuccess) ready = false;
    return error;
  }
};

struct CudaWb97mvNuclearJk::Plan::Impl {
  Schedule selected;
  CudaWb97mvJkShape shape;
  CudaWb97mvJkOptions options;
  std::vector<Shell> shells;
  std::size_t omitted_sources{};
  double omitted_bound{};
};

CudaWb97mvNuclearJk::Plan::Plan() = default;
CudaWb97mvNuclearJk::Plan::~Plan() = default;
std::size_t CudaWb97mvNuclearJk::Plan::bytes() const noexcept {
  return impl_ ? impl_->selected.plan.bytes : 0;
}
std::size_t CudaWb97mvNuclearJk::Plan::frozen_multi_right_bytes() const noexcept {
  return impl_ ? impl_->selected.plan.frozen_mixed_bytes : 0;
}
cudaError_t CudaWb97mvNuclearJk::Plan::build(const CudaWb97mvJkShape& shape,
                                             std::span<const Shell> shells,
                                             const CudaWb97mvJkOptions& options,
                                             std::string* detail,
                                             const integrals::CoulombDerivativeOmissions* omissions,
                                             CudaWb97mvJkAdmissionFailure* failure) noexcept {
  impl_.reset();
  if (failure) *failure = CudaWb97mvJkAdmissionFailure::other;
  try {
    Schedule selected;
    const auto error = schedule(shape, shells, options, selected, omissions);
    if (detail) {
      if (error == cudaSuccess)
        detail->clear();
      else
        *detail = std::string(selected.refusal) +
                  " (components=" + std::to_string(selected.plan.components) +
                  ", projections=" + std::to_string(selected.plan.projections) +
                  ", reductions=" + std::to_string(selected.plan.reductions) +
                  ", bytes=" + std::to_string(selected.plan.bytes) + ")";
    }
    if (failure && error == cudaErrorInvalidValue) *failure = selected.admission_failure;
    if (error == cudaSuccess) {
      impl_ = std::make_unique<Impl>(Impl{std::move(selected),
                                          shape,
                                          options,
                                          {shells.begin(), shells.end()},
                                          omissions ? omissions->size() : 0,
                                          omissions ? omissions->bound : 0});
    }
    return error;
  } catch (...) {
    return cudaErrorMemoryAllocation;
  }
}
cudaError_t cuda_wb97mv_jk_workspace(const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
                                     const CudaWb97mvJkOptions& options, std::size_t& bytes,
                                     std::string* detail,
                                     const integrals::CoulombDerivativeOmissions* omissions,
                                     CudaWb97mvJkAdmissionFailure* failure) noexcept {
  CudaWb97mvNuclearJk::Plan plan;
  const auto error = plan.build(shape, shells, options, detail, omissions, failure);
  bytes = plan.bytes();
  return error;
}
CudaWb97mvNuclearJk::CudaWb97mvNuclearJk() : impl_(std::make_unique<Impl>()) {}
CudaWb97mvNuclearJk::~CudaWb97mvNuclearJk() = default;
const CudaWb97mvJkWork& CudaWb97mvNuclearJk::work() const noexcept { return impl_->work; }

cudaError_t CudaWb97mvNuclearJk::prepare(
    const CudaWb97mvJkShape& shape, std::span<const Shell> shells,
    const CudaWb97mvJkOptions& options, const CudaWb97mvJkReference& reference, void* workspace,
    std::size_t workspace_bytes, const integrals::CoulombDerivativeOmissions* omissions) noexcept {
  Plan plan;
  const auto error = plan.build(shape, shells, options, nullptr, omissions);
  if (error == cudaSuccess) return prepare(plan, reference, workspace, workspace_bytes);
  impl_->ready = false;
  impl_->resident_valid = false;
  return error;
}

cudaError_t CudaWb97mvNuclearJk::prepare(Plan& admitted, const CudaWb97mvJkReference& reference,
                                         void* workspace, std::size_t workspace_bytes) noexcept {
  impl_->ready = false;
  impl_->resident_valid = false;
  if (!admitted.impl_) return cudaErrorInvalidValue;
  int device{-1};
  auto error = cudaGetDevice(&device);
  if (error != cudaSuccess) return error;
  if (device != reference.device_id) return cudaErrorInvalidResourceHandle;
  cudaStreamCaptureStatus capture{};
  if ((error = cudaStreamIsCapturing(reference.stream, &capture)) != cudaSuccess) return error;
  if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
  try {
    auto& selected = admitted.impl_->selected;
    const auto shape = admitted.impl_->shape;
    const auto& plan = selected.plan;
    if (workspace_bytes < plan.bytes || !reference.stream || !reference.authenticate ||
        !reference.owner ||
        !disjoint(workspace, plan.bytes, reference.basis, plan.basis_elements * sizeof(double)))
      return cudaErrorInvalidValue;
    for (const auto* pointer : {reference.basis, static_cast<const double*>(workspace)})
      if ((error = device_buffer(pointer, reference.device_id)) != cudaSuccess) return error;
    auto bound = std::move(admitted.impl_);
    const std::span<const Shell> shells = bound->shells;
    auto& state = *impl_;
    state.shape = shape;
    state.options = bound->options;
    state.reference = reference;
    state.schedule = std::move(selected);
    state.workspace = workspace;
    state.ready = true;
    if ((error = state.authenticate(reference.stream)) != cudaSuccess) {
      state.ready = false;
      return error;
    }
    const bool replay = state.schedule.replay_windows != 0;
    if (!replay && state.schedule.windows.empty())
      stage_schedule(state.schedule, workspace, reference.basis);
    else
      for (auto& window : state.schedule.windows)
        if (window.deferred_sources.empty()) stage_schedule(window, workspace, reference.basis);
    const auto& layout = state.schedule.plan;
    const auto stream = reference.stream;
    auto* base = static_cast<char*>(workspace);
    auto* status = reinterpret_cast<int*>(base + layout.status);
    auto* device_shells = reinterpret_cast<Shell*>(base + layout.shells);
    error = cudaMemsetAsync(status, 0, sizeof(int), stream);
    if (error == cudaSuccess)
      error = cudaMemcpyAsync(device_shells, shells.data(), shells.size_bytes(),
                              cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess) {
      finite_values<<<blocks(layout.basis_elements), 128, 0, stream>>>(
          reference.basis, layout.basis_elements, status);
      error = cudaGetLastError();
    }
    // Complete the finite gate before interpreting any packed floating metadata.
    error = error == cudaSuccess ? gate(status, stream) : drain(error, stream);
    if (error == cudaSuccess) {
      validate_basis<<<blocks(std::max(shells.size(), shape.primitives)), 128, 0, stream>>>(
          shape, device_shells, shells.size(), reference.basis, status);
      error = cudaGetLastError();
      error = error == cudaSuccess ? gate(status, stream) : drain(error, stream);
    }
    if (error == cudaSuccess && !replay &&
        (state.schedule.windows.empty() || layout.retained_window_source_bytes)) {
      if (state.schedule.windows.empty())
        error = upload_schedule(state.schedule, shape, reference.basis, workspace, status, stream);
      else
        for (const auto& window : state.schedule.windows) {
          error = upload_schedule(window, shape, reference.basis, workspace, status, stream);
          if (error != cudaSuccess) break;
        }
      error = error == cudaSuccess ? gate(status, stream) : drain(error, stream);
    }
    if (error == cudaSuccess) error = state.authenticate(stream);
    state.ready = error == cudaSuccess;
    if (state.ready)
      state.work = {layout.bytes,
                    state.schedule.ordered_groups ? state.schedule.ordered_groups
                                                  : state.schedule.groups.size(),
                    layout.radial_records,
                    layout.components,
                    layout.projections,
                    layout.reductions};
    if (state.ready) state.work.resident_integral_bytes = layout.resident_bytes;
    if (state.ready) {
      state.work.batched_workspace_bytes = layout.batch_bytes;
      state.work.frozen_multi_right_bytes = layout.frozen_mixed_bytes;
    }
    if (state.ready) state.work.retained_window_source_bytes = layout.retained_window_source_bytes;
    if (state.ready)
      state.work.streaming_tiles = state.schedule.windows.size() + state.schedule.replay_windows;
    if (state.ready) state.work.source_groups = state.schedule.source_groups;
    if (state.ready) {
      state.work.omitted_frozen_source_groups = bound->omitted_sources;
      state.work.omitted_frozen_derivative_bound = bound->omitted_bound;
      const bool deferred = has_deferred_windows(state.schedule);
      state.replay_shells = replay || deferred ? std::move(bound->shells) : std::vector<Shell>{};
    }
    return error;
  } catch (...) {
    impl_->ready = false;
    return cudaErrorMemoryAllocation;
  }
}

cudaError_t CudaWb97mvNuclearJk::complete_directional_prepare() noexcept {
  auto& state = *impl_;
  if (!state.ready) return cudaErrorInvalidResourceHandle;
  if (!has_deferred_windows(state.schedule)) return cudaSuccess;
  // The frozen table is optional. On its directional fallback, complete the
  // schedule once so every subsequent action can use the regular path.
  try {
    CudaWb97mvJkOptions tile_options;
    const auto& plan = state.schedule.plan;
    if (!canonical_window_options(state.shape, state.options, plan.panels, tile_options))
      return cudaErrorInvalidValue;
    std::vector<Schedule> windows;
    windows.reserve(state.schedule.windows.size());
    for (const auto& quote : state.schedule.windows) {
      auto& window = windows.emplace_back();
      const auto error = materialize_frozen_window(quote, state.replay_shells, state.shape,
                                                   tile_options, plan, window);
      if (error != cudaSuccess) return error;
      stage_schedule(window, state.workspace, state.reference.basis);
    }
    state.schedule.windows = std::move(windows);
    state.replay_shells.clear();
  } catch (const std::bad_alloc&) {
    return cudaErrorMemoryAllocation;
  } catch (...) {
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

cudaError_t CudaWb97mvNuclearJk::apply(const double* direction, const double* density,
                                       const double* delta_density,
                                       const CudaWb97mvJkOutput& output,
                                       cudaStream_t stream) noexcept {
  return apply_impl(direction, density, delta_density, output, nullptr, stream, SIZE_MAX);
}

cudaError_t CudaWb97mvNuclearJk::enqueue_private_fresh(const double* direction,
                                                       const double* density,
                                                       const double* delta_density,
                                                       const CudaWb97mvJkOutput& output,
                                                       int* transaction_status, cudaStream_t stream,
                                                       std::size_t frozen_column) noexcept {
  if (!transaction_status) return cudaErrorInvalidValue;
  return apply_impl(direction, density, delta_density, output, transaction_status, stream,
                    frozen_column);
}

cudaError_t CudaWb97mvNuclearJk::enqueue_private_frozen_dense(
    double* direction, const double* density, const double* zero_delta_density, double* table,
    int* transaction_status, cudaStream_t stream) noexcept {
  auto& state = *impl_;
  auto error = state.authenticate(stream);
  if (error != cudaSuccess) return error;
  const auto& plan = state.schedule.plan;
  const bool replay = state.schedule.replay_windows != 0;
  const bool deferred = has_deferred_windows(state.schedule);
  if (!state.options.prefer_fresh_direction_batches ||
      (!replay && state.schedule.windows.empty()) || plan.retained_window_source_bytes)
    return cudaErrorNotSupported;
  const auto& shape = state.shape;
  const auto coordinates = 3 * shape.atoms;
  const auto& reference = state.reference;
  std::size_t table_values = plan.panels;
  std::size_t table_bytes{};
  if (!add(table_values, coordinates) || !multiply(table_values, coordinates, table_values) ||
      !multiply(table_values, sizeof(double), table_bytes) ||
      coordinates > UINT64_MAX - state.work.attempted_actions ||
      plan.components > (UINT64_MAX - state.work.component_evaluations) / coordinates ||
      plan.components > (UINT64_MAX - state.work.primitive_geometry_evaluations) / coordinates ||
      plan.components > (UINT64_MAX - state.work.frozen_mixed_right_lanes) / coordinates ||
      plan.components > UINT64_MAX - state.work.frozen_multi_right_sources ||
      plan.components > UINT64_MAX - state.work.frozen_multi_right_windows ||
      plan.components > UINT64_MAX - state.work.frozen_directional_windows ||
      plan.components > (UINT64_MAX - state.work.prepared_geometry_components) / coordinates ||
      plan.components > (UINT64_MAX - state.work.indexed_component_blocks) / coordinates ||
      plan.radial_records > UINT64_MAX - state.work.prepared_geometry_records_bound ||
      plan.projections > (UINT64_MAX - state.work.projection_terms_bound) / coordinates ||
      plan.reductions >
          (UINT64_MAX - std::max({state.work.reduction_terms, state.work.frozen_field_values,
                                  state.work.frozen_local_values, state.work.frozen_owner_segments,
                                  state.work.frozen_local_fold_launches})) /
              coordinates)
    return cudaErrorInvalidValue;
  const void* buffers[]{direction,          density,        zero_delta_density, table,
                        transaction_status, reference.basis};
  const std::size_t sizes[]{coordinates * sizeof(double),
                            plan.panels * sizeof(double),
                            plan.panels * sizeof(double),
                            table_bytes,
                            sizeof(int),
                            plan.basis_elements * sizeof(double)};
  for (unsigned index = 0; index < std::size(buffers); ++index) {
    if ((error = device_buffer(buffers[index], reference.device_id)) != cudaSuccess) return error;
    if (!disjoint(state.workspace, plan.bytes, buffers[index], sizes[index]))
      return cudaErrorInvalidValue;
    for (unsigned previous = 0; previous < index; ++previous)
      if (!disjoint(buffers[index], sizes[index], buffers[previous], sizes[previous]))
        return cudaErrorInvalidValue;
  }
  cudaEvent_t upload_complete{};
  if (!state.schedule.contracted.window && (replay || deferred || plan.frozen_owner_capacity)) {
    error = cudaEventCreateWithFlags(&upload_complete, cudaEventDisableTiming);
    if (error != cudaSuccess) return error;
  }
  bool copying{};
  const auto finish_upload = [&] {
    if (!copying) return cudaSuccess;
    const auto ready = cudaEventSynchronize(upload_complete);
    copying = false;
    return ready;
  };
  FrozenOwners staged_owners;
  state.resident_valid = false;
  state.work.attempted_actions += coordinates;
  if (!state.schedule.contracted.window) state.work.integral_source_builds += coordinates;
  auto* base = static_cast<char*>(state.workspace);
  auto* status = reinterpret_cast<int*>(base + plan.status);
  auto* hvp = table + coordinates * plan.panels;
  error = cudaMemsetAsync(status, 0, 2 * sizeof(int), stream);
  if (error == cudaSuccess) error = cudaMemsetAsync(table, 0, table_bytes, stream);
  if (error == cudaSuccess) {
    frozen_unit<<<blocks(coordinates), 128, 0, stream>>>(direction, coordinates, 0);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) {
    validate_frozen_column<<<blocks(std::max(coordinates, plan.panels)), 128, 0, stream>>>(
        direction, coordinates, zero_delta_density, plan.panels, 0, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) {
    symmetric<<<blocks(plan.panels), 128, 0, stream>>>(
        density, shape.nao, shape.spins, state.options.symmetry_absolute_tolerance,
        state.options.symmetry_relative_tolerance, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess && state.work.omitted_frozen_source_groups) {
    screen_density_bound<<<blocks(plan.panels), 128, 0, stream>>>(density, plan.panels, status);
    error = cudaGetLastError();
  }
  // Stage each window once. A common-atom window uses relative coordinates:
  // simultaneous translation leaves every ERI (and its center gradient)
  // invariant. Fold the omitted column from the evaluated increments, not a
  // difference of already rounded column prefixes. No Hessian is symmetrized.
  const auto run_window = [&](const Schedule& window) {
    if (window.frozen_atoms.empty()) return cudaSuccess;
    auto error = finish_upload();
    if (error != cudaSuccess) return error;
    staged_owners = {};
    if (plan.frozen_owner_capacity) {
      try {
        build_frozen_owners(window, shape, plan, staged_owners);
      } catch (const std::bad_alloc&) {
        // No list has been uploaded. Use the already admitted generic layout.
      }
    }
    const bool segmented = !staged_owners.segments.empty();
    error =
        upload_schedule(window, shape, reference.basis, state.workspace, status, stream, segmented);
    auto* values = reinterpret_cast<std::uint32_t*>(base + plan.frozen_owners);
    auto* segments =
        reinterpret_cast<frozen_jk::OwnerSegment*>(values + staged_owners.values.size());
    if (error == cudaSuccess && segmented) {
      error = cudaMemcpyAsync(values, staged_owners.values.data(),
                              staged_owners.values.size() * sizeof(*values), cudaMemcpyHostToDevice,
                              stream);
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(segments, staged_owners.segments.data(),
                                staged_owners.segments.size() * sizeof(*segments),
                                cudaMemcpyHostToDevice, stream);
    }
    auto* tasks = reinterpret_cast<aot::FactorizedActiveComponent*>(base + plan.active_components);
    const bool indexed = plan.active_components && !window.active_tasks.empty();
    if (error == cudaSuccess && indexed)
      error = cudaMemcpyAsync(tasks, window.active_tasks.data(),
                              window.active_tasks.size() * sizeof(*tasks), cudaMemcpyHostToDevice,
                              stream);
    if (error == cudaSuccess && (replay || deferred || segmented)) {
      error = cudaEventRecord(upload_complete, stream);
      copying = error == cudaSuccess;
    }
    const auto* groups = reinterpret_cast<const DeviceGroup*>(base + window.plan.groups);
    const auto* records = reinterpret_cast<const double*>(base + window.plan.batch_records);
    double* jets = nullptr;
    if (error == cudaSuccess && window.mixed.launch) {
      auto* sources = reinterpret_cast<aot::FactorizedMixedSource*>(base + plan.frozen_mixed);
      jets = reinterpret_cast<double*>(base);
      bind_mixed_sources<<<blocks(window.groups.size()), 128, 0, stream>>>(
          groups, window.groups.size(), reference.basis, sources);
      error = cudaGetLastError();
      if (error == cudaSuccess)
        error = static_cast<cudaError_t>(window.mixed.launch(
            sources, window.mixed.sources, window.mixed.components, records, jets,
            static_cast<unsigned>(state.options.radial_tile), status, stream));
      if (error == cudaSuccess) {
        ++state.work.integral_launches;
        ++state.work.frozen_multi_right_windows;
        state.work.frozen_multi_right_sources += window.mixed.sources;
        state.work.component_evaluations += window.mixed.primitive_components;
        state.work.primitive_geometry_evaluations += window.mixed.primitive_components;
        state.work.frozen_mixed_right_lanes += window.mixed.right_lanes;
        state.work.reduction_terms += window.mixed.chunk_fields;
      }
    }
    aot::FactorizedPairGeometry* prepared = nullptr;
    if (error == cudaSuccess && !jets && window.plan.paired_radial_cache &&
        window.frozen_atoms.size() >= 2 && window.plan.window_radials <= plan.prepared_count) {
      prepared = reinterpret_cast<aot::FactorizedPairGeometry*>(base + plan.prepared_geometry);
      prepare_batch_geometry<<<std::min<std::size_t>(window.groups.size(), 65535), 128, 0,
                               stream>>>(groups, window.groups.size(), reference.basis, records,
                                         prepared, status);
      error = cudaGetLastError();
      if (error == cudaSuccess) {
        state.work.prepared_geometry_records_bound += window.plan.window_radials;
        for (std::size_t index = 0; index < window.groups.size(); ++index) {
          const auto& group = window.device_groups[index];
          if (group.source && aot::active_eri_centers(group.atoms, group.atoms[0]))
            state.work.primitive_geometry_evaluations += window.groups[index].radials;
        }
      }
    }
    for (std::size_t index = 0; index < window.frozen_atoms.size(); ++index) {
      const auto atom = window.frozen_atoms[index];
      const auto* active = indexed ? &window.active_atoms[index] : nullptr;
      FrozenOwnerView owners;
      if (segmented)
        owners = {staged_owners.bins.data() + index * window.projection_runs.size(), values,
                  segments};
      for (std::size_t axis = 0; axis < 3 && error == cudaSuccess; ++axis) {
        const auto column = 3 * atom + axis;
        const auto has_anchor = window.translation_anchor != SIZE_MAX;
        const auto anchor = has_anchor ? 3 * window.translation_anchor + axis : 0;
        frozen_unit<<<blocks(coordinates), 128, 0, stream>>>(direction, coordinates, column);
        error = cudaGetLastError();
        if (error != cudaSuccess) break;
        error = run_batched(window, shape, base, reference.basis, direction, density,
                            zero_delta_density, nullptr, static_cast<long long>(atom), false,
                            status, stream, state.work, table + column * plan.panels,
                            hvp + column * coordinates,
                            has_anchor ? table + anchor * plan.panels : nullptr,
                            has_anchor ? hvp + anchor * coordinates : nullptr, prepared, active,
                            indexed ? tasks : nullptr, owners, {jets, static_cast<unsigned>(axis)});
      }
    }
    if (error == cudaSuccess && !jets) ++state.work.frozen_directional_windows;
    return error;
  };
  Schedule inflight;
  if (state.schedule.contracted.window) {
    if (error == cudaSuccess) {
      try {
        error = run_contracted(state.schedule, shape, state.replay_shells, base, reference.basis,
                               density, table, hvp, status, stream, state.work);
      } catch (const std::bad_alloc&) {
        error = drain(cudaErrorMemoryAllocation, stream);
      } catch (...) {
        error = drain(cudaErrorUnknown, stream);
      }
    }
  } else if (deferred && error == cudaSuccess) {
    CudaWb97mvJkOptions tile_options;
    if (!canonical_window_options(shape, state.options, plan.panels, tile_options))
      error = cudaErrorInvalidValue;
    try {
      for (const auto& quote : state.schedule.windows) {
        if (error != cudaSuccess) break;
        if (quote.frozen_atoms.empty()) continue;
        Schedule window;
        error = materialize_frozen_window(quote, state.replay_shells, shape, tile_options, plan,
                                          window);
        if (error != cudaSuccess) break;
        stage_schedule(window, state.workspace, reference.basis);
        // Previous uploads still borrow inflight. The next window's CPU
        // materialization can overlap the previous window's GPU sweep.
        error = finish_upload();
        if (error != cudaSuccess) break;
        inflight = std::move(window);
        error = run_window(inflight);
      }
    } catch (const std::bad_alloc&) {
      error = cudaErrorMemoryAllocation;
    } catch (...) {
      error = cudaErrorUnknown;
    }
  } else if (!replay && !deferred) {
    for (const auto& window : state.schedule.windows) {
      if (error != cudaSuccess) break;
      error = run_window(window);
    }
  } else if (error == cudaSuccess) {
    CudaWb97mvJkOptions tile_options;
    if (!canonical_window_options(shape, state.options, plan.panels, tile_options))
      error = cudaErrorInvalidValue;
    try {
      std::size_t visited{};
      const char* refusal{};
      if (error == cudaSuccess)
        error = visit_canonical_windows(
            shape, state.replay_shells, tile_options, state.schedule.replay_source_words, refusal,
            [&](Schedule&& window, std::span<const Quartet>) {
              if (++visited > state.schedule.replay_windows || window.plan.bytes > plan.candidates)
                return cudaErrorInvalidValue;
              if (window.frozen_atoms.empty()) return cudaSuccess;
              // Keep the previous metadata alive while planning the next window.
              // The event covers its uploads, not its complete Cartesian sweep.
              if (const auto ready = finish_upload(); ready != cudaSuccess) return ready;
              bind_window_tail(window, plan);
              if (plan.active_component_capacity && window.plan.paired_radial_cache &&
                  window.frozen_atoms.size() >= 2 &&
                  window.plan.window_radials <= plan.prepared_count) {
                // The upload event below protects these host indices along
                // with the other replay metadata. Allocation is optional.
                try {
                  build_active_components(window, plan.active_component_capacity);
                } catch (const std::bad_alloc&) {
                  // Leave the ordinary per-tile dispatch in place.
                }
              }
              stage_schedule(window, state.workspace, reference.basis);
              inflight = std::move(window);
              return run_window(inflight);
            });
      if (error == cudaSuccess && visited != state.schedule.replay_windows)
        error = cudaErrorInvalidValue;
    } catch (const std::bad_alloc&) {
      error = cudaErrorMemoryAllocation;
    } catch (...) {
      error = cudaErrorUnknown;
    }
  }
  // Only the initial route check may request per-column replay. An error
  // after touching the private table invalidates this transaction.
  const auto fail_dense = [stream](cudaError_t failure) {
    return drain(failure == cudaErrorNotSupported ? cudaErrorUnknown : failure, stream);
  };
  if (upload_complete) {
    if (error == cudaSuccess) error = finish_upload();
    const auto destroy = cudaEventDestroy(upload_complete);
    if (error != cudaSuccess || destroy != cudaSuccess)
      return fail_dense(error == cudaSuccess ? destroy : error);
  }
  for (std::size_t column = 0; column < coordinates && error == cudaSuccess; ++column) {
    symmetric<<<blocks(plan.panels), 128, 0, stream>>>(
        table + column * plan.panels, shape.nao, shape.spins,
        state.options.symmetry_absolute_tolerance, state.options.symmetry_relative_tolerance,
        status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) {
    finite_values<<<blocks(table_values), 128, 0, stream>>>(table, table_values, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) error = state.authenticate(stream);
  if (error == cudaSuccess) {
    accumulate_failure<<<1, 1, 0, stream>>>(status, transaction_status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) state.work.completed_actions += coordinates;
  return error == cudaSuccess ? error : fail_dense(error);
}

cudaError_t CudaWb97mvNuclearJk::apply_impl(const double* direction, const double* density,
                                            const double* delta_density,
                                            const CudaWb97mvJkOutput& output,
                                            int* transaction_status, cudaStream_t stream,
                                            std::size_t frozen_column) noexcept {
  auto& state = *impl_;
  if (state.work.attempted_actions == UINT64_MAX) return cudaErrorInvalidValue;
  ++state.work.attempted_actions;
  auto error = state.authenticate(stream);
  if (error != cudaSuccess) return error;
  // This schedule omits derivative sources only. It cannot publish values,
  // an arbitrary signed action, or a directional fallback column.
  if (state.work.omitted_frozen_source_groups) return cudaErrorNotSupported;
  const bool replay = state.schedule.replay_windows != 0;
  if (has_deferred_windows(state.schedule)) return cudaErrorInvalidResourceHandle;
  if (replay) {
    // Window replay drains each upload before releasing its host descriptors.
    cudaStreamCaptureStatus capture{};
    if ((error = cudaStreamIsCapturing(stream, &capture)) != cudaSuccess) return error;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorNotSupported;
  }
  const auto& plan = state.schedule.plan;
  const auto& shape = state.shape;
  const auto& reference = state.reference;
  const bool frozen = frozen_column != SIZE_MAX;
  if (frozen && frozen_column >= 3 * shape.atoms) return cudaErrorInvalidValue;
  const double* inputs[] = {reference.basis, direction, density, delta_density};
  const std::size_t input_counts[] = {plan.basis_elements, 3 * shape.atoms, plan.panels,
                                      plan.panels};
  double* outputs[] = {output.energy, output.fock, output.fock_direction, output.gradient,
                       output.hvp};
  const std::size_t output_counts[] = {1, plan.panels, plan.panels, 3 * shape.atoms,
                                       3 * shape.atoms};
  if (transaction_status) {
    if ((error = device_buffer(transaction_status, reference.device_id)) != cudaSuccess)
      return error;
    if (!disjoint(state.workspace, plan.bytes, transaction_status, sizeof(int)))
      return cudaErrorInvalidValue;
  }
  for (unsigned index = 0; index < 4; ++index) {
    if (!disjoint(state.workspace, plan.bytes, inputs[index], input_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    if (transaction_status && !disjoint(inputs[index], input_counts[index] * sizeof(double),
                                        transaction_status, sizeof(int)))
      return cudaErrorInvalidValue;
    if ((error = device_buffer(inputs[index], reference.device_id)) != cudaSuccess) return error;
  }
  for (unsigned index = 0; index < 5; ++index) {
    if (!disjoint(state.workspace, plan.bytes, outputs[index],
                  output_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    if (transaction_status && !disjoint(outputs[index], output_counts[index] * sizeof(double),
                                        transaction_status, sizeof(int)))
      return cudaErrorInvalidValue;
    for (unsigned input = 0; input < 4; ++input)
      if (!disjoint(outputs[index], output_counts[index] * sizeof(double), inputs[input],
                    input_counts[input] * sizeof(double)))
        return cudaErrorInvalidValue;
    for (unsigned previous = 0; previous < index; ++previous)
      if (!disjoint(outputs[index], output_counts[index] * sizeof(double), outputs[previous],
                    output_counts[previous] * sizeof(double)))
        return cudaErrorInvalidValue;
    if ((error = device_buffer(outputs[index], reference.device_id)) != cudaSuccess) return error;
  }
  if (state.work.component_evaluations > UINT64_MAX - plan.components ||
      state.work.primitive_geometry_evaluations > UINT64_MAX - plan.components ||
      state.work.projection_terms_bound > UINT64_MAX - plan.projections ||
      state.work.reduction_terms > UINT64_MAX - plan.reductions)
    return cudaErrorInvalidValue;
  auto* base = static_cast<char*>(state.workspace);
  auto* status = reinterpret_cast<int*>(base + plan.status);
  auto* candidate = reinterpret_cast<double*>(base + plan.candidates);
  error = cudaMemsetAsync(status, 0, 2 * sizeof(int), stream);
  if (error == cudaSuccess) {
    if (frozen)
      validate_frozen_column<<<blocks(std::max(3 * shape.atoms, plan.panels)), 128, 0, stream>>>(
          direction, 3 * shape.atoms, delta_density, plan.panels, frozen_column, status);
    else
      finite_values<<<blocks(3 * shape.atoms), 128, 0, stream>>>(direction, 3 * shape.atoms,
                                                                 status);
    error = cudaGetLastError();
  }
  for (const auto* panel : {density, delta_density})
    if (error == cudaSuccess) {
      symmetric<<<blocks(plan.panels), 128, 0, stream>>>(
          panel, shape.nao, shape.spins, state.options.symmetry_absolute_tolerance,
          state.options.symmetry_relative_tolerance, status);
      error = cudaGetLastError();
    }
  bool reuse{};
  if (error == cudaSuccess && state.resident_valid && !transaction_status) {
    compare_direction<<<1, 128, 0, stream>>>(
        direction, reinterpret_cast<const double*>(base + plan.resident_direction), 3 * shape.atoms,
        status + 1);
    error = cudaGetLastError();
  }
  if (!transaction_status)
    error = error == cudaSuccess ? gate(status, stream, &reuse) : drain(error, stream);
  if (error != cudaSuccess) return error;
  reuse = reuse && state.resident_valid;
  state.resident_valid = false;
  if (reuse)
    ++state.work.resident_integral_hits;
  else
    ++state.work.integral_source_builds;
  error = cudaMemsetAsync(candidate, 0, plan.candidate_count * sizeof(double), stream);
  const auto run_schedule = [&](const Schedule& selected) {
    const auto& plan = selected.plan;
    auto* records = reinterpret_cast<double*>(base + plan.records);
    auto* raw = reinterpret_cast<double*>(base + plan.raw);
    auto* streaming_cache = reinterpret_cast<double*>(base + plan.cache);
    auto* projected = reinterpret_cast<double*>(base + plan.projected);
    const auto* groups = reinterpret_cast<DeviceGroup*>(base + plan.groups);
    const auto* tiles = reinterpret_cast<DeviceTile*>(base + plan.tiles);
    const bool upload_window = replay || (!state.schedule.windows.empty() &&
                                          !state.schedule.plan.retained_window_source_bytes);
    if (upload_window && error == cudaSuccess)
      error = upload_schedule(selected, shape, reference.basis, state.workspace, status, stream);
    if (plan.batch_bytes && error == cudaSuccess) {
      const auto atom = frozen ? static_cast<long long>(frozen_column / 3) : -1LL;
      error = run_batched(selected, shape, base, reference.basis, direction, density, delta_density,
                          candidate, atom, reuse, status, stream, state.work);
    }
    for (std::size_t index = 0;
         !plan.batch_bytes && index < selected.groups.size() && error == cudaSuccess; ++index) {
      const auto& group = selected.groups[index];
      const auto& descriptor = selected.device_groups[index];
      auto* cache = plan.resident_bytes
                        ? reinterpret_cast<double*>(base + plan.resident) + group.resident_offset
                        : streaming_cache;
      const bool build = !reuse && (!plan.resident_bytes || group.resident_source == index);
      if (build)
        error = cudaMemsetAsync(cache, 0, descriptor.components * 25 * sizeof(double), stream);
      for (const auto tile_index : selected.closure[group.closure]) {
        if (!build) break;
        const auto& tile = selected.tiles[tile_index];
        for (std::size_t begin = 0; begin < group.radials && error == cudaSuccess;) {
          const auto count = std::min(state.options.radial_tile, group.radials - begin);
          build_records<<<1, 128, 0, stream>>>(shape, groups + index, reference.basis, begin, count,
                                               records, status);
          error = cudaGetLastError();
          if (error == cudaSuccess)
            error =
                aot::launch_integral_at_omega(*tile.program, tile.omega, records, count,
                                              groups[index].atoms, direction, raw, status, stream);
          if (error == cudaSuccess) {
            state.work.component_evaluations += count * tile.device.count;
            state.work.primitive_geometry_evaluations += count * tile.device.count;
            ++state.work.integral_launches;
            accumulate<<<1, 128, 0, stream>>>(groups + index, tiles + tile_index, raw, cache,
                                              status);
            error = cudaGetLastError();
            state.work.reduction_terms += 25 * tile.device.count;
          }
          begin += count;
        }
      }
      if (error == cudaSuccess) {
        project<<<blocks(descriptor.quartets), 128, 0, stream>>>(
            shape, groups + index, reference.basis, direction, density, delta_density, cache,
            projected, status);
        error = cudaGetLastError();
        state.work.projection_terms_bound += projection_bound(descriptor);
        ++state.work.projection_launches;
      }
      if (error == cudaSuccess) {
        reduce_group<<<1, 128, 0, stream>>>(shape, groups + index, projected, candidate, status);
        error = cudaGetLastError();
        state.work.reduction_terms +=
            descriptor.quartets * quartet_reduction_bound(descriptor, shape.spins);
        ++state.work.reduction_launches;
      }
    }
  };
  if (replay && error == cudaSuccess) {
    CudaWb97mvJkOptions tile_options;
    if (!canonical_window_options(shape, state.options, plan.panels, tile_options))
      return drain(cudaErrorInvalidValue, stream);
    try {
      std::size_t visited{};
      const char* refusal{};
      error = visit_canonical_windows(
          shape, state.replay_shells, tile_options, {}, refusal,
          [&](Schedule&& window, std::span<const Quartet>) {
            if (++visited > state.schedule.replay_windows || window.plan.bytes > plan.candidates)
              return cudaErrorInvalidValue;
            bind_window_tail(window, plan);
            stage_schedule(window, state.workspace, reference.basis);
            run_schedule(window);
            // Uploads borrow the current window's host descriptors. Drain
            // before discarding them, also on errors, with no public writes.
            return drain(error, stream);
          });
      if (error == cudaSuccess && visited != state.schedule.replay_windows)
        error = cudaErrorInvalidValue;
    } catch (const std::bad_alloc&) {
      error = cudaErrorMemoryAllocation;
    } catch (...) {
      error = cudaErrorUnknown;
    }
  } else if (!replay && state.schedule.windows.empty()) {
    run_schedule(state.schedule);
  } else if (!replay) {
    for (const auto& window : state.schedule.windows) {
      if (error != cudaSuccess) break;
      run_schedule(window);
    }
  }
  for (unsigned panel = 0; panel < 2 && error == cudaSuccess; ++panel) {
    symmetric<<<blocks(plan.panels), 128, 0, stream>>>(
        candidate + 1 + panel * plan.panels, shape.nao, shape.spins,
        state.options.symmetry_absolute_tolerance, state.options.symmetry_relative_tolerance,
        status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) {
    finite_values<<<blocks(plan.candidate_count), 128, 0, stream>>>(candidate, plan.candidate_count,
                                                                    status);
    error = cudaGetLastError();
  }
  if (!transaction_status)
    error = error == cudaSuccess ? gate(status, stream) : drain(error, stream);
  if (error == cudaSuccess && plan.resident_bytes && !transaction_status)
    error = cudaMemcpyAsync(base + plan.resident_direction, direction,
                            3 * shape.atoms * sizeof(double), cudaMemcpyDeviceToDevice, stream);
  if (error == cudaSuccess) error = state.authenticate(stream);
  if (error != cudaSuccess) return transaction_status ? error : drain(error, stream);
  if (transaction_status) {
    accumulate_failure<<<1, 1, 0, stream>>>(status, transaction_status);
    error = cudaGetLastError();
  }
  std::size_t offset{};
  for (unsigned index = 0; index < 5 && error == cudaSuccess; ++index) {
    if (frozen && index != 2 && index != 4) {
      offset += output_counts[index];
      continue;
    }
    if (transaction_status) {
      publish_private_panel<<<blocks(output_counts[index]), 128, 0, stream>>>(
          candidate + offset, outputs[index], output_counts[index], status);
      error = cudaGetLastError();
    } else {
      error =
          cudaMemcpyAsync(outputs[index], candidate + offset, output_counts[index] * sizeof(double),
                          cudaMemcpyDeviceToDevice, stream);
    }
    offset += output_counts[index];
  }
  if (!transaction_status) error = drain(error, stream);
  if (error == cudaSuccess) {
    ++state.work.completed_actions;
    state.resident_valid = !transaction_status && plan.resident_bytes != 0;
  }
  return error;
}
#endif
}  // namespace generativeqc::dft
