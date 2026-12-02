#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "runtime/resource_planning.hpp"

extern "C" int generativeqc_resource_compose_v1(const std::uint64_t*, std::size_t,
                                                const std::uint64_t*, std::size_t,
                                                const std::uint64_t*, std::size_t,
                                                const std::uint64_t*, std::size_t, std::size_t,
                                                double, std::uint64_t, std::uint64_t*, std::size_t);
extern "C" int generativeqc_resource_compose_host_workspace_v1(
    const std::uint64_t*, std::size_t, const std::uint64_t*, std::size_t, const std::uint64_t*,
    std::size_t, const std::uint64_t*, std::size_t, std::size_t, double, std::uint64_t,
    std::uint64_t, std::uint64_t, std::uint64_t*, std::size_t);
extern "C" int generativeqc_resource_compose_device_workspace_v1(
    const std::uint64_t*, std::size_t, const std::uint64_t*, std::size_t, const std::uint64_t*,
    std::size_t, const std::uint64_t*, std::size_t, std::size_t, double, std::uint64_t, std::size_t,
    std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t*, std::size_t);

namespace {
using namespace generativeqc::runtime::resources;
constexpr auto maximum = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Callback>
void rejects(Callback callback) {
  bool rejected = false;
  try {
    callback();
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "invalid resource metadata was accepted");
}

void test_headroom_and_lifetimes() {
  require(headroom_bytes(100, 0.125) == 13, "fractional headroom rounding changed");
  require(headroom_bytes(maximum, 0.5) == (std::uint64_t{1} << 62),
          "int64 headroom rounded through double");
  require(headroom_bytes(maximum, std::numeric_limits<double>::denorm_min()) == 1,
          "subnormal headroom was lost");
  for (double fraction : {-1.0, 1.0, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()})
    rejects([&] { (void)headroom_bytes(1, fraction); });
  rejects([] { (void)headroom_bytes(maximum + 1, 0); });

  const std::vector<Buffer> buffers{{maximum, kPageableSpace, 0, 0, true},
                                    {maximum, kPageableSpace, 1, 1, false},
                                    {10, kPinnedSpace, maximum, maximum, true},
                                    {4, kFirstDeviceSpace, maximum, maximum, true},
                                    {6, kFirstDeviceSpace + 1, maximum, maximum, false}};
  const auto result = account(buffers, 6);
  require(result.peaks[kHostSpace].bytes == maximum && result.peaks[kHostSpace].first_phase == 0,
          "adjacent maximum buffers should not overlap or change earliest peak");
  require(
      result.peaks[kDeviceSpace].bytes == 10 && result.peaks[kDeviceSpace].first_phase == maximum,
      "sparse final phase lost device overlap");
  require(result.resident[kDeviceSpace].bytes == 4 && !result.resident[5].present,
          "workspace was incorrectly retained");
  const auto zero = account(std::array<Buffer, 1>{{{0, kFirstDeviceSpace, 0, 0, true}}}, 5);
  require(!zero.peaks[kFirstDeviceSpace].present && !zero.resident[kFirstDeviceSpace].present,
          "zero-only device capacity invented a portable peak-map entry");
  rejects([] {
    (void)account(std::array<Buffer, 2>{{{maximum, kPageableSpace, 0, 0, true},
                                         {1, kPinnedSpace, 0, 0, true}}},
                  4);
  });
  rejects([] { (void)account(std::array<Buffer, 1>{{{1, kHostSpace, 0, 0, true}}}, 4); });
}

void test_coupled_choice_and_wide_objectives() {
  const std::vector<Request> requests{{{{0, 1, {{60, 3, 0, 0, true}, {80, 4, 0, 0, true}}},
                                        {1, 0, {{90, 3, 0, 0, true}, {20, 4, 0, 0, true}}}}},
                                      {{{0, 0, {{10, 3, 0, 0, true}, {40, 4, 0, 0, true}}}}}};
  const auto selected = compose(requests, std::array<Limit, 2>{{{0, 100, 0}, {1, 60, 0}}}, 5, 0, 2);
  require(
      selected.status == Status::feasible && selected.selections == std::vector<std::size_t>{1, 0},
      "coupled host/device caps selected a greedy unsupported combination");
  require(selected.accounting.peaks[0].bytes == 100 && selected.accounting.peaks[1].bytes == 60,
          "exact coupled limits changed");
  const auto shortage = compose(requests, std::array<Limit, 2>{{{0, 99, 0}, {1, 59, 0}}}, 5, 0, 2);
  require(shortage.status == Status::infeasible && shortage.selections == selected.selections,
          "below-limit closest combination changed");
  require(compose(requests, {}, 5, 0, 1).status == Status::search_limit,
          "finite product guard changed");

  const std::vector<Request> costly{{{{1, 1, {{1, 3, 0, 0, true}}}, {2, 0, {{1, 3, 0, 0, true}}}}},
                                    {{{maximum, 0, {{1, 3, 0, 0, true}}}}},
                                    {{{maximum, 0, {{1, 3, 0, 0, true}}}}}};
  const auto wide = compose(costly, {}, 4, 0, 2);
  require(wide.selections.front() == 0, "cost sum wrapped uint64 or lexical rank overrode cost");
  auto tied = costly;
  tied.front().candidates[1].relative_cost = 1;
  require(compose(tied, {}, 4, 0, 2).selections.front() == 1,
          "equal-cost names were not ordered lexically");
}

void test_wire_transaction() {
  std::vector<std::uint64_t> requests{1}, candidates{0, 0, 1}, buffers{64, 3, 0, 0, 1},
      limits{0, 64, 0};
  std::vector<std::uint64_t> output(35, 99);
  const auto query = [&](std::uint64_t* target, std::size_t count) {
    return generativeqc_resource_compose_v1(
        requests.data(), requests.size(), candidates.data(), candidates.size(), buffers.data(),
        buffers.size(), limits.data(), limits.size(), 4, 0, 65536, target, count);
  };
  require(query(output.data(), output.size()) == 0 && output[0] == 0 && output[1] == 1 &&
              output[3] == 64 && output[4] == 1,
          "valid ABI composition changed");
  const auto unchanged = [&](auto callback) {
    std::fill(output.begin(), output.end(), 99);
    const auto previous = output;
    require(callback() != 0 && output == previous, "failed ABI query partially published output");
  };
  buffers.back() = 2;
  unchanged([&] { return query(output.data(), output.size()); });
  buffers.back() = 1;
  unchanged([&] { return query(output.data(), output.size() - 1); });
  unchanged([&] { return query(nullptr, output.size()); });
  limits.insert(limits.end(), {0, 65, 0});
  unchanged([&] { return query(output.data(), output.size()); });
  limits.resize(3);
  unchanged([&] {
    return generativeqc_resource_compose_v1(
        requests.data(), 1, candidates.data(), std::numeric_limits<std::size_t>::max() / 3 * 3,
        buffers.data(), buffers.size(), limits.data(), limits.size(), 4, 0, 65536, output.data(),
        output.size());
  });
  output[0] = 1;
  const auto alias_original = output;
  require(generativeqc_resource_compose_v1(output.data(), 1, candidates.data(), 3, buffers.data(),
                                           5, limits.data(), 3, 4, 0, 65536, output.data(),
                                           output.size()) != 0 &&
              output == alias_original,
          "aliased buffers were modified");
  std::vector<std::uint64_t> adjacent(3 + output.size(), 99);
  std::copy(candidates.begin(), candidates.end(), adjacent.begin());
  require(generativeqc_resource_compose_v1(requests.data(), 1, adjacent.data(), 3, buffers.data(),
                                           5, limits.data(), 3, 4, 0, 65536, adjacent.data() + 3,
                                           output.size()) == 0 &&
              adjacent[0] == 0 && adjacent[1] == 0 && adjacent[2] == 1,
          "adjacent disjoint buffers rejected");
  requests = {2};
  candidates = {0, 0, 1, 1, 1, 2};
  buffers = {64, 3, 0, 0, 1, maximum, 3, 0, 0, 1, 1, 3, 0, 0, 1};
  unchanged([&] { return query(output.data(), output.size()); });
}
void test_overlapped_host_workspace() {
  const std::array<std::uint64_t, 1> request{1};
  const std::array<std::uint64_t, 3> candidate{0, 0, 2};
  // A workspace floor of 32 always overlaps the 64 bytes of primal storage.
  std::array<std::uint64_t, 10> buffers{64, kPinnedSpace, 3, 3, 1, 32, kPageableSpace, 0, 4, 0};
  std::array<std::uint64_t, 3> limit{kHostSpace, 208, 8};
  std::array<std::uint64_t, 37> output{};
  auto query = [&](std::uint64_t ceiling, bool limited = true) {
    return generativeqc_resource_compose_host_workspace_v1(
        request.data(), request.size(), candidate.data(), candidate.size(), buffers.data(),
        buffers.size(), limit.data(), limited ? limit.size() : 0, 4, limited ? 0.5 : 0.0, 1, 32,
        ceiling, output.data(), output.size());
  };
  require(query(48) == 0 && output[0] == 0 && output[35] == 32 && output[36] == 96,
          "exact mandatory peak did not deduct headroom and reserve");
  limit[1] = 207;
  require(query(48) == 0 && output[0] == 1 && output[35] == UINT64_MAX && output[36] == UINT64_MAX,
          "short mandatory plan published optional workspace");
  limit[1] = 220;
  require(query(48) == 0 && output[0] == 0 && output[35] == 38 && output[36] == 102,
          "optional workspace did not fill remaining effective capacity");
  require(query(34) == 0 && output[35] == 34 && output[36] == 98,
          "host headroom overrode the independent workspace cap");
  require(query(48, false) == 0 && output[35] == 48 && output[36] == 112,
          "an omitted host limit clipped the requested workspace");
  const auto before = output;
  require(query(31) != 0 && output == before, "invalid ceiling published a partial plan");
  buffers[0] = maximum - 32;
  require(query(33, false) != 0 && output == before, "host peak overflow published a partial plan");
}

void test_overlapped_device_workspace() {
  const std::array<std::uint64_t, 1> request{1};
  const std::array<std::uint64_t, 3> candidate{0, 0, 3};
  // Space 4 is device:0 (other device), space 5 is device:1 (target device).
  // Primal uses 64 on device:1 and 16 on device:0 at phase 2; workspace floor 32 spans phases 0..3.
  std::array<std::uint64_t, 15> buffers{16, kFirstDeviceSpace,     2, 2, 1,
                                        64, kFirstDeviceSpace + 1, 2, 2, 1,
                                        32, kFirstDeviceSpace + 1, 0, 3, 0};
  // Aggregate device effective cap: (400 - 200) - 8 = 192; device:1 cap: (360 - 180) = 180.
  std::vector<std::uint64_t> limits{kDeviceSpace, 400, 8, kFirstDeviceSpace + 1, 360, 0};
  std::array<std::uint64_t, 55> output{};
  auto query = [&](std::uint64_t floor, std::uint64_t ceiling, std::uint64_t lift,
                   const std::vector<std::uint64_t>& active_limits, double headroom = 0.5,
                   std::size_t target_space = kFirstDeviceSpace + 1) {
    return generativeqc_resource_compose_device_workspace_v1(
        request.data(), request.size(), candidate.data(), candidate.size(), buffers.data(),
        buffers.size(), active_limits.data(), active_limits.size(), 6, headroom, 1, target_space,
        floor, ceiling, lift, output.data(), output.size());
  };
  // Mandatory peaks: device:1 = 96, aggregate = 112.
  // Effective caps: device:1 = 180 (slack 84), aggregate = 192 (slack 80).
  // Non-wide ceiling 100 caps workspace at min(100, 32+80, 32+84) = 100 (optional = 68).
  require(query(32, 100, 0, limits) == 0 && output[0] == 0 && output[51] == 100 &&
              output[52] == 164 && output[53] == 180 && output[54] == 100,
          "non-wide device ceiling was incorrectly lifted or miscomputed");
  // Wide opt-in lifts effective ceiling to min(192, 180) = 180; aggregate slack 80 binds.
  require(query(32, 100, 1, limits) == 0 && output[0] == 0 && output[51] == 112 &&
              output[52] == 176 && output[53] == 192 && output[54] == 180,
          "wide device opt-in did not lift ceiling and enforce aggregate/per-device caps");
  // When per-device cap is tighter than aggregate, per-device slack binds.
  std::vector<std::uint64_t> tight_device{kDeviceSpace, 400, 8, kFirstDeviceSpace + 1, 300, 0};
  // device:1 effective = 150 (slack 54), aggregate effective = 192 (slack 80).
  require(query(32, 100, 1, tight_device) == 0 && output[0] == 0 && output[51] == 86 &&
              output[52] == 150 && output[53] == 166 && output[54] == 150,
          "per-device cap did not bind optional device workspace");
  // Wide opt-in without device limits keeps the caller ceiling unchanged.
  require(query(32, 100, 1, {}, 0.0) == 0 && output[0] == 0 && output[51] == 100 &&
              output[52] == 164 && output[53] == 180 && output[54] == 100,
          "omitted device limits altered the caller ceiling");
  // One byte short on aggregate mandatory peak (111 < 112) publishes UINT64_MAX.
  std::vector<std::uint64_t> short_limits{kDeviceSpace, 111, 0};
  require(query(32, 100, 0, short_limits, 0.0) == 0 && output[0] == 1 && output[51] == UINT64_MAX &&
              output[52] == UINT64_MAX && output[53] == UINT64_MAX && output[54] == UINT64_MAX,
          "short mandatory device plan published optional workspace");
  // Floor exceeding effective ceiling returns status 4 without modifying output.
  const auto before = output;
  require(query(32, 31, 0, {}, 0.0) == 4 && output == before,
          "floor above device ceiling did not reject transactionally with status 4");
  // Wide opt-in rescues floor 32 when effective device limit lifts ceiling from 31 to 180.
  require(query(32, 31, 1, limits) == 0 && output[0] == 0 && output[54] == 180,
          "wide opt-in did not lift ceiling above floor before ceiling check");
  // Invalid device space, invalid lift flag, and int64 overflow reject without touching output.
  const auto saved = output;
  require(query(32, 100, 0, limits, 0.5, kDeviceSpace) == 1 && output == saved,
          "aggregate device slot was accepted as target device workspace");
  require(query(32, 100, 0, limits, 0.5, 6) == 1 && output == saved,
          "out-of-range device slot was accepted");
  require(query(32, 100, 2, limits) == 1 && output == saved, "invalid lift flag was accepted");
  require(query(32, maximum + 1, 0, limits) == 2 && output == saved,
          "overflowed device ceiling did not return overflow status");
  buffers[5] = maximum - 32;
  require(query(32, 33, 0, {}, 0.0) == 2 && output == saved,
          "device peak overflow published a partial plan");
}
}  // namespace

int main() {
  try {
    test_headroom_and_lifetimes();
    test_coupled_choice_and_wide_objectives();
    test_wire_transaction();
    test_overlapped_host_workspace();
    test_overlapped_device_workspace();
    std::cout
        << "Native resource composition, lifetimes, exact budgets and transactional ABI passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
