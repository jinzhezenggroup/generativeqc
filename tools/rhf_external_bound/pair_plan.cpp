// Host-only branch test. Solves and GPU numerical tests are separate.
#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>

#include "posthf/f12_rhf_pair_plan.hpp"

using namespace generativeqc::f12::detail::rhf_aux;
using std::size_t;

int main() {
  auto old = [](size_t, size_t, size_t q) { return 30 * q; };
  auto reduced = [](size_t, size_t, size_t q) { return 20 * q; };
  auto arena = [](size_t, size_t, size_t q) { return 20 + q; };
  auto tail = [](size_t, size_t, size_t q) { return q == 1 ? 25U : 24U; };
  auto slow = [](size_t, size_t, size_t q) { return q == 1 ? 30 : 20 * q; };
  assert(!symmetric_doubles({}, 0, 1));
  assert(!symmetric_doubles({}, SIZE_MAX, 2));
  for (size_t o : {1u, 2u, 3u, 5u}) {
    for (size_t v : {1u, 2u, 7u, 13u}) {
      std::vector<double> x(o * o * v * v);
      for (size_t k = 0; k < x.size(); ++k) {
        const auto dual =
            ((k / (v * v) % o) * o + k / (v * v * o)) * v * v + (k % v) * v + k / v % v;
        x[k] = x[dual] = static_cast<double>(1 + std::min(k, dual));
      }
      assert(symmetric_doubles(x, o, v));
      assert(use_pair_q(x, o, v, 669, 4, 24, arena, old, reduced));
      assert(use_pair_q(x, o, v, 668, 4, 24, tail, old, slow));
      assert(!use_pair_q(x, o, v, 669, 4, 23, arena, old, reduced));
      assert(!use_pair_q(x, o, v, 669, 4, 24, tail, old, reduced));
      assert(!use_pair_q(x, o, v, 669, 4, 24, arena, old, slow));
      assert(!use_pair_q(x, o, v, 669, 4, 24, arena, old, old));
      assert(!use_pair_q(x, o, v, 1, 1, 24, arena, old, reduced));
      assert(!use_pair_q(x, o, v, 1, 4, 24, arena, old, reduced));
      for (size_t k = 0; k < x.size(); ++k) {
        const double orig = x[k];
        const bool diagonal = k / (v * v) % o == k / (v * v * o) && k % v == k / v % v;
        x[k] = std::nextafter(orig, INFINITY);
        assert(symmetric_doubles(x, o, v) == diagonal);
        x[k] = NAN;
        assert(!symmetric_doubles(x, o, v));
        x[k] = INFINITY;
        assert(!symmetric_doubles(x, o, v));
        x[k] = orig;
      }
      x.pop_back();
      assert(!symmetric_doubles(x, o, v));
    }
  }
  std::vector<double> x(12 * 12 * 265 * 265, 0.);
  x[1] = -0.;
  assert(!use_pair_q(x, 12, 265, 669, 4, 24, arena, old, reduced));
  x[265] = -0.;
  auto start = std::chrono::steady_clock::now();
  for (int run = 0; run < 5; ++run) {
    x[0] = run;
    assert(use_pair_q(x, 12, 265, 669, 4, 24, arena, old, reduced));
  }
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
  std::printf(
      "PASS rectangular seeds, one ULP, signed zero, nonfinite, tails, workspace, work. 12x265 CPU "
      "check average %.6g s\n",
      elapsed.count() / 5.);
}
