// Standalone report ABI check. No accelerators or synthetic production labels.
#include <cassert>

#include "api/c_api_f12.cpp"
#include "solver/rhf_external_bound.hpp"

int main() {
  using namespace generativeqc;
  using namespace scf;
  f12::F12FocalRequest req{};
  req.check_external_stability = true;
  constexpr size_t budget = size_t{1} << 30;
  assert(rhf_audit_budget(req, true, "1") == budget);
  for (const char* f : {static_cast<const char*>(nullptr), "", "0", "01", "1 "})
    assert(!rhf_audit_budget(req, true, f));
  assert(!rhf_audit_budget(req, false, "1"));
  req.unrestricted = true;
  assert(!rhf_audit_budget(req, true, "1"));
  req.unrestricted = false;
  req.host_memory_budget_bytes = 1;
  assert(!rhf_audit_budget(req, true, "1"));
  req.host_memory_budget_bytes = 0;
  req.check_external_stability = false;
  assert(!rhf_audit_budget(req, true, "1"));

  using Report = generativeqc_f12_focal_report_v1;
  const auto get = generativeqc_f12_focal_report_get_rhf_bound_v1;
  Report rep{};
  std::array<double, 16> x{};
  x.fill(-9.);
  const auto untouched = x;
  auto& s = rep.diagnostics.primary_external_stability.emplace();
  s.searched_subspace_dim = s.hessian_actions = 1;
  s.total_rotation_dim = 61;
  s.lowest_eigenvalue = 1.;
  std::vector<double> energies(62, 1.), b(62 * 62);
  energies[0] = 0.;
  tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::openblas,
                             tensor::CpuLinalgThreadOwnership::provider_parallel, 1};
  auto audit = [&](size_t cap) {
    rep.external_audit_budget = cap;
    s.external_bound = rhf_bound::inspect(1, 62, 1, energies, b, plan, s, cap);
  };
  audit(0);
  assert(get(&rep, 15, x.data()) == GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  assert(get(nullptr, 15, x.data()) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  assert(get(&rep, 15, nullptr) == GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  audit(budget);
  assert(get(&rep, 14, x.data()) == GENERATIVEQC_STATUS_INVALID_ARGUMENT && untouched == x);
  assert(get(&rep, 15, x.data()) == 0 && x[0] == 6 && x[1] == 61 && x[3] == budget && x[8] > 0. &&
         x[14] == 3 && x[15] == -9.);
  const auto good = s;
  const auto record = x;
  auto reject = [&]() {
    assert(get(&rep, 15, x.data()) == GENERATIVEQC_STATUS_INTERNAL_ERROR && x == record);
    s = good;
  };
  s.external_bound.workspace_bytes = budget + 1;
  reject();
  s.external_bound.pivot = 1;
  reject();
  s.external_bound.lower = 1.;
  reject();
  s.external_bound.rounding = NAN;
  reject();
  s.total_rotation_dim++;
  reject();
  s.status = OrbitalStabilityStatus::Unstable;
  reject();
  s.full_space_certified = true;
  reject();
  const auto first = rep;
  audit(s.external_bound.workspace_bytes - 1);
  assert(get(&rep, 15, x.data()) == 0 && x[0] == 2 && x[8] == 0.);
  energies.back() = -1.;
  audit(budget);
  assert(get(&rep, 15, x.data()) == 0 && x[0] == 4 && x[4] > 0 && x[8] == 0.);
  assert(get(&first, 15, x.data()) == 0 && x == record);
  puts(
      "PASS original status, full-space report, bad budget, negative direction, unchanged output "
      "and report isolation");
}
