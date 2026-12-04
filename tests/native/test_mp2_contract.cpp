#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cc/reference_input.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/cuda_derivative.hpp"
#include "posthf/mp2_cpu_generated.hpp"
#include "posthf/mp2_derivative.hpp"
#include "posthf/mp2_derivative_common.hpp"
#include "posthf/mp2_energy.hpp"
#include "posthf/mp2_force.hpp"
#include "posthf/mp2_gradient.hpp"
#include "posthf/native_provider.hpp"
#include "scf/interaction_source_view.hpp"
#include "scf/mean_field.hpp"

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class ForwardingInteractionSource final
    : public generativeqc::integrals::ElectronInteractionSource {
 public:
  explicit ForwardingInteractionSource(const generativeqc::posthf::RawSource& source)
      : source_(source) {}

  const generativeqc::core::System& orbital() const override { return source_.orbital(); }
  std::size_t nbf() const override { return source_.nbf(); }
  std::size_t naux() const override { return source_.naux(); }
  std::size_t retained_numeric_bytes() const override { return source_.retained_numeric_bytes(); }
  bool supports(Operator op) const noexcept override { return source_.supports(op); }
  void read(Operator op, const std::array<std::size_t, 4>& begin,
            const std::array<std::size_t, 4>& count, double* out,
            std::size_t elements) const override {
    ++reads_;
    source_.read(op, begin, count, out, elements);
  }
  std::size_t reads() const noexcept { return reads_; }

 private:
  const generativeqc::posthf::RawSource& source_;
  mutable std::size_t reads_{};
};

generativeqc::core::System h2() {
  generativeqc::core::System system;
  system.atoms = {{1, {0, 0, -0.7}}, {1, {0, 0, 0.7}}};
  const std::vector<generativeqc::core::Primitive> primitives{
      {3.42525091, 0.1543289673}, {0.62391373, 0.5353281423}, {0.1688554, 0.4446345422}};
  system.shells = {{0, 0, primitives}, {1, 0, primitives}};
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "H2 setup");
  return system;
}

void generated_equations() {
  for (unsigned tile : {1, 2, 4, 8}) {
    const auto plan = generativeqc::mp2::generated::cpu_plan(tile);
    const auto tile_elements = static_cast<std::size_t>(tile) * tile;
    std::vector<double> g(tile_elements), x(tile_elements), ea(tile), eb(tile);
    for (unsigned a = 0; a < tile; ++a) {
      ea[a] = 0.2 + 0.1 * a;
      eb[a] = 0.3 + 0.2 * a;
      for (unsigned b = 0; b < tile; ++b) {
        g[a * tile + b] = 0.02 * (1 + a + 2 * b);
        x[a * tile + b] = 0.01 * (2 + 3 * a + b);
      }
    }
    double expected[2]{}, actual[2]{};
    // Independent coordinate loops, not the generated reduction/CPU interpreter.
    for (unsigned a = 0; a < tile; ++a)
      for (unsigned b = 0; b < tile; ++b) {
        const auto q = a * tile + b;
        const double d = -0.8 - 0.5 - ea[a] - eb[b];
        expected[0] += g[q] * g[q] / d;
        expected[1] += g[q] * (g[q] - x[q]) / d;
      }
    plan.run(g.data(), x.data(), -0.8, -0.5, ea.data(), eb.data(), actual);
    for (unsigned k = 0; k < 2; ++k)
      require(std::abs(actual[k] - expected[k]) < 1e-12, "native TensorIR OS/SS factors");
  }
}

void provider_and_reference() {
  const auto system = h2();
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-11;
  options.reference_memory_budget_bytes = 256ULL << 20;
  auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference && hf.forces.empty(), "bounded reference owns no HF forces");
  const auto& ref = *hf.reference;
  const auto common = ref.electronic_reference();
  require(generativeqc::core::electronic_reference_shape_valid(common),
          "RHF common electronic reference shape");
  require(common.restricted() && common.basis_functions == ref.nbf &&
              common.channels[0].occupied == ref.nocc &&
              common.channels[0].coefficients.data() == ref.coefficients.data(),
          "RHF common electronic reference copied or changed orbital ownership");
  const auto cc_input = generativeqc::cc::prepare_canonical_reference_input(common);
  require(cc_input.basis_functions == ref.nbf && cc_input.occupied == ref.nocc &&
              cc_input.virtuals == ref.nbf - ref.nocc &&
              cc_input.orbital_energies.data() == ref.orbital_energies.data() &&
              cc_input.reference_energy == ref.energy,
          "RCCSD adapter copied or changed canonical RHF reference inputs");
  for (std::size_t p = 0; p < ref.nbf; ++p)
    for (std::size_t q = 0; q < ref.nbf; ++q)
      require(std::abs(cc_input.fock_mo[p * ref.nbf + q] -
                       (p == q ? ref.orbital_energies[p] : 0.0)) < 1e-8,
              "RCCSD canonical reference changed MO Fock algebra");
  generativeqc::posthf::RawSource source(system);
  generativeqc::posthf::NativeBlockProvider provider(source, ref, 256ULL << 20, 1);
  const generativeqc::posthf::MOSlots slots{{{1, 0}, {0, 1}, {1, 0}, {0, 1}}};
  const auto values = provider.get(slots);
  generativeqc::posthf::RawSource source_with_auxiliary(system, &system);
  const auto source_and_auxiliary_bytes = generativeqc::posthf::checked_add(
      generativeqc::posthf::source_capacity(source_with_auxiliary.orbital()),
      generativeqc::posthf::source_capacity(source_with_auxiliary.auxiliary()));
  require(source_with_auxiliary.retained_numeric_bytes() >= source_and_auxiliary_bytes,
          "shared raw source omitted its retained auxiliary basis");
  generativeqc::posthf::NativeBlockProvider auxiliary_provider(source_with_auxiliary, ref,
                                                               256ULL << 20, 1);
  require(auxiliary_provider.source_bytes() >= source_and_auxiliary_bytes,
          "MO provider omitted the auxiliary source from endpoint memory admission");
  ForwardingInteractionSource generic_source(source);
  generativeqc::posthf::NativeBlockProvider generic_provider(generic_source, ref, 256ULL << 20, 1);
  require(generic_provider.get(slots) == values,
          "native MO provider still depends on the concrete RawSource type");

  auto exact_spec = generativeqc::scf::make_hf_fock_spec(
      generativeqc::scf::FockSpin::Restricted, generativeqc::scf::FockApproximation::Exact);
  exact_spec.derivative_order = 0;
  generativeqc::scf::PreparedFockPlan exact_plan(
      system, nullptr,
      generativeqc::scf::resolve_fock_build(exact_spec, generativeqc::scf::FockBackend::Cpu, 0.0));
  generativeqc::scf::PreparedFockInteractionSourceView exact_source(exact_plan);
  require(exact_source.supports(generativeqc::integrals::ElectronInteractionOperator::eri) &&
              !exact_source.supports(generativeqc::integrals::ElectronInteractionOperator::metric),
          "prepared exact source advertised incorrect capabilities");
  require(exact_source.retained_numeric_bytes() == exact_plan.cpu_observation_capacity(),
          "prepared source residency diverged from its owner");
  generativeqc::posthf::NativeBlockProvider exact_provider(exact_source, ref, 256ULL << 20, 1);
  const auto exact_values = exact_provider.get(slots);
  require(exact_values.size() == values.size(), "prepared exact MO block shape changed");
  for (std::size_t q = 0; q < values.size(); ++q)
    require(std::abs(exact_values[q] - values[q]) < 1e-11,
            "prepared exact owner changed the MO block");
  const auto raw_energy =
      generativeqc::mp2::conventional_energy(ref, source, 256ULL << 20, 1e-10, 1, false, 0);
  const auto prepared_energy =
      generativeqc::mp2::conventional_energy(ref, exact_source, 256ULL << 20, 1e-10, 1, false, 0);
  require(std::abs(prepared_energy.opposite_spin - raw_energy.opposite_spin) < 1e-13 &&
              std::abs(prepared_energy.same_spin - raw_energy.same_spin) < 1e-13,
          "prepared exact source changed the conventional MP2 energy");
  require(prepared_energy.provider_work.source_scans == raw_energy.provider_work.source_scans &&
              prepared_energy.provider_work.mo_blocks == raw_energy.provider_work.mo_blocks,
          "prepared exact source changed the conventional MP2 schedule");

  auto df_spec = generativeqc::scf::make_hf_fock_spec(
      generativeqc::scf::FockSpin::Restricted, generativeqc::scf::FockApproximation::DensityFitted);
  df_spec.derivative_order = 0;
  generativeqc::scf::PreparedFockPlan df_plan(
      system, &system,
      generativeqc::scf::resolve_fock_build(df_spec, generativeqc::scf::FockBackend::Cpu));
  generativeqc::scf::PreparedFockInteractionSourceView df_source(df_plan);
  require(
      !df_source.supports(generativeqc::integrals::ElectronInteractionOperator::eri) &&
          df_source.supports(generativeqc::integrals::ElectronInteractionOperator::metric) &&
          df_source.supports(generativeqc::integrals::ElectronInteractionOperator::three_center),
      "prepared DF source advertised incorrect capabilities");
  const auto* fitted = df_plan.cpu_fitted_data();
  require(fitted != nullptr, "prepared DF source lost its CPU resident owner");
  std::vector<double> metric(fitted->raw.metric.size());
  df_source.read(generativeqc::integrals::ElectronInteractionOperator::metric, {0, 0, 0, 0},
                 {fitted->raw.naux, fitted->raw.naux, 1, 1}, metric.data(), metric.size());
  require(metric == fitted->raw.metric, "prepared DF metric view changed resident values");
  std::vector<double> three_center(fitted->raw.three_center.size());
  df_source.read(generativeqc::integrals::ElectronInteractionOperator::three_center, {0, 0, 0, 0},
                 {fitted->raw.nbf, fitted->raw.nbf, fitted->raw.naux, 1}, three_center.data(),
                 three_center.size());
  require(three_center == fitted->raw.three_center,
          "prepared DF three-center view changed resident values");
  std::array<double, 1> sentinel{123.0};
  bool unsupported_rejected = false;
  try {
    df_source.read(generativeqc::integrals::ElectronInteractionOperator::eri, {0, 0, 0, 0},
                   {1, 1, 1, 1}, sentinel.data(), 1);
  } catch (const std::invalid_argument&) {
    unsupported_rejected = true;
  }
  require(unsupported_rejected && sentinel[0] == 123.0,
          "unsupported prepared interaction read modified caller output");
  // The full AO tensor exists only in this deliberately tiny independent
  // eight-loop transform oracle. The native consumer never allocates it.
  const auto oracle = generativeqc::integrals::build_integrals(system);
  auto idx = [](std::size_t a, std::size_t b, std::size_t c, std::size_t d) {
    return ((a * 2 + b) * 2 + c) * 2 + d;
  };
  for (std::size_t p = 0; p < 2; ++p)
    for (std::size_t q = 0; q < 2; ++q)
      for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t s = 0; s < 2; ++s) {
          double expected = 0;
          for (std::size_t u = 0; u < 2; ++u)
            for (std::size_t v = 0; v < 2; ++v)
              for (std::size_t w = 0; w < 2; ++w)
                for (std::size_t x = 0; x < 2; ++x)
                  expected += oracle.eri[idx(u, v, w, x)] * ref.coefficients[2 * u + slots[0][p]] *
                              ref.coefficients[2 * v + slots[1][q]] *
                              ref.coefficients[2 * w + slots[2][r]] *
                              ref.coefficients[2 * x + slots[3][s]];
          require(std::abs(values[idx(p, q, r, s)] - expected) < 1e-11,
                  "native MO index dictionary and permutation");
        }
  auto bad = ref;
  bad.coefficients[0] *= 1.2;
  bool rejected = false;
  try {
    generativeqc::scf::validate_physical_reference(bad);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "nonorthogonal reference was accepted");
  bad = ref;
  bad.density[0] += 0.1;
  rejected = false;
  try {
    generativeqc::scf::validate_physical_reference(bad);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "inconsistent physical density was accepted");
  bad = ref;
  // Finite entries can produce inf/NaN products. Comparison-only validators
  // otherwise accept NaN residuals because each greater-than test is false.
  bad.coefficients.assign(4, std::numeric_limits<double>::max());
  rejected = false;
  try {
    generativeqc::scf::validate_physical_reference(bad);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "overflowing reference validation was accepted");

  // #3528 MO-space Pulay + scale-relative AO guard on ill-conditioned diffuse overlap
  // (cond(S)=1e7): A 2e-8 AO drift in the near-null direction u1 u1^T produces ~2e-20 MO Pulay
  // drift and passes, whereas a real MO-space Pulay perturbation (2e-6 along u0 u0^T) must still be
  // rejected.
  {
    const double s_small = 1.0e-7;
    const double s_a = 1.0 + 0.5 * s_small;
    const double s_b = 1.0 - 0.5 * s_small;
    // S has eigenvalues 2 (along u0 = [1,1]/sqrt(2)) and s_small (along u1 = [1,-1]/sqrt(2)).
    // Normalized columns of C satisfying C^T S C = I are c0 * [1,1] and c1 * [1,-1]:
    //   S*col0 = 2*c0*[1,1] => 4*c0^2 = 1 => c0 = 0.5
    //   S*col1 = s_small*c1*[1,-1] => 2*s_small*c1^2 = 1 => c1 = 1/sqrt(2*s_small).
    const double c0 = 0.5;
    const double c1 = 1.0 / std::sqrt(2.0 * s_small);
    generativeqc::scf::PhysicalReference ill = ref;
    ill.nbf = 2;
    ill.nocc = 1;
    ill.overlap = {s_a, s_b, s_b, s_a};
    ill.coefficients = {c0, c1, c0, -c1};
    ill.orbital_energies = {-60.0, 1.0};
    // D = 2 * C_occ C_occ^T = 0.5 * [[1, 1], [1, 1]] (tr(D S) = 2 * nocc = 2).
    ill.density = {0.5, 0.5, 0.5, 0.5};
    // F = (S C) diag(-60, 1) (S C)^T:
    //   S*col0 = [1, 1] => -60 * [[1,1],[1,1]]
    //   S*col1 = sqrt(s_small/2) * [1, -1] => +0.5*s_small * [[1,-1],[-1,1]].
    const double f_a = -60.0 + 0.5 * s_small;
    const double f_b = -60.0 - 0.5 * s_small;
    ill.fock = {f_a, f_b, f_b, f_a};
    ill.hcore = ill.fock;
    // W_expected = 2 * (-60) * C_occ C_occ^T = -30 * [[1,1],[1,1]].
    const double w0 = -30.0;
    const double pert = 2.0e-8;
    ill.weighted_density = {w0 + pert, w0 - pert, w0 - pert, w0 + pert};
    generativeqc::scf::validate_physical_reference(ill);

    // Real MO-space Pulay perturbation (along u0 u0^T) must still fail closed.
    auto bad_pulay = ill;
    bad_pulay.weighted_density = {w0 + 2.0e-6, w0 + 2.0e-6, w0 + 2.0e-6, w0 + 2.0e-6};
    bool pulay_rejected = false;
    try {
      generativeqc::scf::validate_physical_reference(bad_pulay);
    } catch (const std::exception&) {
      pulay_rejected = true;
    }
    require(pulay_rejected, "real MO-space Pulay perturbation must be rejected");
  }
  const auto plan = provider.plan({2, 2, 2, 2});
  require(plan.allocation_bytes == 0 && plan.device_bytes == 0,
          "CPU provider must not claim GPU allocations");

  const generativeqc::posthf::MOSlots second_slots{{{0, 1}, {1, 0}, {0, 1}, {1, 0}}};
  generativeqc::posthf::ProviderWork sequential_work, batched_work;
  const auto sequential_first = provider.get(slots, false, 0, nullptr, &sequential_work);
  const auto sequential_second = provider.get(second_slots, false, 0, nullptr, &sequential_work);
  const auto batched = provider.get_many({slots, second_slots}, false, 0, nullptr, &batched_work);
  require(batched.size() == 2, "native MO batch output count");
  for (std::size_t q = 0; q < sequential_first.size(); ++q)
    require(std::abs(batched[0][q] - sequential_first[q]) < 1e-12,
            "native MO batch first block changed values");
  for (std::size_t q = 0; q < sequential_second.size(); ++q)
    require(std::abs(batched[1][q] - sequential_second[q]) < 1e-12,
            "native MO batch second block changed values");
  require(batched_work.mo_blocks == sequential_work.mo_blocks && batched_work.mo_blocks == 2,
          "native MO batch work did not count transformed blocks");
  require(2 * batched_work.source_reads == sequential_work.source_reads,
          "native MO batch did not reuse AO source reads");
  require(2 * batched_work.source_values == sequential_work.source_values,
          "native MO batch did not reuse AO source values");
  require(batched_work.transform_fmas == sequential_work.transform_fmas,
          "native MO batch changed AO-to-MO transform work");

  const std::array<std::size_t, 4> batch_shape{2, 2, 2, 2};
  const auto cuda_plan = provider.plan(batch_shape, true);
  const auto cpu_common = provider.batch_bytes(batch_shape, 0, false);
  const auto cuda_common = provider.batch_bytes(batch_shape, 0, true);
  const auto cuda_one = provider.batch_bytes(batch_shape, 1, true);
  const auto cuda_two = provider.batch_bytes(batch_shape, 2, true);
  require(cuda_plan.device_bytes >= cuda_plan.aligned_numeric,
          "CUDA batch plan fixed allowance underflow");
  require(cuda_common - cpu_common == cuda_plan.device_bytes - cuda_plan.aligned_numeric,
          "CUDA batch common capacity did not isolate the shared owner");
  require(cuda_one >= cuda_common && cuda_two - cuda_one == cuda_one - cuda_common,
          "CUDA batch request capacity is not additive after the shared owner");
  const auto shared_two_budget = cuda_two;
  generativeqc::posthf::NativeBlockProvider shared_cuda_provider(source, ref, shared_two_budget);
  require(shared_cuda_provider.batch_capacity(batch_shape, true) >= 2,
          "shared CUDA owner capacity was charged once per request");

  require(provider.batch_capacity(batch_shape) >= 2,
          "native MO batch capacity is unexpectedly one");
  const auto single_request_bytes = provider.batch_bytes(batch_shape, 1);
  generativeqc::posthf::NativeBlockProvider tight_provider(source, ref, single_request_bytes, 1);
  require(tight_provider.batch_capacity(batch_shape) == 1,
          "native MO batch capacity ignored the memory budget");
  bool batch_rejected = false;
  try {
    (void)tight_provider.get_many({slots, second_slots});
  } catch (const std::length_error&) {
    batch_rejected = true;
  }
  require(batch_rejected, "native MO batch exceeded the memory budget");
  // Heterogeneous shapes and zero-padded tail columns must keep request order.
  const generativeqc::posthf::MOSlots padded{{{0}, {1, generativeqc::posthf::padded_mo}, {1}, {0}}};
  const std::vector<generativeqc::posthf::MOSlots> mixed{slots, padded, second_slots};
  const auto mixed_values = provider.get_many(mixed);
  for (std::size_t request = 0; request < mixed.size(); ++request) {
    const auto single = provider.get(mixed[request]);
    require(single == mixed_values[request], "heterogeneous MO batch changed values or order");
  }
  std::vector<std::array<std::size_t, 4>> mixed_shapes;
  for (const auto& request : mixed)
    mixed_shapes.push_back(
        {request[0].size(), request[1].size(), request[2].size(), request[3].size()});
  const auto mixed_bytes = provider.batch_bytes(mixed_shapes);
  generativeqc::posthf::NativeBlockProvider exact_mixed(source, ref, mixed_bytes, 1);
  require(exact_mixed.get_many(mixed) == mixed_values,
          "exact heterogeneous batch admission changed the returned blocks");
  generativeqc::posthf::ProviderWork short_work;
  bool short_batch_rejected = false;
  try {
    generativeqc::posthf::NativeBlockProvider short_mixed(source, ref, mixed_bytes - 1, 1);
    (void)short_mixed.get_many(mixed, false, 0, nullptr, &short_work);
  } catch (const std::length_error&) {
    short_batch_rejected = true;
  }
  require(short_batch_rejected && short_work.source_reads == 0,
          "one-byte-short heterogeneous batch traversed the source before admission");
  auto invalid = slots;
  invalid[3][0] = ref.nbf;
  generativeqc::posthf::ProviderWork rejected_work;
  bool invalid_rejected = false;
  try {
    (void)provider.get_many({slots, invalid}, false, 0, nullptr, &rejected_work);
  } catch (const std::invalid_argument&) {
    invalid_rejected = true;
  }
  require(invalid_rejected && rejected_work.source_scans == 0 && rejected_work.source_reads == 0 &&
              rejected_work.mo_blocks == 0,
          "invalid later MO request reached AO traversal or published work");

  bool overflow = false;
  try {
    generativeqc::posthf::numeric_block_plan(1, 0, 0, {SIZE_MAX, 2, 2, 2}, {1, 1, 1, 1}, false);
  } catch (const std::overflow_error&) {
    overflow = true;
  }
  require(overflow, "native capacity overflow was not rejected");

  auto spherical = system;
  spherical.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  spherical.shells[0].angular_momentum = 3;
  const auto cart = generativeqc::molecule::cartesian_ao_count(spherical);
  const auto n = generativeqc::molecule::ao_count(spherical);
  const auto without_eri = generativeqc::posthf::rhf_reference_capacity(spherical, 8, false);
  const auto with_eri = generativeqc::posthf::rhf_reference_capacity(spherical, 8, true);
  require(with_eri - without_eri >= 8 * (2 * cart * cart * cart * cart + n * n * n * n),
          "CPU reference budget omitted simultaneous Cartesian/spherical tensors");
  auto ecp = system;
  ecp.atoms[0].atomic_number = 11;
  ecp.atoms[0].ecp_core = 10;
  ecp.ecp_terms.push_back({0, -1, 2, 0.5, 0.2});
  const auto ecp_workspace = generativeqc::integrals::ecp_workspace_capacity(ecp);
  require(ecp_workspace > 0 && generativeqc::integrals::ecp_workspace_capacity(system) == 0,
          "ECP workspace must be reserved only for an ECP operator");
  require(generativeqc::posthf::rhf_reference_capacity(ecp, 8) >=
              generativeqc::posthf::rhf_reference_capacity(system, 8) + ecp_workspace,
          "correlated reference admission omitted checked ECP staging");
}

/** Shape-only CUDA refusal must reserve ECP grids before a device call.
 * This gate is also executable in CPU builds and performs no SCF/source work. */
void cuda_reference_ecp_budget_admission() {
  class Source final : public generativeqc::integrals::ElectronInteractionSource {
   public:
    generativeqc::core::System system;
    const generativeqc::core::System& orbital() const override { return system; }
    std::size_t nbf() const override { return 2; }
    std::size_t naux() const override { return 0; }
    std::size_t retained_numeric_bytes() const override { return 1024; }
    bool supports(Operator) const noexcept override { return true; }
    void read(Operator, const std::array<std::size_t, 4>&, const std::array<std::size_t, 4>&,
              double*, std::size_t) const override {
      throw std::logic_error("ECP budget refusal evaluated the interaction source");
    }
  } source;
  source.system.atoms = {{12, {0, 0, 0}, 10}};
  source.system.shells = {{0, 0, {{0.8, 1.0}}}, {0, 0, {{0.4, 1.0}}}};
  source.system.ecp_terms = {{0, -1, 2, 0.5, 0.2}};
  generativeqc::hf::PhysicalReference reference;
  reference.nbf = 2;
  reference.nocc = 1;
  reference.orbital_energies = {-0.5, 0.3};
  const auto retained =
      source.retained_numeric_bytes() + reference.orbital_energies.capacity() * sizeof(double);
  generativeqc::response::GmresPlan response;
  response.dimension = 1;
  const auto base = generativeqc::mp2::conventional_gradient_plan(2, 1, retained, response, 1, 3,
                                                                  3 * sizeof(double), 256ULL << 20);
  const auto workspace = generativeqc::integrals::ecp_workspace_capacity(source.system);
  for (const auto budget :
       {base.peak_bytes, base.peak_bytes + workspace - 1, base.peak_bytes + workspace}) {
    bool refused = false;
    try {
      (void)generativeqc::mp2::reference_force(reference, source, budget, true, 0);
    } catch (const std::length_error&) {
      refused = true;
    }
    require(refused, "CUDA HF companion omitted ECP staging or accepted zero backend staging");
  }
}

void conventional_energy_batch_fallback_matches() {
  auto system = h2();
  system.shells.push_back({0, 1, {{0.7, 1.0}}});
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "p-shell MP2 fixture normalization");
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-11;
  options.reference_memory_budget_bytes = 256ULL << 20;
  const auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference, "p-shell MP2 reference");
  const auto& ref = *hf.reference;
  generativeqc::posthf::RawSource source(system);
  constexpr unsigned tile = 2;
  const auto kernel = generativeqc::mp2::generated::cpu_plan(tile);
  const auto reserve = kernel.numeric_bytes + 32ULL * tile * tile + 16ULL * tile + 64;
  generativeqc::posthf::NativeBlockProvider widest_provider(source, ref, 256ULL << 20,
                                                            std::numeric_limits<unsigned>::max());
  std::size_t minimum_provider_bytes = std::numeric_limits<std::size_t>::max();
  for (std::size_t axis_tile = 1; axis_tile <= widest_provider.tile_shape()[0]; ++axis_tile) {
    generativeqc::posthf::NativeBlockProvider candidate(source, ref, 256ULL << 20,
                                                        static_cast<unsigned>(axis_tile));
    minimum_provider_bytes =
        std::min(minimum_provider_bytes, candidate.batch_bytes({1, tile, 1, tile}, 1));
  }
  const auto minimum_budget = minimum_provider_bytes + reserve;
  const auto roomy =
      generativeqc::mp2::conventional_energy(ref, source, 256ULL << 20, 1e-10, tile, false, 0);
  const auto tight =
      generativeqc::mp2::conventional_energy(ref, source, minimum_budget, 1e-10, tile, false, 0);
  require(roomy.tiles > 1 && roomy.tiles == tight.tiles, "complete MP2 tile sequence changed");
  require(std::abs(roomy.opposite_spin - tight.opposite_spin) < 1e-13 &&
              std::abs(roomy.same_spin - tight.same_spin) < 1e-13,
          "memory-bounded fallback changed MP2 energy");
  require(roomy.provider_work.source_reads < tight.provider_work.source_reads &&
              roomy.provider_work.transform_fmas <= tight.provider_work.transform_fmas,
          "source-tile scheduling did not reduce provider work");
  require(tight.numeric_capacity_bytes <= minimum_budget, "tight numeric budget exceeded");
  bool rejected = false;
  try {
    (void)generativeqc::mp2::conventional_energy(ref, source, minimum_budget - 1, 1e-10, tile,
                                                 false, 0);
  } catch (const std::length_error&) {
    rejected = true;
  }
  require(rejected, "one-byte-below the minimum source-tile budget was accepted");
}

void provider_cross_shell_tiles() {
  // A five-AO s/p basis distinguishes shell width (3) from the molecular AO
  // domain (5), and tile width 4 exercises a tail crossing shell boundaries.
  auto system = h2();
  system.shells.push_back({0, 1, {{0.7, 1.0}}});
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "cross-shell provider fixture normalization");
  generativeqc::posthf::RawSource source(system);
  generativeqc::hf::PhysicalReference ref;
  const auto n = source.nbf();
  ref.nbf = n;
  ref.nocc = 2;
  ref.coefficients.resize(n * n);
  for (std::size_t i = 0; i < n * n; ++i)
    ref.coefficients[i] = std::sin(static_cast<double>(i + 1)) / 3.0;
  const generativeqc::posthf::MOSlots slots{{{0, 2}, {4, 1, 3}, {2, 0}, {3, 1}}};
  const std::array<std::size_t, 4> shape{2, 3, 2, 2};
  std::vector<double> ao(n * n * n * n), expected(24);
  source.read(generativeqc::integrals::ElectronInteractionOperator::eri, {0, 0, 0, 0}, {n, n, n, n},
              ao.data(), ao.size());
  // Independent full-coordinate contraction, without cyclic staged GEMMs.
  for (std::size_t a = 0; a < shape[0]; ++a)
    for (std::size_t b = 0; b < shape[1]; ++b)
      for (std::size_t c = 0; c < shape[2]; ++c)
        for (std::size_t d = 0; d < shape[3]; ++d)
          for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
              for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = 0; l < n; ++l)
                  expected[((a * shape[1] + b) * shape[2] + c) * shape[3] + d] +=
                      ao[((i * n + j) * n + k) * n + l] * ref.coefficients[i * n + slots[0][a]] *
                      ref.coefficients[j * n + slots[1][b]] *
                      ref.coefficients[k * n + slots[2][c]] * ref.coefficients[l * n + slots[3][d]];
  using generativeqc::posthf::AOTileDomain;
  using generativeqc::posthf::NativeBlockProvider;
  NativeBlockProvider legacy(source, ref, 256ULL << 20, 5);
  require(legacy.tile_shape()[0] == 3, "existing shell-bounded admission changed");
  for (unsigned tile : {1, 2, 3, 4, 5}) {
    NativeBlockProvider provider(source, ref, 256ULL << 20, tile, AOTileDomain::Basis);
    require(provider.tile_shape()[0] == tile, "molecular tile was clipped to a shell");
    const auto admitted = provider.batch_bytes(shape, 1);
    NativeBlockProvider exact(source, ref, admitted, tile, AOTileDomain::Basis);
    generativeqc::posthf::ProviderWork work{};
    const auto values = exact.get(slots, false, 0, nullptr, &work);
    for (std::size_t i = 0; i < expected.size(); ++i)
      require(std::abs(values[i] - expected[i]) < 1e-11,
              "cross-shell transform differs from independent dense contraction");
    const auto axis_reads = (n + tile - 1) / tile;
    require(work.source_scans == 1 &&
                work.source_reads == axis_reads * axis_reads * axis_reads * axis_reads &&
                work.source_values == ao.size(),
            "cross-shell transform source census disagrees with its tile domain");
    bool rejected = false;
    generativeqc::posthf::ProviderWork rejected_work{};
    try {
      NativeBlockProvider short_plan(source, ref, admitted - 1, tile, AOTileDomain::Basis);
      (void)short_plan.get(slots, false, 0, nullptr, &rejected_work);
    } catch (const std::length_error&) {
      rejected = true;
    }
    require(rejected && rejected_work.source_reads == 0,
            "short cross-shell budget performed numerical source work");
  }
}

void conventional_energy_reuses_ao_scans() {
  const auto system = h2();
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-11;
  options.reference_memory_budget_bytes = 256ULL << 20;
  const auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference, "batched MP2 energy reference");
  generativeqc::posthf::RawSource source(system);
  const auto energy = generativeqc::mp2::conventional_energy(*hf.reference, source, 256ULL << 20,
                                                             1e-10, 1, false, 0);
  require(energy.tiles == 1 && energy.provider_work.mo_blocks == 2 &&
              energy.provider_work.source_scans == 1,
          "batched MP2 energy request/source-scan count");
  std::size_t full_ao_values = 1;
  for (unsigned k = 0; k < 4; ++k) full_ao_values *= hf.reference->nbf;
  require(energy.provider_work.source_values == full_ao_values,
          "batched MP2 energy rescanned the AO tensor");
  require(energy.provider_work.source_reads == full_ao_values,
          "batched MP2 energy source-read count changed unexpectedly");
  generativeqc::posthf::NativeBlockProvider provider(source, *hf.reference, 256ULL << 20);
  const auto ovov = provider.get({{{0}, {1}, {0}, {1}}});
  ForwardingInteractionSource unread_source(source);
  const auto borrowed = generativeqc::mp2::conventional_energy(
      *hf.reference, unread_source, 256ULL << 20, 1e-10, 1, false, 0, ovov);
  require(std::abs(borrowed.opposite_spin - energy.opposite_spin) < 1e-14 &&
              std::abs(borrowed.same_spin - energy.same_spin) < 1e-14 &&
              unread_source.reads() == 0 && borrowed.provider_work.source_values == 0,
          "borrowed OVOV energy changed MP2 algebra or regenerated AO integrals");
  const auto tight = generativeqc::mp2::conventional_energy(
      *hf.reference, unread_source, borrowed.numeric_capacity_bytes, 1e-10, 1, false, 0, ovov);
  require(tight.opposite_spin == borrowed.opposite_spin,
          "borrowed energy unnecessarily reserved an AO provider workspace");
  bool short_rejected = false;
  try {
    (void)generativeqc::mp2::conventional_energy(*hf.reference, unread_source,
                                                 borrowed.numeric_capacity_bytes - 1, 1e-10, 1,
                                                 false, 0, ovov);
  } catch (const std::length_error&) {
    short_rejected = true;
  }
  require(short_rejected && unread_source.reads() == 0,
          "borrowed energy accepted a short budget or traversed the AO source");
  auto retained_reference = *hf.reference;
  const auto before_reserve = generativeqc::mp2::conventional_energy(
      retained_reference, unread_source, 256ULL << 20, 1e-10, 1, false, 0, ovov);
  const auto old_capacity = retained_reference.weighted_density.capacity();
  retained_reference.weighted_density.reserve(old_capacity + 17);
  const auto after_reserve = generativeqc::mp2::conventional_energy(
      retained_reference, unread_source, 256ULL << 20, 1e-10, 1, false, 0, ovov);
  require(after_reserve.numeric_capacity_bytes - before_reserve.numeric_capacity_bytes ==
              (retained_reference.weighted_density.capacity() - old_capacity) * sizeof(double),
          "borrowed energy omitted a retained reference allocation from admission");
}

void shell_local_weighted_eri_derivative() {
  const auto system = h2();
  const auto oracle = generativeqc::integrals::build_integrals(system);
  const std::array<std::size_t, 4> shells{0, 1, 0, 1};
  const std::array<double, 1> weights{0.37};
  const auto center =
      generativeqc::integrals::contract_weighted_eri_shell_derivative(system, shells, weights);
  std::array<double, 6> scattered{};
  for (std::size_t slot = 0; slot < 4; ++slot)
    for (std::size_t axis = 0; axis < 3; ++axis)
      scattered[3 * system.shells[shells[slot]].atom_index + axis] += center[3 * slot + axis];
  const auto eri = ((0 * 2 + 1) * 2 + 0) * 2 + 1;
  for (std::size_t coordinate = 0; coordinate < scattered.size(); ++coordinate) {
    const double expected = weights[0] * oracle.eri_derivative[coordinate * 16 + eri];
    require(std::abs(scattered[coordinate] - expected) < 1e-11,
            "shell-local weighted ERI derivative differs from dense oracle");
  }
}

void cuda_shell_derivative_budget_failure_is_transactional() {
  const auto system = h2();
  const std::array<std::size_t, 4> shells{0, 1, 0, 1};
  const std::array<double, 1> weights{0.37};
  std::array<double, 12> center{};
  center.fill(123.0);
  std::string detail;
  // Reject before device execution: a nonzero one-byte budget cannot hold
  // even the fixed staging state. A valid request can succeed on GPU hosts,
  // so device availability must not determine this negative-path contract.
  const auto status = generativeqc::posthf::contract_weighted_eri_shell_derivative_cuda(
      0, system, shells, weights, 1, center, detail);
#if GENERATIVEQC_HAS_CUDA
  require(status == GENERATIVEQC_STATUS_OUT_OF_MEMORY,
          "CUDA derivative accepted an insufficient staging budget");
#else
  require(status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CPU build lost CUDA stub status");
#endif
  require(std::all_of(center.begin(), center.end(), [](double value) { return value == 123.0; }),
          "failed CUDA shell derivative modified caller output");
}

/** Independent dense/value oracles cover normalization, spherical transforms
 * and repeated physical centers; channel fusion must not change summation. */
void shared_shell_derivative_channels() {
  for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL}) {
    generativeqc::core::System system;
    system.atoms = {{1, {0.1, -0.2, -0.7}}, {1, {-0.3, 0.15, 0.7}}};
    system.shells = {{0, 2, {{0.8, 1.0}}}, {1, 0, {{0.6, 1.0}}}};
    system.basis_representation = representation;
    std::string detail;
    require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "shared derivative angular fixture is invalid");
    const auto shell_size = generativeqc::molecule::ao_expansions(2, representation).size();
    const auto nbf = shell_size + 1;
    const auto quartet_size = shell_size * shell_size;
    std::vector<double> first(quartet_size), second(quartet_size), zeros(quartet_size);
    for (std::size_t index = 0; index < quartet_size; ++index) {
      first[index] = 0.03 * static_cast<double>(index + 1);
      second[index] = -0.02 * static_cast<double>(quartet_size - index);
    }
    const std::array<std::size_t, 4> shells{0, 1, 0, 1};
    const std::array<std::span<const double>, 3> channels{first, second, zeros};
    require(generativeqc::integrals::supports_packaged_cpu_eri_shell_derivatives(system, shells) ==
                generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives(),
            "compiled derivative capability does not cover valid d/s components");
    std::uint64_t shared_evaluations = 0;
    const auto shared = generativeqc::integrals::contract_weighted_eri_shell_derivatives(
        system, shells, channels, &shared_evaluations);
    if (generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives()) {
      std::uint64_t packaged_evaluations = 0;
      const auto packaged = generativeqc::integrals::contract_weighted_eri_shell_derivatives(
          system, shells, channels, &packaged_evaluations,
          generativeqc::integrals::WeightedEriDerivativeExecution::PackagedCpu);
      require(packaged_evaluations == shared_evaluations,
              "packaged channel fusion changed primitive work");
      for (std::size_t channel = 0; channel < channels.size(); ++channel)
        for (std::size_t coordinate = 0; coordinate < 12; ++coordinate)
          require(std::abs(packaged[channel][coordinate] - shared[channel][coordinate]) < 2e-11,
                  "packaged derivative differs from independent reference recurrence");
    }
    std::uint64_t single_evaluations = 0;
    const std::array<std::span<const double>, 1> single{first};
    (void)generativeqc::integrals::contract_weighted_eri_shell_derivatives(system, shells, single,
                                                                           &single_evaluations);
    require(shared_evaluations > 0 && shared_evaluations == single_evaluations,
            "channel fusion repeated the primitive recurrence");
    const auto oracle = generativeqc::integrals::build_integrals(system);
    const auto molecular_quartets = nbf * nbf * nbf * nbf;
    for (std::size_t channel = 0; channel < channels.size(); ++channel) {
      const auto separate = generativeqc::integrals::contract_weighted_eri_shell_derivative(
          system, shells, channels[channel]);
      require(shared[channel] == separate, "channel fusion changed the accumulation order");
      std::array<double, 6> scattered{};
      for (std::size_t slot = 0; slot < shells.size(); ++slot)
        for (std::size_t axis = 0; axis < 3; ++axis)
          scattered[3 * system.shells[shells[slot]].atom_index + axis] +=
              shared[channel][3 * slot + axis];
      for (std::size_t coordinate = 0; coordinate < scattered.size(); ++coordinate) {
        double expected = 0.0;
        for (std::size_t first_ao = 0; first_ao < shell_size; ++first_ao)
          for (std::size_t third_ao = 0; third_ao < shell_size; ++third_ao) {
            const auto index = ((first_ao * nbf + shell_size) * nbf + third_ao) * nbf + shell_size;
            expected += channels[channel][first_ao * shell_size + third_ao] *
                        oracle.eri_derivative[coordinate * molecular_quartets + index];
          }
        require(std::abs(scattered[coordinate] - expected) < 2e-11,
                "shared angular derivative differs from dense oracle");
      }
      auto positive = system, negative = system;
      constexpr double step = 1e-5;
      positive.atoms[0].position[0] += step;
      negative.atoms[0].position[0] -= step;
      const auto plus = generativeqc::integrals::build_integrals(positive, false);
      const auto minus = generativeqc::integrals::build_integrals(negative, false);
      double finite_difference = 0.0;
      for (std::size_t first_ao = 0; first_ao < shell_size; ++first_ao)
        for (std::size_t third_ao = 0; third_ao < shell_size; ++third_ao) {
          const auto index = ((first_ao * nbf + shell_size) * nbf + third_ao) * nbf + shell_size;
          finite_difference += channels[channel][first_ao * shell_size + third_ao] *
                               (plus.eri[index] - minus.eri[index]) / (2 * step);
        }
      require(std::abs(scattered[0] - finite_difference) < 2e-8,
              "shared angular derivative differs from displaced value oracle");
    }
    const std::array<std::span<const double>, 1> zero_channel{zeros};
    require(generativeqc::integrals::contract_weighted_eri_shell_derivatives(
                system, shells, zero_channel, &single_evaluations)[0] == std::array<double, 12>{} &&
                single_evaluations == 0,
            "zero channel submitted primitive work");
    const auto reject = [&](std::span<const std::span<const double>> invalid) {
      single_evaluations = 123;
      bool rejected = false;
      try {
        (void)generativeqc::integrals::contract_weighted_eri_shell_derivatives(
            system, shells, invalid, &single_evaluations);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected && single_evaluations == 123,
              "invalid channel published a partial work count");
    };
    reject({});
    const std::array<std::span<const double>, 1> malformed{
        std::span(first).first(quartet_size - 1)};
    reject(malformed);
    first[0] = std::numeric_limits<double>::quiet_NaN();
    reject(single);
  }
}

/** Sparse f-shell weights test independent recurrence/slot and spin-neutral
 * channel reuse without allocating a molecular rank-four derivative tensor. */
void generated_f_shell_derivative_channels() {
  if (!generativeqc::integrals::has_packaged_cpu_eri_shell_derivatives()) return;
  for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL})
    for (const auto angular : {std::array<unsigned, 4>{3, 1, 2, 0}, {3, 3, 3, 3}}) {
      generativeqc::core::System system;
      system.atoms = {{1, {0.1, -0.2, -0.7}},
                      {1, {-0.3, 0.15, 0.7}},
                      {1, {0.4, 0.6, -0.2}},
                      {1, {-0.5, 0.3, 0.1}}};
      system.basis_representation = representation;
      std::size_t count = 1;
      for (std::size_t slot = 0; slot < angular.size(); ++slot) {
        system.shells.push_back(
            {static_cast<unsigned>(slot), angular[slot], {{0.5 + 0.1 * slot, 1.0}}});
        count *= generativeqc::molecule::ao_expansions(angular[slot], representation).size();
      }
      std::string detail;
      require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              "generated f-shell fixture normalization failed");
      const std::array<std::size_t, 4> shells{0, 1, 2, 3};
      require(generativeqc::integrals::supports_packaged_cpu_eri_shell_derivatives(system, shells),
              "compiled derivative capability does not cover f components");
      std::vector<double> first(count), second(count), zeros(count);
      first.front() = 0.37;
      first.back() = -0.21;
      first[count / 2] = 0.08;
      second.front() = -0.13;
      second[count / 3] = 0.11;
      const std::array<std::span<const double>, 3> channels{first, second, zeros};
      std::uint64_t reference_visits = 0, generated_visits = 0;
      const auto reference = generativeqc::integrals::contract_weighted_eri_shell_derivatives(
          system, shells, channels, &reference_visits);
      const auto generated = generativeqc::integrals::contract_weighted_eri_shell_derivatives(
          system, shells, channels, &generated_visits,
          generativeqc::integrals::WeightedEriDerivativeExecution::PackagedCpu);
      require(reference_visits > 0 && generated_visits >= reference_visits &&
                  generated_visits <= 3 * reference_visits,
              "f-shell channel fusion repeated directional primitive work");
      for (std::size_t channel = 0; channel < channels.size(); ++channel)
        for (std::size_t coordinate = 0; coordinate < 12; ++coordinate)
          require(std::abs(generated[channel][coordinate] - reference[channel][coordinate]) < 2e-10,
                  "generated f-shell derivative differs from independent recurrence");
    }
}

/** Contracted signed channels retain the independent Jet recurrence control,
 * including coincident slots and diffuse/tight exponents through f shells. */
void contracted_packaged_derivative_channels() {
  using namespace generativeqc;
  if (!integrals::has_packaged_cpu_eri_shell_derivatives()) return;
  for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN, GENERATIVEQC_BASIS_SPHERICAL})
    for (const auto angular : {std::array<unsigned, 4>{2, 1, 0, 0}, {3, 1, 0, 0}})
      for (unsigned geometry = 0; geometry < 3; ++geometry) {
        core::System system;
        system.atoms = {{1, {0.13, -0.31, 0.24}},
                        {1, {-0.43, 0.27, 0.51}},
                        {1, {0.68, -0.14, -0.22}},
                        {1, {-0.21, 0.48, -0.63}}};
        system.basis_representation = representation;
        if (geometry == 1) {
          system.atoms[1].position = system.atoms[0].position;
          system.atoms[3].position = system.atoms[2].position;
        }
        if (geometry == 2)
          for (auto& atom : system.atoms)
            for (auto& coordinate : atom.position) coordinate *= 17;
        std::size_t count = 1;
        constexpr std::array<double, 4> diffuse_tight{0.02, 0.7, 15.0, 0.03};
        for (std::size_t slot = 0; slot < angular.size(); ++slot) {
          const auto exponent = geometry == 2 ? diffuse_tight[slot] : 0.6 + 0.1 * slot;
          system.shells.push_back({static_cast<unsigned>(slot),
                                   angular[slot],
                                   {{exponent, 0.85}, {1.7 * exponent, -0.18}}});
          count *= molecule::ao_expansions(angular[slot], representation).size();
        }
        std::string detail;
        require(molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
                "contracted derivative fixture normalization failed");
        std::vector<double> first(count), second(count), zeros(count);
        first.front() = 0.37;
        first.back() = -0.21;
        first[count / 2] = 0.08;
        second.front() = -0.13;
        second[count / 3] = 0.11;
        const std::array<std::span<const double>, 3> channels{first, second, zeros};
        constexpr std::array<std::size_t, 4> shells{0, 1, 2, 3};
        std::uint64_t reference_visits = 0, packaged_visits = 0;
        const auto reference = integrals::contract_weighted_eri_shell_derivatives(
            system, shells, channels, &reference_visits);
        const auto actual = integrals::contract_weighted_eri_shell_derivatives(
            system, shells, channels, &packaged_visits,
            integrals::WeightedEriDerivativeExecution::PackagedCpu);
        require(reference_visits > 0 && packaged_visits >= reference_visits &&
                    packaged_visits <= 3 * reference_visits,
                "contracted derivative changed semantic primitive work");
        for (std::size_t channel = 0; channel < channels.size(); ++channel)
          for (std::size_t coordinate = 0; coordinate < 12; ++coordinate)
            require(std::abs(actual[channel][coordinate] - reference[channel][coordinate]) <
                        2e-10 * (1 + std::abs(reference[channel][coordinate])),
                    "contracted packaged derivative differs from independent recurrence");
        require(actual.back() == std::array<double, 12>{},
                "zero channel acquired a derivative from another channel");
      }
}

/** The packaged callable exposes no primal. Its zero primal must still reject
 * overflow in external coefficient products, even at an all-zero gradient. */
void packaged_zero_primal_overflow_is_transactional() {
  using namespace generativeqc;
  if (!integrals::has_packaged_cpu_eri_shell_derivatives()) return;
  core::System system;
  system.atoms = {{1, {0.0, 0.0, 0.0}}};
  for (unsigned shell = 0; shell < 4; ++shell)
    system.shells.push_back({0, 0, {{0.6, std::numeric_limits<double>::max()}}});
  constexpr std::array<std::size_t, 4> shells{0, 1, 2, 3};
  const std::array<double, 1> weight{1.0};
  const std::array<std::span<const double>, 1> channels{weight};
  std::uint64_t evaluations = 123;
  bool rejected = false;
  try {
    (void)integrals::contract_weighted_eri_shell_derivatives(
        system, shells, channels, &evaluations,
        integrals::WeightedEriDerivativeExecution::PackagedCpu);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected && evaluations == 123,
          "nonfinite coefficient contraction published a partial result or count");
}

/** Unsupported artifacts remain explicit errors, while the MP2 consumer keeps
 * its bounded reference route. This is a cotangent contract, not an SCF oracle. */
void unsupported_packaged_derivative_preserves_reference_consumer() {
  auto system = h2();
  const std::array<std::size_t, 4> shells{0, 1, 1, 1};
  auto invalid = shells;
  invalid[0] = system.shells.size();
  require(!generativeqc::integrals::supports_packaged_cpu_eri_shell_derivatives(system, invalid),
          "compiled derivative capability accepted an invalid shell index");
  system.shells[0] = {0, 4, {{0.8, 1.0}}};
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(system, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "reference derivative fallback fixture is invalid");
  require(!generativeqc::integrals::supports_packaged_cpu_eri_shell_derivatives(system, shells),
          "compiled derivative capability claims unqualified g components");
  const auto count = generativeqc::molecule::ao_expansions(4, system.basis_representation).size();
  std::vector<double> local(count, 0.37);
  const std::array<std::span<const double>, 1> channels{local};
  std::uint64_t evaluations = 123;
  bool rejected = false;
  try {
    (void)generativeqc::integrals::contract_weighted_eri_shell_derivatives(
        system, shells, channels, &evaluations,
        generativeqc::integrals::WeightedEriDerivativeExecution::PackagedCpu);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && evaluations == 123,
          "unsupported explicit derivative execution fell back or published work");

  const auto orbitals = generativeqc::molecule::ao_count(system);
  generativeqc::hf::PhysicalReference reference;
  reference.nbf = orbitals;
  reference.nocc = 1;
  reference.coefficients.resize(orbitals * orbitals);
  for (std::size_t orbital = 0; orbital < orbitals; ++orbital)
    reference.coefficients[orbital * orbitals + orbital] = 1.0;
  generativeqc::mp2::LagrangianWeights weights;
  weights.orbitals = orbitals;
  weights.occupied = reference.nocc;
  weights.one_electron.resize(orbitals * orbitals);
  weights.overlap.resize(orbitals * orbitals);
  weights.two_electron.resize(orbitals * orbitals * orbitals * orbitals);
  weights.two_electron[orbitals * orbitals * orbitals - 1] = 0.37;
  const auto expected = generativeqc::mp2::detail::conventional_derivative(
      system, reference, weights,
      [&](auto overlap, auto hcore) {
        return generativeqc::integrals::contract_weighted_one_electron_derivative(system, overlap,
                                                                                  hcore, true);
      },
      [&](const auto& quartet, auto cotangent) {
        return generativeqc::integrals::contract_weighted_eri_shell_derivative(system, quartet,
                                                                               cotangent);
      });
  const auto selected = generativeqc::mp2::conventional_derivative_cpu(system, reference, weights);
  require(selected.size() == expected.size(), "reference fallback gradient shape");
  for (std::size_t coordinate = 0; coordinate < expected.size(); ++coordinate)
    require(std::abs(selected[coordinate] - expected[coordinate]) < 2e-11,
            "unsupported packaged domain changes the reference consumer");
}

void streamed_one_electron_derivative() {
  const auto system = h2();
  const auto oracle = generativeqc::integrals::build_integrals(system, true, false);
  const std::array<double, 4> overlap_weights{0.2, -0.1, 0.3, 0.4};
  const std::array<double, 4> hcore_weights{-0.5, 0.7, -0.2, 0.6};
  const auto derivative = generativeqc::integrals::contract_weighted_one_electron_derivative(
      system, overlap_weights, hcore_weights, true);
  require(derivative.size() == 6, "streamed one-electron derivative shape");
  for (std::size_t coordinate = 0; coordinate < derivative.size(); ++coordinate) {
    double expected = oracle.nuclear_repulsion_derivative[coordinate];
    for (std::size_t element = 0; element < 4; ++element)
      expected += overlap_weights[element] * oracle.overlap_derivative[coordinate * 4 + element] +
                  hcore_weights[element] * oracle.hcore_derivative[coordinate * 4 + element];
    require(std::abs(derivative[coordinate] - expected) < 1e-11,
            "streamed one-electron derivative differs from dense oracle");
  }
}

void conventional_derivative_from_mo_weights(bool with_p_shell) {
  auto system = h2();
  if (with_p_shell) {
    system.shells.push_back({0, 1, {{0.7, 1.0}}});
    std::string detail;
    require(generativeqc::molecule::validate_and_normalize(system, detail) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "s/p derivative fixture normalization");
  }
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-11;
  options.reference_memory_budget_bytes = 256ULL << 20;
  const auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference, "MO derivative reference");
  const auto& ref = *hf.reference;
  const auto n = ref.nbf, n2 = n * n, n4 = n2 * n2;
  generativeqc::mp2::LagrangianWeights weights;
  weights.orbitals = n;
  weights.occupied = ref.nocc;
  weights.one_electron.resize(n2);
  weights.overlap.resize(n2);
  weights.two_electron.resize(n4);
  for (std::size_t i = 0; i < n2; ++i) {
    weights.one_electron[i] = std::sin(static_cast<double>(i + 1));
    weights.overlap[i] = std::cos(static_cast<double>(2 * i + 1));
  }
  // Deliberately asymmetric weights require all eight permutations, including
  // repeated p shells and different shells centered on the same atom.
  for (std::size_t i = 0; i < n4; ++i)
    weights.two_electron[i] = 0.01 * std::sin(static_cast<double>(3 * i + 1));
  std::size_t shell_calls = 0;
  const auto derivative = generativeqc::mp2::detail::conventional_derivative(
      system, ref, weights,
      [&](auto overlap, auto hcore) {
        return generativeqc::integrals::contract_weighted_one_electron_derivative(system, overlap,
                                                                                  hcore, true);
      },
      [&](const auto& shells, auto local) {
        ++shell_calls;
        require(shells[0] >= shells[1] && shells[2] >= shells[3] &&
                    (shells[0] > shells[2] || (shells[0] == shells[2] && shells[1] >= shells[3])),
                "dense derivative revisited a noncanonical shell quartet");
        return generativeqc::integrals::contract_weighted_eri_shell_derivative(system, shells,
                                                                               local);
      });
  const auto pairs = system.shells.size() * (system.shells.size() + 1) / 2;
  require(shell_calls == pairs * (pairs + 1) / 2, "dense derivative canonical work count");

  const auto selected = generativeqc::mp2::conventional_derivative_cpu(system, ref, weights);
  require(selected.size() == derivative.size(), "selected CPU derivative gradient shape");
  for (std::size_t coordinate = 0; coordinate < derivative.size(); ++coordinate)
    require(std::abs(selected[coordinate] - derivative[coordinate]) < 2e-11,
            "selected CPU derivative differs from the independent reference consumer");

  const auto oracle = generativeqc::integrals::build_integrals(system);
  std::vector<double> one_ao(n2), overlap_ao(n2), two_ao(n4);
  auto eri = [n](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
    return ((p * n + q) * n + r) * n + s;
  };

  for (std::size_t u = 0; u < n; ++u)
    for (std::size_t v = 0; v < n; ++v)
      for (std::size_t p = 0; p < n; ++p)
        for (std::size_t q = 0; q < n; ++q) {
          const double pullback = ref.coefficients[n * u + p] * ref.coefficients[n * v + q];
          one_ao[n * u + v] += pullback * weights.one_electron[n * p + q];
          overlap_ao[n * u + v] += pullback * weights.overlap[n * p + q];
        }
  for (std::size_t u = 0; u < n; ++u)
    for (std::size_t v = 0; v < n; ++v)
      for (std::size_t w = 0; w < n; ++w)
        for (std::size_t x = 0; x < n; ++x)
          for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = 0; q < n; ++q)
              for (std::size_t r = 0; r < n; ++r)
                for (std::size_t s = 0; s < n; ++s)
                  two_ao[eri(u, v, w, x)] +=
                      ref.coefficients[n * u + p] * ref.coefficients[n * v + q] *
                      ref.coefficients[n * w + r] * ref.coefficients[n * x + s] *
                      weights.two_electron[eri(p, q, r, s)];
  require(derivative.size() == 6, "conventional derivative shape");
  for (std::size_t coordinate = 0; coordinate < derivative.size(); ++coordinate) {
    double expected = oracle.nuclear_repulsion_derivative[coordinate];
    for (std::size_t element = 0; element < n2; ++element)
      expected += one_ao[element] * oracle.hcore_derivative[coordinate * n2 + element] +
                  overlap_ao[element] * oracle.overlap_derivative[coordinate * n2 + element];
    for (std::size_t element = 0; element < n4; ++element)
      expected += two_ao[element] * oracle.eri_derivative[coordinate * n4 + element];
    require(std::abs(derivative[coordinate] - expected) < 1e-10,
            "conventional MO-weight derivative differs from dense oracle");
  }
  // An additional occupied orbital in the s/p frame exercises inter-orbital
  // exchange. This is a cotangent identity test, not a second physical SCF.
  auto stationary_reference = ref;
  if (with_p_shell) stationary_reference.nocc = 2;
  auto stationary = weights;
  stationary.occupied = stationary_reference.nocc;
  stationary.two_electron.clear();
  auto& factors = stationary.two_electron_factors;
  factors.orbitals = n;
  factors.occupied = stationary.occupied;
  factors.fock.assign(n2, 0.0);
  factors.correlation_iajb.assign(stationary.occupied * stationary.occupied *
                                      (n - stationary.occupied) * (n - stationary.occupied),
                                  0.0);
  for (std::size_t occupied = 0; occupied < stationary.occupied; ++occupied)
    factors.fock[occupied * n + occupied] = 1.0;
  auto dense_stationary = stationary;
  dense_stationary.two_electron.resize(n4);
  for (std::size_t first = 0; first < n; ++first)
    for (std::size_t second = 0; second < n; ++second)
      for (std::size_t third = 0; third < n; ++third)
        for (std::size_t fourth = 0; fourth < n; ++fourth)
          dense_stationary.two_electron[eri(first, second, third, fourth)] =
              generativeqc::mp2::factorized_two_electron_weight(factors, first, second, third,
                                                                fourth);
  const auto contract = [&](const auto& input, auto layout) {
    return generativeqc::mp2::detail::conventional_derivative(
        system, stationary_reference, input,
        [&](auto overlap, auto hcore) {
          return generativeqc::integrals::contract_weighted_one_electron_derivative(system, overlap,
                                                                                    hcore, true);
        },
        [&](const auto& shells, auto local) {
          return generativeqc::integrals::contract_weighted_eri_shell_derivative(system, shells,
                                                                                 local);
        },
        layout);
  };
  using Layout = generativeqc::mp2::detail::FactorizedFirstLayout;
  const auto projected = contract(stationary, Layout::automatic);
  const auto staged = contract(stationary, Layout::staged);
  const auto dense_projected = contract(dense_stationary, Layout::automatic);
  for (std::size_t coordinate = 0; coordinate < projected.size(); ++coordinate)
    require(std::abs(projected[coordinate] - staged[coordinate]) < 2e-11 &&
                std::abs(projected[coordinate] - dense_projected[coordinate]) < 2e-11,
            "stationary AO density products differ from independent MO pullbacks");
  for (std::size_t element = 0; element < factors.fock.size(); ++element)
    factors.fock[element] = 0.03 * std::sin(static_cast<double>(element + 1));
  for (std::size_t element = 0; element < factors.correlation_iajb.size(); ++element)
    factors.correlation_iajb[element] = 0.07 * std::cos(static_cast<double>(element + 2));
  auto dense_correlated = stationary;
  dense_correlated.two_electron.resize(n4);
  for (std::size_t first = 0; first < n; ++first)
    for (std::size_t second = 0; second < n; ++second)
      for (std::size_t third = 0; third < n; ++third)
        for (std::size_t fourth = 0; fourth < n; ++fourth)
          dense_correlated.two_electron[eri(first, second, third, fourth)] =
              generativeqc::mp2::factorized_two_electron_weight(factors, first, second, third,
                                                                fourth);
  const auto correlated_oracle = contract(dense_correlated, Layout::automatic);
  for (const auto layout : {Layout::automatic, Layout::compact, Layout::staged}) {
    const auto correlated = contract(stationary, layout);
    for (std::size_t coordinate = 0; coordinate < correlated.size(); ++coordinate)
      require(std::abs(correlated[coordinate] - correlated_oracle[coordinate]) < 2e-11,
              "factorized canonical/ordered derivative differs from independent dense weights");
  }
#if !GENERATIVEQC_HAS_CUDA
  bool cuda_rejected = false;
  try {
    (void)generativeqc::mp2::conventional_derivative_cuda(system, ref, weights, 0, 1ULL << 20);
  } catch (const std::runtime_error&) {
    cuda_rejected = true;
  }
  require(cuda_rejected, "CPU build accepted a CUDA conventional derivative");
#endif
}

double conventional_total_energy(generativeqc::core::System system) {
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-12;
  options.reference_memory_budget_bytes = 256ULL << 20;
  const auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference, "finite-difference MP2 reference");
  generativeqc::posthf::RawSource source(std::move(system));
  const auto correlation = generativeqc::mp2::conventional_energy(*hf.reference, source,
                                                                  256ULL << 20, 1e-10, 1, false, 0);
  return hf.reference->energy + correlation.opposite_spin + correlation.same_spin;
}

void complete_conventional_force_matches_resolved_energy() {
  const auto system = h2();
  generativeqc::scf::ScfOptions options;
  options.export_physical_reference = true;
  options.compute_forces = false;
  options.screening_tolerance = 0;
  options.energy_tolerance = options.density_tolerance = 1e-12;
  options.reference_memory_budget_bytes = 256ULL << 20;
  const auto hf = generativeqc::scf::run_rhf(system, options);
  require(hf.converged && hf.reference, "analytic MP2 force reference");
  generativeqc::posthf::RawSource source(system);
  generativeqc::response::GmresOptions response;
  response.relative_tolerance = 1e-12;
  response.absolute_tolerance = 1e-13;
  response.restart = 8;
  response.max_iterations = 40;
  response.max_workspace_bytes = 64ULL << 20;
  const auto analytic = generativeqc::mp2::conventional_force_cpu(
      *hf.reference, source, 256ULL << 20, 1e-10, 1e-10, response);
  ForwardingInteractionSource forwarded_source(source);
  const auto forwarded = generativeqc::mp2::conventional_force_cpu(
      *hf.reference, forwarded_source, 256ULL << 20, 1e-10, 1e-10, response);
  require(forwarded.forces == analytic.forces &&
              forwarded.response.residual_norm == analytic.response.residual_norm,
          "complete MP2 force still requires a concrete RawSource owner");
  // A smaller allowance can select another valid source tile. Find actual
  // admission before checking its exact boundary and pre-work rejection.
  std::size_t rejected_budget = 0;
  std::size_t admitted_budget = analytic.planned_endpoint_peak_bytes;
  while (admitted_budget - rejected_budget > 1) {
    const auto budget = rejected_budget + (admitted_budget - rejected_budget) / 2;
    ForwardingInteractionSource candidate_source(source);
    try {
      const auto candidate = generativeqc::mp2::conventional_force_cpu(
          *hf.reference, candidate_source, budget, 1e-10, 1e-10, response);
      require(candidate.planned_endpoint_peak_bytes <= budget && candidate.response.converged(),
              "admitted complete MP2 force exceeds its budget or fails response");
      require(candidate.forces.size() == analytic.forces.size(), "bounded MP2 force shape");
      for (std::size_t coordinate = 0; coordinate < analytic.forces.size(); ++coordinate)
        require(std::abs(candidate.forces[coordinate] - analytic.forces[coordinate]) < 1e-12,
                "bounded source tiling changes complete MP2 forces");
      admitted_budget = budget;
    } catch (const std::length_error&) {
      require(candidate_source.reads() == 0,
              "rejected complete force budget performed source work before admission");
      rejected_budget = budget;
    }
  }
  ForwardingInteractionSource bounded_source(source);
  const auto bounded = generativeqc::mp2::conventional_force_cpu(
      *hf.reference, bounded_source, admitted_budget, 1e-10, 1e-10, response);
  require(bounded.planned_endpoint_peak_bytes <= admitted_budget && bounded_source.reads() > 0,
          "minimum admitted complete force budget did not execute its bounded source");
  require(bounded.forces.size() == analytic.forces.size(), "minimum-budget MP2 force shape");
  for (std::size_t coordinate = 0; coordinate < analytic.forces.size(); ++coordinate)
    require(std::abs(bounded.forces[coordinate] - analytic.forces[coordinate]) < 1e-12,
            "minimum-budget source tiling changes complete MP2 forces");
  ForwardingInteractionSource rejected_source(source);
  bool short_budget_rejected = false;
  try {
    (void)generativeqc::mp2::conventional_force_cpu(*hf.reference, rejected_source,
                                                    admitted_budget - 1, 1e-10, 1e-10, response);
  } catch (const std::length_error&) {
    short_budget_rejected = true;
  }
  require(short_budget_rejected && rejected_source.reads() == 0,
          "one-byte-short complete force budget performed source work before admission");
  require(analytic.response.converged(), "MP2 Z-vector did not converge");
  require(analytic.forces.size() == 6, "MP2 force shape");
  const double step = 1e-4;
  auto plus = system;
  auto minus = system;
  plus.atoms[0].position[2] += step;
  minus.atoms[0].position[2] -= step;
  const double finite =
      (conventional_total_energy(std::move(plus)) - conventional_total_energy(std::move(minus))) /
      (2.0 * step);
  require(std::abs(analytic.forces[2] + finite) < 2e-6,
          "complete conventional MP2 force differs from resolved finite difference");
#if !GENERATIVEQC_HAS_CUDA
  bool cuda_rejected = false;
  try {
    (void)generativeqc::mp2::conventional_force_cuda(*hf.reference, source, 256ULL << 20, 1e-10,
                                                     1e-10, response, 0);
  } catch (const std::runtime_error&) {
    cuda_rejected = true;
  }
  require(cuda_rejected, "CPU build accepted a CUDA conventional force owner");
#endif
}
}  // namespace
int main() {
  try {
    generated_equations();
    provider_and_reference();
    cuda_reference_ecp_budget_admission();
    provider_cross_shell_tiles();
    conventional_energy_reuses_ao_scans();
    conventional_energy_batch_fallback_matches();
    shell_local_weighted_eri_derivative();
    shared_shell_derivative_channels();
    generated_f_shell_derivative_channels();
    contracted_packaged_derivative_channels();
    packaged_zero_primal_overflow_is_transactional();
    unsupported_packaged_derivative_preserves_reference_consumer();
    cuda_shell_derivative_budget_failure_is_transactional();
    streamed_one_electron_derivative();
    conventional_derivative_from_mo_weights(false);
    conventional_derivative_from_mo_weights(true);
    complete_conventional_force_matches_resolved_energy();
    std::cout << "MP2 native contracts passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
