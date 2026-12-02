#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "generativeqc/generativeqc.h"
#include "generativeqc/generativeqc.hpp"
#include "generativeqc/ks_hessian.h"
#include "generativeqc/progressive_hf.h"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void write_vector(const double* data, std::size_t count) {
  std::cout << '[';
  for (std::size_t index = 0; index < count; ++index) {
    if (index) std::cout << ',';
    std::cout << data[index];
  }
  std::cout << ']';
}

void write_matrix(const std::vector<double>& matrix, std::size_t dim) {
  std::cout << '[';
  for (std::size_t row = 0; row < dim; ++row) {
    if (row) std::cout << ',';
    write_vector(matrix.data() + row * dim, dim);
  }
  std::cout << ']';
}

std::unique_ptr<generativeqc_system, decltype(&generativeqc_system_destroy)> create_bundled_system(
    generativeqc_context* context, const generativeqc_atom* atoms, std::size_t atom_count,
    const char* basis, int charge, int multiplicity,
    generativeqc_basis_representation representation) {
  generativeqc_system_descriptor desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.atoms = atoms;
  desc.atom_count = static_cast<std::uint32_t>(atom_count);
  desc.charge = charge;
  desc.multiplicity = multiplicity;
  desc.basis_representation = representation;
  generativeqc_system* raw{};
  require(generativeqc_system_create_bundled(context, &desc, basis, nullptr, &raw) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "bundled system creation failed");
  return {raw, generativeqc_system_destroy};
}

int run_hessian_mode(int argc, char** argv) {
  if (argc != 7) {
    throw std::invalid_argument(
        "expected: hessian <method> <representation> <charge> <multiplicity> <schedule>");
  }
  const std::string method = argv[2];
  const std::string representation = argv[3];
  const int charge = std::stoi(argv[4]);
  const int multiplicity = std::stoi(argv[5]);
  const std::string schedule = argv[6];
  require(representation == "cartesian" || representation == "spherical",
          "representation must be cartesian or spherical");
  require(schedule == "dense" || schedule == "recycled2" || schedule == "recycled3" ||
              schedule == "sequential",
          "unsupported schedule");

  require(generativeqc_ks_hessian_cpu_version_v1() == 1u, "CPU Hessian ABI v1 is not linked");

  const generativeqc_context_descriptor context_desc{sizeof(context_desc), GENERATIVEQC_ABI_VERSION,
                                                     0, GENERATIVEQC_BACKEND_CPU_REFERENCE};
  generativeqc_context* raw_context{};
  require(generativeqc_context_create(&context_desc, &raw_context) == GENERATIVEQC_STATUS_SUCCESS,
          "context creation failed");
  std::unique_ptr<generativeqc_context, decltype(&generativeqc_context_destroy)> context(
      raw_context, generativeqc_context_destroy);

  // Non-axis-aligned H2O geometry in Bohr matching the CLI/Python parity suite.
  const std::array<generativeqc_atom, 3> atoms{{
      {8, 0.02, -0.01, 0.03},
      {1, 0.05, 1.43, 1.11},
      {1, -0.04, -1.41, 1.09},
  }};
  const auto basis_rep =
      representation == "spherical" ? GENERATIVEQC_BASIS_SPHERICAL : GENERATIVEQC_BASIS_CARTESIAN;
  auto system = create_bundled_system(context.get(), atoms.data(), atoms.size(), "sto-3g", charge,
                                      multiplicity, basis_rep);

  const bool is_uks = method.ends_with("-uks");
  auto descriptor = generativeqc::default_method_descriptor(is_uks ? "pbe-uks" : "pbe-rks");
  descriptor.max_iterations = 200;
  descriptor.energy_tolerance = 1e-12;
  descriptor.density_tolerance = 1e-10;
  descriptor.screening_tolerance = 1e-13;
  descriptor.diis_history = 8;
  descriptor.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  descriptor.precision_mode = GENERATIVEQC_PRECISION_FP64;

  generativeqc_ks_options ks_options{};
  ks_options.struct_size = sizeof(ks_options);
  ks_options.abi_version = GENERATIVEQC_ABI_VERSION;
  ks_options.grid_version = 1;
  ks_options.radial_points = 8;
  ks_options.angular_polar = 4;
  ks_options.angular_azimuth = 8;
  ks_options.partition_iterations = 3;
  ks_options.coincident_tolerance = 1e-12;
  ks_options.tile_points = 0;
  ks_options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  ks_options.nonlocal_maximum_bytes = 256ull << 20;
  descriptor.ks_options = &ks_options;

  const generativeqc_named_ks_descriptor named{sizeof(named),
                                               GENERATIVEQC_ABI_VERSION,
                                               method.c_str(),
                                               nullptr,
                                               256ull << 20,
                                               0,
                                               0,
                                               0,
                                               0,
                                               nullptr,
                                               0};
  const generativeqc_system* systems[1]{system.get()};
  generativeqc_batch* raw_batch{};
  require(generativeqc_batch_prepare_named_ks_v1(context.get(), systems, 1, &descriptor, &named,
                                                 GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                                 &raw_batch) == GENERATIVEQC_STATUS_SUCCESS,
          std::string("named KS batch preparation failed: ") +
              generativeqc_context_last_error(context.get()));
  std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> batch(
      raw_batch, generativeqc_batch_destroy);

  const generativeqc_batch_input_descriptor batch_input{sizeof(batch_input),
                                                        GENERATIVEQC_ABI_VERSION, nullptr, 0};
  generativeqc_batch_item_result_descriptor batch_result{};
  batch_result.struct_size = sizeof(batch_result);
  batch_result.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_batch_execute(batch.get(), &batch_input, 1, &batch_result, 1) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "named KS batch execution failed");
  require(batch_result.status == GENERATIVEQC_STATUS_SUCCESS && batch_result.converged != 0,
          "named KS SCF did not converge");

  generativeqc_ks_host_hessian_options_v1 options{};
  require(generativeqc_ks_hessian_cpu_default_options_v1(&options) == GENERATIVEQC_STATUS_SUCCESS,
          "default CPU Hessian options failed");
  options.expected_atoms = atoms.data();
  options.expected_atom_count = atoms.size();
  options.expected_charge = charge;
  options.expected_multiplicity = multiplicity;
  // Match the native CLI default response cap (64 MiB) so SDK and CLI minimum_numeric_bytes agree.
  options.response_bytes = 64ULL << 20;

  std::size_t dense_min_bytes{};
  std::size_t hvp_min_bytes{};
  std::size_t hvp_batch_min_bytes{};
  std::size_t hvp_batch_prepared_min_bytes{};
  require(generativeqc_ks_hessian_cpu_minimum_bytes_v1(context.get(), system.get(), method.c_str(),
                                                       1u, &options, &dense_min_bytes) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "dense minimum bytes query failed");
  require(generativeqc_ks_hessian_cpu_minimum_bytes_v1(context.get(), system.get(), method.c_str(),
                                                       0u, &options, &hvp_min_bytes) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "HVP minimum bytes query failed");
  require(generativeqc_ks_hvp_cpu_batch_minimum_bytes_v1(
              context.get(), system.get(), method.c_str(), 2u, &options, &hvp_batch_min_bytes) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "HVP batch minimum bytes query failed");
  require(generativeqc_ks_hvp_cpu_prepared_minimum_bytes_v1(batch.get(), 0u, 2u, &options,
                                                            &hvp_batch_prepared_min_bytes) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "HVP batch prepared minimum bytes query failed");
  require(hvp_batch_prepared_min_bytes == hvp_batch_min_bytes,
          "prepared and un-prepared HVP batch minimum bytes diverged");

  const std::array<double, 9> dir0{0.02, -0.03, 0.1, -0.04, 0.01, -0.02, 0.02, 0.02, -0.08};
  const std::array<double, 18> dir_pair{0.02,  -0.03, 0.1,  -0.04, 0.01,  -0.02, 0.02, 0.02,  -0.08,
                                        -0.05, 0.04,  0.03, 0.01,  -0.02, -0.06, 0.04, -0.02, 0.03};

  // Verify 1-byte-short refusal preserves caller buffers transactionally.
  auto detail_mentions_reservation = [&]() {
    const char* detail = generativeqc_context_last_error(context.get());
    return detail != nullptr && std::string_view(detail).find("numerical reservation exceeded") !=
                                    std::string_view::npos;
  };
  bool one_byte_short_refused = true;
  {
    auto tight = options;
    tight.numeric_bytes = hvp_min_bytes - 1u;
    std::vector<double> sentinel_out(9u, -123.456);
    generativeqc_ks_host_hessian_receipt_v1 sentinel_rcpt{};
    sentinel_rcpt.struct_size = sizeof(sentinel_rcpt);
    sentinel_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
    sentinel_rcpt.completed_directions = 77u;
    const auto status =
        generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &tight, dir0.data(), dir0.size(),
                                       sentinel_out.data(), sentinel_out.size(), &sentinel_rcpt);
    one_byte_short_refused &=
        (status != GENERATIVEQC_STATUS_SUCCESS) && detail_mentions_reservation();
    one_byte_short_refused &= std::all_of(sentinel_out.begin(), sentinel_out.end(),
                                          [](double v) { return v == -123.456; });
    one_byte_short_refused &= (sentinel_rcpt.completed_directions == 77u);
  }
  {
    auto tight = options;
    tight.numeric_bytes = hvp_batch_min_bytes - 1u;
    std::vector<double> sentinel_out(18u, -456.789);
    generativeqc_ks_host_hessian_receipt_v1 sentinel_rcpt{};
    sentinel_rcpt.struct_size = sizeof(sentinel_rcpt);
    sentinel_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
    sentinel_rcpt.completed_directions = 88u;
    const auto status =
        generativeqc_ks_hvp_cpu_batch_v1(batch.get(), 0u, &tight, dir_pair.data(), dir_pair.size(),
                                         sentinel_out.data(), sentinel_out.size(), &sentinel_rcpt);
    one_byte_short_refused &=
        (status != GENERATIVEQC_STATUS_SUCCESS) && detail_mentions_reservation();
    one_byte_short_refused &= std::all_of(sentinel_out.begin(), sentinel_out.end(),
                                          [](double v) { return v == -456.789; });
    one_byte_short_refused &= (sentinel_rcpt.completed_directions == 88u);
  }
  {
    auto tight = options;
    tight.numeric_bytes = dense_min_bytes - 1u;
    std::vector<double> sentinel_out(81u, -789.123);
    generativeqc_ks_host_hessian_receipt_v1 sentinel_rcpt{};
    sentinel_rcpt.struct_size = sizeof(sentinel_rcpt);
    sentinel_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
    sentinel_rcpt.completed_directions = 99u;
    const auto status =
        generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &tight, nullptr, 0u, sentinel_out.data(),
                                       sentinel_out.size(), &sentinel_rcpt);
    one_byte_short_refused &=
        (status != GENERATIVEQC_STATUS_SUCCESS) && detail_mentions_reservation();
    one_byte_short_refused &= std::all_of(sentinel_out.begin(), sentinel_out.end(),
                                          [](double v) { return v == -789.123; });
    one_byte_short_refused &= (sentinel_rcpt.completed_directions == 99u);
  }
  require(one_byte_short_refused, "1-byte-short derivative admission did not refuse cleanly");

  // Run single HVP, verify receipt reservation >= pre-solve floor, then verify
  // exact reservation admission and 1-byte-short reservation refusal.
  std::vector<double> hvp_out(9u, 0.0);
  generativeqc_ks_host_hessian_receipt_v1 hvp_rcpt{};
  hvp_rcpt.struct_size = sizeof(hvp_rcpt);
  hvp_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &options, dir0.data(), dir0.size(),
                                         hvp_out.data(), hvp_out.size(),
                                         &hvp_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
          std::string("CPU HVP failed: ") + generativeqc_context_last_error(context.get()));
  require(hvp_rcpt.numeric_reservation_bytes >= hvp_min_bytes,
          "HVP reservation was below pre-solve minimum floor");
  {
    auto exact = options;
    exact.numeric_bytes = hvp_rcpt.numeric_reservation_bytes;
    std::vector<double> exact_out(9u, 0.0);
    generativeqc_ks_host_hessian_receipt_v1 exact_rcpt{};
    exact_rcpt.struct_size = sizeof(exact_rcpt);
    exact_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &exact, dir0.data(), dir0.size(),
                                           exact_out.data(), exact_out.size(),
                                           &exact_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
            "exact-reservation CPU HVP failed");
    auto tight = options;
    tight.numeric_bytes = hvp_rcpt.numeric_reservation_bytes - 1u;
    std::vector<double> sentinel_out(9u, -321.654);
    generativeqc_ks_host_hessian_receipt_v1 sentinel_rcpt{};
    sentinel_rcpt.struct_size = sizeof(sentinel_rcpt);
    sentinel_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
    sentinel_rcpt.completed_directions = 66u;
    const auto status =
        generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &tight, dir0.data(), dir0.size(),
                                       sentinel_out.data(), sentinel_out.size(), &sentinel_rcpt);
    one_byte_short_refused &=
        (status != GENERATIVEQC_STATUS_SUCCESS) && detail_mentions_reservation();
    one_byte_short_refused &= std::all_of(sentinel_out.begin(), sentinel_out.end(),
                                          [](double v) { return v == -321.654; });
    one_byte_short_refused &= (sentinel_rcpt.completed_directions == 66u);
  }

  // Multi-direction HVP batch + exact-reservation verification.
  std::vector<double> hvp_batch_out(18u, 0.0);
  generativeqc_ks_host_hessian_receipt_v1 hvp_batch_rcpt{};
  hvp_batch_rcpt.struct_size = sizeof(hvp_batch_rcpt);
  hvp_batch_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_ks_hvp_cpu_batch_v1(
              batch.get(), 0u, &options, dir_pair.data(), dir_pair.size(), hvp_batch_out.data(),
              hvp_batch_out.size(), &hvp_batch_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
          "CPU HVP batch failed");
  require(hvp_batch_rcpt.numeric_reservation_bytes >= hvp_batch_min_bytes,
          "HVP batch reservation was below pre-solve minimum floor");

  // Dense Hessian via requested schedule.
  std::vector<double> matrix_out(81u, 0.0);
  generativeqc_ks_host_hessian_receipt_v1 matrix_rcpt{};
  matrix_rcpt.struct_size = sizeof(matrix_rcpt);
  matrix_rcpt.abi_version = GENERATIVEQC_ABI_VERSION;
  if (schedule == "dense") {
    require(generativeqc_ks_hessian_cpu_v1(batch.get(), 0u, &options, nullptr, 0u,
                                           matrix_out.data(), matrix_out.size(),
                                           &matrix_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
            "CPU dense Hessian failed");
    require(matrix_rcpt.numeric_reservation_bytes >= dense_min_bytes,
            "dense Hessian reservation was below pre-solve minimum floor");
  } else if (schedule == "recycled2" || schedule == "recycled3") {
    const std::size_t block = schedule == "recycled2" ? 2u : 3u;
    require(generativeqc_ks_hessian_cpu_recycled_v1(batch.get(), 0u, &options, block,
                                                    matrix_out.data(), matrix_out.size(),
                                                    &matrix_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
            "CPU recycled Hessian failed");
  } else {
    require(generativeqc_ks_hessian_cpu_sequential_v1(batch.get(), 0u, &options, matrix_out.data(),
                                                      matrix_out.size(),
                                                      &matrix_rcpt) == GENERATIVEQC_STATUS_SUCCESS,
            "CPU sequential Hessian failed");
  }
  require(one_byte_short_refused, "1-byte-short derivative reservation did not refuse cleanly");

  std::cout << std::setprecision(17) << '{' << "\"energy\":" << matrix_rcpt.total_energy
            << ",\"electronic_energy\":" << matrix_rcpt.electronic_energy
            << ",\"d3_energy\":" << matrix_rcpt.d3_energy
            << ",\"dense_min_bytes\":" << dense_min_bytes << ",\"hvp_min_bytes\":" << hvp_min_bytes
            << ",\"hvp_batch_min_bytes\":" << hvp_batch_min_bytes
            << ",\"hvp_batch_prepared_min_bytes\":" << hvp_batch_prepared_min_bytes
            << ",\"one_byte_short_refused\":" << (one_byte_short_refused ? "true" : "false")
            << ",\"matrix\":";
  write_matrix(matrix_out, 9u);
  std::cout << ",\"hvp\":";
  write_vector(hvp_out.data(), hvp_out.size());
  std::cout << ",\"hvp_batch\":[";
  write_vector(hvp_batch_out.data(), 9u);
  std::cout << ',';
  write_vector(hvp_batch_out.data() + 9u, 9u);
  std::cout << "],\"matrix_receipt\":{"
            << "\"completed_directions\":" << matrix_rcpt.completed_directions
            << ",\"raw_symmetry_error\":" << matrix_rcpt.raw_symmetry_error
            << ",\"response_residual_norm\":" << matrix_rcpt.response_residual_norm
            << ",\"d3_pair_visits\":" << matrix_rcpt.d3_pair_visits
            << ",\"numeric_reservation_bytes\":" << matrix_rcpt.numeric_reservation_bytes << '}'
            << ",\"hvp_receipt\":{"
            << "\"completed_directions\":" << hvp_rcpt.completed_directions
            << ",\"response_residual_norm\":" << hvp_rcpt.response_residual_norm
            << ",\"d3_pair_visits\":" << hvp_rcpt.d3_pair_visits << '}'
            << ",\"hvp_batch_receipt\":{"
            << "\"completed_directions\":" << hvp_batch_rcpt.completed_directions
            << ",\"response_residual_norm\":" << hvp_batch_rcpt.response_residual_norm
            << ",\"d3_pair_visits\":" << hvp_batch_rcpt.d3_pair_visits << '}' << "}\n";
  return 0;
}

int run_progressive_hf_mode(int argc, char** argv) {
  if (argc != 4) {
    throw std::invalid_argument("expected: progressive_hf <rhf|uhf> <0|1>");
  }
  const std::string method_name = argv[2];
  const int fitted = std::stoi(argv[3]);
  require(method_name == "rhf" || method_name == "uhf", "method must be rhf or uhf");
  require(fitted == 0 || fitted == 1, "fitted must be 0 or 1");

  const bool is_uhf = method_name == "uhf";
  const auto method = is_uhf ? GENERATIVEQC_METHOD_UHF : GENERATIVEQC_METHOD_RHF;
  const int charge = is_uhf ? 1 : 0;
  const int multiplicity = is_uhf ? 2 : 1;
  const std::size_t spins = is_uhf ? 2u : 1u;

  const generativeqc_context_descriptor ctx_desc{sizeof(ctx_desc), GENERATIVEQC_ABI_VERSION, 0,
                                                 GENERATIVEQC_BACKEND_CPU_REFERENCE};
  generativeqc_context* raw_ctx{};
  require(generativeqc_context_create(&ctx_desc, &raw_ctx) == GENERATIVEQC_STATUS_SUCCESS,
          "context creation failed");
  std::unique_ptr<generativeqc_context, decltype(&generativeqc_context_destroy)> ctx(
      raw_ctx, generativeqc_context_destroy);

  const std::array<generativeqc_atom, 2> atoms{{
      {1, 0.12, -0.09, -0.71},
      {1, -0.08, 0.13, 0.79},
  }};
  const std::array<double, 6> coords{0.12, -0.09, -0.71, -0.08, 0.13, 0.79};

  auto make_system = [&](const char* basis) {
    return create_bundled_system(ctx.get(), atoms.data(), atoms.size(), basis, charge, multiplicity,
                                 GENERATIVEQC_BASIS_SPHERICAL);
  };
  auto source_sys = make_system("sto-3g");
  auto target_sys = make_system("def2-svp");
  // Spherical H2/def2-svp has 2 * (2s + 1p) = 10 AOs.
  const std::size_t nao = 10u;

  auto make_method = [&](bool use_df, int max_iter, double etol, double dtol) {
    generativeqc_method_descriptor desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = GENERATIVEQC_ABI_VERSION;
    desc.method = method;
    desc.max_iterations = max_iter;
    desc.energy_tolerance = etol;
    desc.density_tolerance = dtol;
    desc.diis_history = 8;
    desc.screening_tolerance = 1e-14;
    desc.density_fitting_mode =
        use_df ? GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE : GENERATIVEQC_DENSITY_FITTING_NONE;
    desc.density_fitting_relative_threshold = 1e-10;
    desc.precision_mode = GENERATIVEQC_PRECISION_FP64;
    return desc;
  };
  auto source_method = make_method(false, 25, 1e-7, 1e-6);
  auto target_method = make_method(fitted != 0, 100, 1e-12, 1e-10);

  const generativeqc_hf_fleet_projection_controls_v1 proj_ctrl{
      sizeof(proj_ctrl), GENERATIVEQC_ABI_VERSION, 0u, 0u, 1024u, 256u << 20, 1e-10, 1e-8, 1.0};
  const generativeqc_hf_physical_audit_controls_v1 audit_ctrl{sizeof(audit_ctrl),
                                                              GENERATIVEQC_ABI_VERSION,
                                                              is_uhf ? 1u : 0u,
                                                              fitted != 0 ? 1u : 0u,
                                                              8u,
                                                              0u,
                                                              256u << 20,
                                                              1e-14,
                                                              1e-10};

  std::vector<double> forces(6u, 0.0);
  std::vector<double> density(spins * nao * nao, 0.0);
  std::vector<double> overlap(nao * nao, 0.0);

  generativeqc_progressive_hf_request_v1 req{};
  req.struct_size = sizeof(req);
  req.abi_version = GENERATIVEQC_ABI_VERSION;
  req.flags = GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES |
              GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
  req.source_context = &ctx_desc;
  req.source_system = source_sys.get();
  req.source_method = &source_method;
  req.target_context = &ctx_desc;
  req.target_system = target_sys.get();
  req.target_method = &target_method;
  req.target_coordinates = coords.data();
  req.target_coordinate_count = coords.size();
  req.projection_controls = &proj_ctrl;
  req.audit_controls = &audit_ctrl;
  req.target_forces = forces.data();
  req.target_force_capacity = forces.size();
  req.target_density = density.data();
  req.target_density_capacity = density.size();
  req.audit_overlap = overlap.data();
  req.audit_overlap_capacity = overlap.size();

  generativeqc_progressive_hf_result_v1 res{};
  res.struct_size = sizeof(res);
  res.abi_version = GENERATIVEQC_ABI_VERSION;
  require(generativeqc_progressive_hf_execute_v1(&req, &res) == GENERATIVEQC_STATUS_SUCCESS,
          "progressive HF execution failed");

  std::cout << std::setprecision(17) << '{' << "\"source_energy\":" << res.source.energy
            << ",\"source_iterations\":" << res.source.iterations
            << ",\"source_converged\":" << res.source.converged
            << ",\"target_energy\":" << res.target.energy
            << ",\"target_iterations\":" << res.target.iterations
            << ",\"target_converged\":" << res.target.converged
            << ",\"target_warm_start_used\":" << res.target.warm_start_used
            << ",\"target_warm_start_fallback\":" << res.target.warm_start_fallback
            << ",\"target_forces\":";
  write_vector(forces.data(), forces.size());
  std::cout << ",\"projection_status\":" << res.projection_status
            << ",\"projection_accepted\":" << res.projection_item.accepted
            << ",\"audit_status\":" << res.audit_status << ",\"audit_energy\":" << res.audit_energy
            << ",\"audit_energy_difference\":" << res.audit_energy_difference
            << ",\"audit_maximum_commutator\":" << res.audit_maximum_commutator
            << ",\"audit_rms_commutator\":" << res.audit_rms_commutator
            << ",\"audit_fock_builds\":" << res.audit_fock_builds << ",\"receipt\":["
            << res.receipt[0] << ',' << res.receipt[1] << ']' << "}\n";
  return 0;
}

}  // namespace

/** Installed-header CPU SDK parity probe: compiles against public headers only,
 * with no private headers, Python, or external reference work. */
int main(int argc, char** argv) {
  try {
    require(argc >= 2, "expected mode: hessian | progressive_hf");
    const std::string mode = argv[1];
    if (mode == "hessian") return run_hessian_mode(argc, argv);
    if (mode == "progressive_hf") return run_progressive_hf_mode(argc, argv);
    throw std::invalid_argument("unknown mode: " + mode);
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
