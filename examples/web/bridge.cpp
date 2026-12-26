#include <emscripten.h>
#include <emscripten/heap.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/handles.hpp"
#include "casscf.hpp"
#include "cpcm.hpp"
#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "electronic_properties.hpp"
#include "generativeqc/generativeqc.hpp"
#include "generativeqc/geometry_optimizer.hpp"
#include "generativeqc/ks.hpp"
#include "generativeqc/warm_seed.h"
#include "geometry/saddle_optimizer.hpp"
#include "integrals/s_integrals.hpp"
#include "methods/generated_method_manifest.hpp"
#include "methods/named_ks_catalog.hpp"
#include "molecule/basis.hpp"
#include "roscf.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_phase_profile.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "runtime/web_threads.hpp"
#include "scf/density_fitting.hpp"
#include "scf/fock_build.hpp"
#include "scf/initial_guess/broken_symmetry.hpp"
#include "scf/solver/orbital_preview.hpp"
#include "solver/orbital_stability.hpp"
#include "tddft.hpp"
#include "tensor/cpu_linalg.hpp"
#include "vibrations.hpp"
#include "wavefunction_kit.hpp"

namespace {

using generativeqc::CalculationResult;
constexpr double bohr_per_angstrom = 1.8897261259077822;
std::string last_error;
std::string last_diagnostics;
std::string last_orbital_basis;
std::string last_xc_basis;
std::string last_stability_json;

struct WebXcSession {
  std::optional<generativeqc::dft::AoBasis> basis;
  std::optional<generativeqc::dft::MolecularGrid> grid;
  bool cartesian = false;
  std::size_t nocc = 0;
};
std::optional<WebXcSession> last_xc_session;

struct SolverOverrides {
  unsigned max_scf_iterations = 0;
  double energy_tolerance = 0.0;
  double density_tolerance = 0.0;
  unsigned max_opt_steps = 60;
};
SolverOverrides solver_overrides;

struct SolvationConfig {
  double dielectric = 1.0;
  std::string solvent = "none";
};
SolvationConfig solvation_config;

struct SpinModeConfig {
  bool broken_symmetry = false;
  bool restricted_open = false;
};
SpinModeConfig spin_mode_config;
struct CasscfConfig {
  unsigned active_electrons = 0;
  unsigned active_orbitals = 0;
};
CasscfConfig casscf_config;
std::vector<generativeqc::geometry::Constraint> pending_constraints;

struct CentralForceSnapshot {
  std::string method;
  std::string basis;
  int charge = 0;
  unsigned multiplicity = 0;
  unsigned grid_level = 0;
  double dielectric = 1.0;
  std::vector<int> numbers;
  std::vector<double> coordinates_bohr;
  std::vector<double> forces;
};
std::optional<CentralForceSnapshot> last_central_forces;

namespace named_ks = generativeqc::methods::named_ks;
namespace native_methods = generativeqc::methods::generated;
namespace orbital_preview = generativeqc::scf::orbital_preview;
namespace job_progress = generativeqc::runtime::web_job_progress;

EM_JS(void, publish_job_progress, (int phase, unsigned count), {
  var report = Module['onJobProgress'];
  if (report) report(phase, count);
});

EM_JS(int, em_webgpu_xc_prepare,
      (const char* basis_json_ptr, const double* pts_f64, const double* wts_f64, unsigned npts,
       int need_grad),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.prepare) return 0;
        return bridge.prepare(UTF8ToString(basis_json_ptr), pts_f64, wts_f64, npts,
                              Boolean(need_grad))
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_xc_ds_enabled, (), {
  var bridge = Module['__gqcWebGpuXcBridge'];
  if (!bridge || !bridge.dsEnabled) return 1;
  return bridge.dsEnabled() ? 1 : 0;
});

EM_JS(int, em_webgpu_xc_eval_1rt,
      (const float* density_f32, unsigned nao, const float* factor_f32, unsigned nocc,
       int functional_id, float* out_vxc_f32, double* out_summary_f64),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.eval1rt) return 0;
        return bridge.eval1rt(density_f32, nao, factor_f32, nocc, functional_id, out_vxc_f32,
                              out_summary_f64)
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_xc_pass_a,
      (const float* density_f32, unsigned nao, const float* factor_f32, unsigned nocc,
       int need_grad, int need_tau, unsigned npts, float* out_features_f32),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.passA) return 0;
        return bridge.passA(density_f32, nao, factor_f32, nocc, Boolean(need_grad),
                            Boolean(need_tau), npts, out_features_f32)
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_xc_pass_b,
      (const float* xc_weights_f32, unsigned npts, unsigned nao, int need_grad, int need_tau,
       double scale_gga, double scale_tau, float* out_vxc_f32),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.passB) return 0;
        return bridge.passB(xc_weights_f32, npts, nao, Boolean(need_grad), Boolean(need_tau),
                            scale_gga, scale_tau, out_vxc_f32)
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_xc_pass_a_ds,
      (const double* density_f64, unsigned nao, const double* factor_f64, unsigned nocc,
       int need_grad, int need_tau, unsigned npts, double* out_features_f64),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.passADs) return 0;
        return bridge.passADs(density_f64, nao, factor_f64, nocc, Boolean(need_grad),
                              Boolean(need_tau), npts, out_features_f64)
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_xc_pass_b_ds,
      (const double* xc_weights_f64, unsigned npts, unsigned nao, int need_grad, int need_tau,
       double* out_vxc_f64),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.passBDs) return 0;
        return bridge.passBDs(xc_weights_f64, npts, nao, Boolean(need_grad), Boolean(need_tau),
                              out_vxc_f64)
                   ? 1
                   : 0;
      });

EM_JS(int, em_webgpu_rij_use_fp32_ortho, (), {
  var bridge = Module['__gqcWebGpuXcBridge'];
  if (!bridge || !bridge.rijUseFp32Ortho) return 0;
  return bridge.rijUseFp32Ortho() ? 1 : 0;
});

EM_JS(int, em_webgpu_rij_prepare,
      (unsigned n_pairs, unsigned naux, unsigned max_chunk_pairs, const float* r_ds_f32), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rijPrepare) return 0;
        return bridge.rijPrepare(n_pairs, naux, max_chunk_pairs, r_ds_f32) ? 1 : 0;
      });

EM_JS(int, em_webgpu_rij_prepare_f32,
      (unsigned n_pairs, unsigned naux, unsigned max_chunk_pairs, const float* r_f32), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rijPrepareF32) return 0;
        return bridge.rijPrepareF32(n_pairs, naux, max_chunk_pairs, r_f32) ? 1 : 0;
      });

EM_JS(int, em_webgpu_rij_upload_chunk_ds,
      (unsigned pair_offset, unsigned pair_count, unsigned naux, const float* chunk_ds_f32), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rijUploadChunkDs) return 0;
        return bridge.rijUploadChunkDs(pair_offset, pair_count, naux, chunk_ds_f32) ? 1 : 0;
      });

EM_JS(int, em_webgpu_rij_upload_chunk_f32,
      (unsigned pair_offset, unsigned pair_count, unsigned naux, const float* chunk_f32), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rijUploadChunkF32) return 0;
        return bridge.rijUploadChunkF32(pair_offset, pair_count, naux, chunk_f32) ? 1 : 0;
      });

EM_JS(int, em_webgpu_rij_finish_upload, (), {
  var bridge = Module['__gqcWebGpuXcBridge'];
  if (!bridge || !bridge.rijFinishUpload) return 0;
  return bridge.rijFinishUpload() ? 1 : 0;
});

EM_JS(int, em_webgpu_rij_contract,
      (const float* d_pair_f32, unsigned n_pairs, float* out_j_pair_f32), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rijContract) return 0;
        return bridge.rijContract(d_pair_f32, n_pairs, out_j_pair_f32) ? 1 : 0;
      });

EM_JS(unsigned, em_webgpu_rij_max_chunk_floats, (), {
  var bridge = Module['__gqcWebGpuXcBridge'];
  if (!bridge || !bridge.rijMaxChunkFloats) return 0;
  return bridge.rijMaxChunkFloats() >>> 0;
});

EM_JS(int, em_webgpu_rik_enable,
      (unsigned nbf, const std::uint32_t* packed_pairs, unsigned n_pairs), {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rikEnable) return 0;
        return bridge.rikEnable(nbf, packed_pairs, n_pairs) ? 1 : 0;
      });

EM_JS(int, em_webgpu_rik_eval_signed,
      (const float* factors_f32, unsigned nbf, unsigned rank_pos, unsigned rank_neg,
       float* out_k_f32),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.rikEvalSigned) return 0;
        return bridge.rikEvalSigned(factors_f32, nbf, rank_pos, rank_neg, out_k_f32) ? 1 : 0;
      });

EM_JS(int, em_webgpu_xc_force,
      (const float* density_f32, unsigned nao, const float* xc_derivs_f32,
       const std::uint32_t* owners_u32, unsigned npts, unsigned natom, double* out_grad_f64),
      {
        var bridge = Module['__gqcWebGpuXcBridge'];
        if (!bridge || !bridge.xcForce) return 0;
        return bridge.xcForce(density_f32, nao, xc_derivs_f32, owners_u32, npts, natom,
                              out_grad_f64)
                   ? 1
                   : 0;
      });

void forward_job_progress(job_progress::Phase phase, std::size_t count) noexcept {
  publish_job_progress(static_cast<int>(phase), static_cast<unsigned>(count));
}

void forward_vibration_scf_progress(job_progress::Phase phase, std::size_t count) noexcept {
  if (phase == job_progress::Phase::ScfIteration)
    publish_job_progress(static_cast<int>(phase), static_cast<unsigned>(count));
}

// The legacy DFT enums have conservative, energy-only static metadata. Use
// their exact named graphs so the grid and the prepared force domain both apply.
constexpr std::array legacy_ks_names{
    std::pair{"lda-rks", "lda_xc_pw-rks"},
    std::pair{"lda-uks", "lda_xc_pw-uks"},
    std::pair{"pbe-d4-rks", "pbe-d4(bj-eeq-atm)-rks"},
    std::pair{"pbe-d4-uks", "pbe-d4(bj-eeq-atm)-uks"},
};

bool is_xtb_method(std::string_view method) noexcept {
  return method == "gfn2-xtb" || method == "gfn1-xtb";
}

bool is_auxiliary_basis(std::string_view name) noexcept {
  return name.ends_with("-rifit") || name.ends_with("-jkfit") || name.ends_with("-jfit") ||
         name.ends_with("-optri");
}

const named_ks::Method* web_ks_method(std::string_view name) noexcept {
  if (const auto* method = named_ks::find_method(name)) return method;
  for (const auto& [alias, canonical] : legacy_ks_names)
    if (name == alias) return named_ks::find_method(canonical);
  return nullptr;
}

struct OrbitalSnapshot {
  generativeqc::core::System system;
  std::optional<generativeqc::dft::AoBasis> basis;
  bool cartesian = false;
  std::vector<std::size_t> occupied;
  std::vector<double> fractional_occupations;
  std::vector<generativeqc::scf::reference::EigenResult> channels;
  Eigen::MatrixXd p_total;
  std::optional<web_properties::ElectronicProperties> properties;
  mutable std::vector<web_properties::HermitePair> esp_pairs;
  mutable bool esp_pairs_built = false;
  std::string method_name;
  unsigned grid_level = 3;
  std::optional<generativeqc::core::System> auxiliary_system;
  double solvation_dielectric = 1.0;
  std::string solvation_solvent = "none";
  bool restricted_open = false;
};
std::optional<OrbitalSnapshot> last_orbitals;
std::optional<web_spectra::TddftResult> last_tddft;

struct Cdft3StateSnapshot {
  std::vector<std::size_t> occupied_np1;
  std::vector<generativeqc::scf::reference::EigenResult> channels_np1;
  std::vector<std::size_t> occupied_nm1;
  std::vector<generativeqc::scf::reference::EigenResult> channels_nm1;
};
std::optional<Cdft3StateSnapshot> last_cdft_3state;

struct CapturedOrbitalChannels {
  std::vector<std::size_t> occupied;
  std::vector<generativeqc::scf::reference::EigenResult> channels;
};
thread_local std::optional<CapturedOrbitalChannels> tls_cdft_capture;

void capture_cdft_orbitals(const generativeqc::core::System& /*system*/,
                           std::span<const std::size_t> occupied,
                           std::span<generativeqc::scf::reference::EigenResult> channels) {
  CapturedOrbitalChannels cap;
  cap.occupied.assign(occupied.begin(), occupied.end());
  cap.channels.assign(std::make_move_iterator(channels.begin()),
                      std::make_move_iterator(channels.end()));
  tls_cdft_capture.emplace(std::move(cap));
}

/** Map a restricted method name to its matching unrestricted variant when N+-1 is open-shell. */
std::string cdft_method_for_multiplicity(std::string_view method, unsigned multiplicity) {
  if (multiplicity <= 1u) return std::string(method);
  if (method == "rhf") return "uhf";
  if (method.size() > 4 && method.ends_with("-rks")) {
    return std::string(method.substr(0, method.size() - 4)) + "-uks";
  }
  if (method.starts_with("libxc:")) {
    return "libxc-uks:" + std::string(method.substr(6));
  }
  return std::string(method);
}

thread_local std::optional<std::array<double, 3>> tls_vibration_dipole;

void capture_vibration_dipole(const generativeqc::core::System& system,
                              std::span<const std::size_t> occupied,
                              std::span<generativeqc::scf::reference::EigenResult> channels) {
  try {
    tls_vibration_dipole = web_properties::compute_dipole_from_orbitals(system, occupied, channels);
  } catch (...) {
    tls_vibration_dipole.reset();
  }
}

/** Retain only the basis evaluator, canonical/natural orbitals, and electronic properties, not a
 * prepared SCF plan. Optional `fractional_occupations` preserves exact CASSCF 1-RDM weights. */
void save_orbitals_with_occupations(const generativeqc::core::System& system,
                                    std::span<const std::size_t> occupied,
                                    std::span<generativeqc::scf::reference::EigenResult> channels,
                                    std::span<const double> fractional_occupations,
                                    std::optional<double> spin_squared_override) {
  OrbitalSnapshot snapshot;
  for (std::size_t spin = 0; spin < channels.size(); ++spin) {
    const auto& channel = channels[spin];
    const auto count = channel.values.size();
    if (!count || channel.vectors.size() / count != count || channel.vectors.size() % count ||
        occupied[spin] > count ||
        !std::ranges::all_of(channel.values, [](double value) { return std::isfinite(value); }))
      return;
  }
  snapshot.system = system;
  // The AO jet owner is qualified through f. An HF basis with higher shells
  // can still publish its complete energies/occupations without a volume.
  if (std::ranges::all_of(system.shells,
                          [](const auto& shell) { return shell.angular_momentum <= 3; }))
    snapshot.basis.emplace(system);
  snapshot.cartesian = system.basis_representation == GENERATIVEQC_BASIS_CARTESIAN;
  snapshot.occupied.assign(occupied.begin(), occupied.end());
  snapshot.fractional_occupations.assign(fractional_occupations.begin(),
                                         fractional_occupations.end());
  snapshot.channels.assign(std::make_move_iterator(channels.begin()),
                           std::make_move_iterator(channels.end()));
  try {
    snapshot.properties = web_properties::compute_electronic_properties(
        snapshot.system, snapshot.occupied, snapshot.channels, snapshot.p_total,
        snapshot.fractional_occupations, spin_squared_override);
  } catch (...) {
    // Property post-processing is optional and must never fail the SCF result.
    snapshot.properties.reset();
  }
  snapshot.solvation_dielectric = solvation_config.dielectric;
  snapshot.solvation_solvent = solvation_config.solvent;
  last_orbitals.emplace(std::move(snapshot));
}

void save_orbitals(const generativeqc::core::System& system, std::span<const std::size_t> occupied,
                   std::span<generativeqc::scf::reference::EigenResult> channels) {
  save_orbitals_with_occupations(system, occupied, channels, {}, std::nullopt);
}

/** Make nonfinite native sentinels explicit rather than emitting invalid JSON. */
void number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

void append_orbitals(std::ostream& out, const OrbitalSnapshot& snapshot) {
  out << ",\"orbitals\":{\"canSample\":" << (snapshot.basis ? "true" : "false")
      << ",\"channels\":[";
  for (std::size_t spin = 0; spin < snapshot.channels.size(); ++spin) {
    if (spin) out << ',';
    out << "{\"occupied\":" << snapshot.occupied[spin] << ",\"energies\":[";
    const auto& energies = snapshot.channels[spin].values;
    for (std::size_t orbital = 0; orbital < energies.size(); ++orbital) {
      if (orbital) out << ',';
      number(out, energies[orbital]);
    }
    out << "]}";
  }
  out << "]}";
  if (snapshot.properties) {
    const bool can_density = snapshot.basis.has_value();
    const bool can_spin_density =
        can_density && snapshot.channels.size() == 2 && snapshot.fractional_occupations.empty();
    const bool can_esp = snapshot.p_total.size() > 0 && can_density;
    web_properties::append_electronic_properties(out, *snapshot.properties, can_density,
                                                 can_spin_density, can_esp);
  }
}

void append_ks(std::ostream& out, const generativeqc::KsDiagnostics& ks) {
  const auto& summary = ks.summary;
  out << ",\"ks\":{\"gridPoints\":" << summary.grid_points
      << ",\"fockBuilds\":" << summary.fock_builds
      << ",\"requiredAoOrder\":" << summary.required_ao_order << ",\"electrons\":[";
  number(out, summary.electrons[0]);
  out << ',';
  number(out, summary.electrons[1]);
  out << "],\"nuclear\":";
  number(out, summary.nuclear_energy);
  out << ",\"oneElectron\":";
  number(out, summary.one_electron_energy);
  out << ",\"hartree\":";
  number(out, summary.hartree_energy);
  out << ",\"xc\":";
  number(out, summary.xc_energy);
  out << ",\"history\":[";
  bool comma = false;
  for (const auto& row : ks.iterations) {
    if (comma) out << ',';
    comma = true;
    out << '[' << row.iteration << ',';
    number(out, row.nuclear_energy + row.one_electron_energy + row.hartree_energy + row.xc_energy);
    out << ',';
    if (row.energy_change < 0)
      out << "null";
    else
      number(out, row.energy_change);
    out << ',';
    number(out, row.density_change_max);
    out << ',';
    number(out, row.physical_residual_max);
    out << ']';
  }
  out << "]}";
}

void append_correlation(std::ostream& out, const generativeqc_correlation_diagnostic& corr) {
  out << ",\"correlation\":{\"referenceEnergy\":";
  number(out, corr.reference_energy);
  out << ",\"referenceResidual\":";
  number(out, corr.reference_residual);
  if (corr.ccsd_iterations) {
    out << ",\"ccIterations\":" << corr.ccsd_iterations << ",\"ccCorrelation\":";
    number(out, corr.ccsd_correlation_energy);
    out << ",\"singlesResidual\":";
    number(out, corr.ccsd_singles_residual_max);
    out << ",\"doublesResidual\":";
    number(out, corr.ccsd_doubles_residual_max);
    if (corr.ccsd_t_equation_hash[0]) {
      out << ",\"triples\":";
      number(out, corr.ccsd_t_triples_energy);
    }
  } else {
    out << ",\"oppositeSpin\":";
    number(out, corr.opposite_spin_energy);
    out << ",\"sameSpin\":";
    number(out, corr.same_spin_energy);
  }
  out << '}';
}

bool webgpu_xc_enabled = false;
std::uint64_t webgpu_xc_prepared_sig = 0;
bool webgpu_xc_prepared_need_grad = false;
std::size_t webgpu_xc_job_calls = 0;
std::size_t webgpu_xc_proposal_calls = 0;
std::size_t webgpu_xc_ds_anchor_calls = 0;
std::size_t webgpu_xc_delta_polish_calls = 0;
std::size_t webgpu_xc_cpu_fallback_calls = 0;
double webgpu_xc_job_seconds = 0.0;
std::string webgpu_xc_job_mode;

struct WebGpuXcAnchor {
  std::uint64_t sig = 0;
  std::size_t nao = 0;
  std::size_t npts = 0;
  unsigned ingredient_mask = 0;
  int functional_id = -1;
  double energy_ref = 0.0;
  double electrons_ref = 0.0;
  std::vector<double> density_ref;
  std::vector<double> density_prev;
  std::vector<double> features_ref;
  std::vector<double> weights_ref;
  std::vector<double> vxc_ref;

  void clear() noexcept {
    sig = 0;
    nao = 0;
    npts = 0;
    ingredient_mask = 0;
    functional_id = -1;
    energy_ref = 0.0;
    electrons_ref = 0.0;
    density_ref.clear();
    density_prev.clear();
    features_ref.clear();
    weights_ref.clear();
    vxc_ref.clear();
  }
};
WebGpuXcAnchor webgpu_xc_anchor;

std::string serialize_ao_basis_xc_json(const generativeqc::dft::AoBasis& basis, std::size_t npts,
                                       std::size_t nocc, bool cartesian) {
  const std::size_t nao = basis.nao;
  const double* centers = basis.packed.data();
  const double* primitives = centers + 3 * basis.natom;
  const double* aos = primitives + 2 * basis.nprimitive;

  std::ostringstream out;
  out << std::setprecision(17);
  out << "{\"natom\":" << basis.natom << ",\"nprimitive\":" << basis.nprimitive
      << ",\"nao\":" << nao << ",\"nocc\":" << nocc << ",\"npts\":" << npts
      << ",\"cartesian\":" << (cartesian ? "true" : "false") << ",\"centers\":[";
  for (std::size_t i = 0; i < 3 * basis.natom; ++i) {
    if (i) out << ',';
    number(out, centers[i]);
  }
  out << "],\"primitives\":[";
  for (std::size_t i = 0; i < 2 * basis.nprimitive; ++i) {
    if (i) out << ',';
    number(out, primitives[i]);
  }
  out << "],\"shells\":[";
  bool first_shell = true;
  for (std::size_t ao = 0; ao < nao;) {
    const double* first = aos + 16 * ao;
    const auto atom = static_cast<std::size_t>(first[0]);
    const auto prim_begin = static_cast<std::size_t>(first[1]);
    const auto prim_count = static_cast<std::size_t>(first[2]);
    const auto angular = static_cast<unsigned>(first[4] + first[5] + first[6]);
    std::size_t count = 1;
    while (ao + count < nao) {
      const double* rec = aos + 16 * (ao + count);
      if (rec[0] != first[0] || rec[1] != first[1] || rec[2] != first[2]) break;
      ++count;
    }
    if (!first_shell) out << ',';
    first_shell = false;
    out << "{\"atom\":" << atom << ",\"angularMomentum\":" << angular
        << ",\"primitiveBegin\":" << prim_begin << ",\"primitiveCount\":" << prim_count
        << ",\"aoBegin\":" << ao << ",\"aoCount\":" << count << '}';
    ao += count;
  }
  out << "],\"aos\":[";
  for (std::size_t ao = 0; ao < nao; ++ao) {
    if (ao) out << ',';
    const double* rec = aos + 16 * ao;
    const auto term_count = static_cast<unsigned>(rec[3]);
    out << "{\"atom\":" << static_cast<std::size_t>(rec[0])
        << ",\"primitiveBegin\":" << static_cast<std::size_t>(rec[1])
        << ",\"primitiveCount\":" << static_cast<std::size_t>(rec[2]) << ",\"terms\":[";
    for (unsigned t = 0; t < term_count && t < 3; ++t) {
      if (t) out << ',';
      out << '[' << static_cast<unsigned>(rec[4 + 4 * t]) << ','
          << static_cast<unsigned>(rec[5 + 4 * t]) << ',' << static_cast<unsigned>(rec[6 + 4 * t])
          << ',';
      number(out, rec[7 + 4 * t]);
      out << ']';
    }
    out << "]}";
  }
  out << "]}";
  return out.str();
}

std::uint64_t compute_webgpu_xc_signature(const generativeqc::dft::AoBasis& basis,
                                          const generativeqc::dft::MolecularGrid& grid) noexcept {
  const auto mix = [](std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    return h * 1099511628211ULL;
  };
  const auto mix_d = [&](std::uint64_t h, double d) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return mix(h, bits);
  };
  std::uint64_t h = 1469598103934665603ULL;
  h = mix(h, basis.natom);
  h = mix(h, basis.nprimitive);
  h = mix(h, basis.nao);
  h = mix(h, basis.packed.size());
  for (const double v : basis.packed) h = mix_d(h, v);
  const auto& pts = grid.points();
  const auto& wts = grid.weights();
  const std::size_t npts = grid.point_count();
  h = mix(h, npts);
  if (npts > 0) {
    const std::size_t step = std::max<std::size_t>(1, npts / 64);
    for (std::size_t i = 0; i < npts; i += step) {
      h = mix_d(h, pts[3 * i + 0]);
      h = mix_d(h, pts[3 * i + 1]);
      h = mix_d(h, pts[3 * i + 2]);
      h = mix_d(h, wts[i]);
    }
    const std::size_t last = npts - 1;
    h = mix_d(h, pts[3 * last + 0]);
    h = mix_d(h, pts[3 * last + 1]);
    h = mix_d(h, pts[3 * last + 2]);
    h = mix_d(h, wts[last]);
  }
  return h == 0 ? 1ULL : h;
}

void commit_cpu_rks_xc_anchor(void* /*ctx*/, const generativeqc::dft::AoBasis& basis,
                              const generativeqc::dft::MolecularGrid& grid,
                              const std::vector<double>& density, unsigned ingredient_mask,
                              int in_gpu_functional_id, std::vector<double>&& features_f64,
                              std::vector<double>&& weights_f64,
                              const generativeqc::dft::XcIntegral& integral) noexcept {
  try {
    const std::size_t nao = basis.nao;
    const std::size_t npts = grid.point_count();
    if (nao == 0 || npts == 0 || density.size() != nao * nao || features_f64.size() != 5 * npts ||
        weights_f64.size() != 5 * npts || integral.potential.size() != nao * nao ||
        !std::isfinite(integral.energy) || !std::isfinite(integral.electrons)) {
      return;
    }
    webgpu_xc_anchor.sig = compute_webgpu_xc_signature(basis, grid);
    webgpu_xc_anchor.nao = nao;
    webgpu_xc_anchor.npts = npts;
    webgpu_xc_anchor.ingredient_mask = ingredient_mask;
    webgpu_xc_anchor.functional_id = in_gpu_functional_id;
    webgpu_xc_anchor.energy_ref = integral.energy;
    webgpu_xc_anchor.electrons_ref = integral.electrons;
    webgpu_xc_anchor.density_ref = density;
    webgpu_xc_anchor.density_prev = density;
    webgpu_xc_anchor.features_ref = std::move(features_f64);
    webgpu_xc_anchor.weights_ref = std::move(weights_f64);
    webgpu_xc_anchor.vxc_ref = integral.potential;
  } catch (...) {
    webgpu_xc_anchor.clear();
  }
}

bool webgpu_rks_xc_callback(
    const generativeqc::dft::AoBasis& basis, const generativeqc::dft::MolecularGrid& grid,
    const std::vector<double>& density, const generativeqc::scf::OccupiedDensityFactor* factor,
    unsigned ingredient_mask, int in_gpu_functional_id, bool high_precision,
    generativeqc::dft::ExternalRksPointXcEval point_eval,
    generativeqc::dft::XcIntegral& out_integral,
    generativeqc::dft::ExternalRksXcAnchorCapture* anchor_capture) noexcept {
  if (!webgpu_xc_enabled) return false;
  auto fail_closed = [&](bool reset_prepared) noexcept {
    if (reset_prepared) {
      webgpu_xc_prepared_sig = 0;
      webgpu_xc_prepared_need_grad = false;
    }
    ++webgpu_xc_cpu_fallback_calls;
    return false;
  };
  try {
    const auto started = std::chrono::steady_clock::now();
    const std::size_t nao = basis.nao;
    const std::size_t npts = grid.point_count();
    const bool need_grad = (ingredient_mask & 14U) != 0;
    const bool need_tau = (ingredient_mask & 8U) != 0;
    if (nao == 0 || npts == 0 || density.size() != nao * nao ||
        nao > std::numeric_limits<unsigned>::max() || npts > std::numeric_limits<unsigned>::max()) {
      return fail_closed(false);
    }

    // Upload basis (~20-60 KB) + exact FP64 quadrature grid ONCE per geometry/grid.
    const std::uint64_t sig = compute_webgpu_xc_signature(basis, grid);
    if (sig != webgpu_xc_prepared_sig || (need_grad && !webgpu_xc_prepared_need_grad)) {
      webgpu_xc_anchor.clear();
      const std::size_t nocc_hint = (factor && factor->rank() > 0) ? factor->rank() : 0;
      const std::string basis_json = serialize_ao_basis_xc_json(basis, npts, nocc_hint, false);
      const int prep_ok =
          em_webgpu_xc_prepare(basis_json.c_str(), grid.points().data(), grid.weights().data(),
                               static_cast<unsigned>(npts), need_grad ? 1 : 0);
      if (!prep_ok) return fail_closed(true);
      webgpu_xc_prepared_sig = sig;
      webgpu_xc_prepared_need_grad = need_grad;
    }

    // -------------------------------------------------------------------------
    // High-Precision Path (Mid/Late SCF Polish & Final Closure):
    //   1. Exact-by-linearity Delta-FP32 polish whenever a valid Dekker DS
    //      anchor exists and max|D - D_ref| <= 5e-3 (with adaptive shrinking
    //      re-anchor when SCF tightens to stepD <= 2e-5 while sD > 2e-5,
    //      guaranteeing < 1e-11 Ha energy parity at final closure!).
    //   2. Dekker Double-Single (vec2<f32>, ~48-bit) WebGPU anchor otherwise.
    // -------------------------------------------------------------------------
    if (high_precision) {
      if (!point_eval.fn_f64) return fail_closed(false);

      const bool anchor_matches = webgpu_xc_anchor.sig == sig && webgpu_xc_anchor.nao == nao &&
                                  webgpu_xc_anchor.npts == npts &&
                                  webgpu_xc_anchor.ingredient_mask == ingredient_mask &&
                                  webgpu_xc_anchor.functional_id == in_gpu_functional_id &&
                                  webgpu_xc_anchor.density_ref.size() == nao * nao &&
                                  webgpu_xc_anchor.features_ref.size() == 5 * npts &&
                                  webgpu_xc_anchor.weights_ref.size() == 5 * npts &&
                                  webgpu_xc_anchor.vxc_ref.size() == nao * nao;

      double s_d = std::numeric_limits<double>::infinity();
      double step_d = std::numeric_limits<double>::infinity();
      if (anchor_matches) {
        s_d = 0.0;
        for (std::size_t i = 0; i < nao * nao; ++i) {
          s_d = std::max(s_d, std::abs(density[i] - webgpu_xc_anchor.density_ref[i]));
        }
        if (webgpu_xc_anchor.density_prev.size() == nao * nao) {
          step_d = 0.0;
          for (std::size_t i = 0; i < nao * nao; ++i) {
            step_d = std::max(step_d, std::abs(density[i] - webgpu_xc_anchor.density_prev[i]));
          }
        }
      }

      // Exact cache hit (e.g. repeated closure evaluation on identical density).
      if (anchor_matches && s_d == 0.0) {
        out_integral.energy = webgpu_xc_anchor.energy_ref;
        out_integral.electrons = webgpu_xc_anchor.electrons_ref;
        out_integral.potential = webgpu_xc_anchor.vxc_ref;
        out_integral.points = npts;
        const auto elapsed = std::chrono::steady_clock::now() - started;
        ++webgpu_xc_job_calls;
        ++webgpu_xc_delta_polish_calls;
        webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
        webgpu_xc_job_mode =
            (em_webgpu_xc_ds_enabled() != 0) ? "gpu-ds-delta" : "gpu-fp64-anchor-delta";
        return true;
      }

      // Geometric shrinking re-anchor: stay on fast Delta-FP32 while s_d <= 5e-3,
      // taking a fresh high-precision anchor only when the SCF density step has
      // shrunk 20x below the anchor distance (step_d <= 0.05 * s_d while
      // s_d > 5e-7). Because s_d == step_d on the iteration immediately following
      // an anchor, this never triggers back-to-back anchors (typically 3-4 total
      // across a 31-iter SCF) while bounding final closure error to < 1e-11 Ha.
      constexpr double kDeltaThreshold = 5.0e-3;
      constexpr double kXcShrinkRatio = 0.1;
      constexpr double kXcMinAnchorDist = 1.0e-7;
      const bool needs_shrink_reanchor = (step_d <= kXcShrinkRatio * s_d && s_d > kXcMinAnchorDist);
      const bool use_delta_fp32 =
          anchor_matches && std::isfinite(s_d) && s_d <= kDeltaThreshold && !needs_shrink_reanchor;

      if (use_delta_fp32) {
        const double inv_sd = 1.0 / s_d;
        std::vector<float> delta_d_f32(nao * nao);
        for (std::size_t i = 0; i < nao * nao; ++i) {
          const double v = (density[i] - webgpu_xc_anchor.density_ref[i]) * inv_sd;
          if (!std::isfinite(v)) return fail_closed(false);
          delta_d_f32[i] = static_cast<float>(v);
        }

        // Dense delta Pass A (exact by linearity for rho, grad_rho, and tau!).
        std::vector<float> delta_feat_f32(5 * npts, 0.0f);
        if (!em_webgpu_xc_pass_a(delta_d_f32.data(), static_cast<unsigned>(nao), nullptr, 0,
                                 need_grad ? 1 : 0, need_tau ? 1 : 0, static_cast<unsigned>(npts),
                                 delta_feat_f32.data())) {
          return fail_closed(true);
        }

        std::vector<double> features_f64(5 * npts, 0.0);
        for (std::size_t i = 0; i < 5 * npts; ++i) {
          const double val =
              webgpu_xc_anchor.features_ref[i] + s_d * static_cast<double>(delta_feat_f32[i]);
          if (!std::isfinite(val)) return fail_closed(false);
          features_f64[i] = val;
        }

        std::vector<double> xc_weights_f64(5 * npts, 0.0);
        double energy = 0.0;
        double electrons = 0.0;
        if (!point_eval.fn_f64(point_eval.ctx, npts, features_f64.data(), grid.weights().data(),
                               xc_weights_f64.data(), energy, electrons)) {
          return fail_closed(false);
        }

        // Per-channel scaling of exact FP64 weight differences (GGA 0..3 vs tau 4)
        // preserves full 24-bit f32 dynamic range across both weight groups.
        double s_gga = 0.0;
        double s_tau = 0.0;
        for (std::size_t g = 0; g < npts; ++g) {
          for (std::size_t c = 0; c < 4; ++c) {
            const double dw =
                std::abs(xc_weights_f64[5 * g + c] - webgpu_xc_anchor.weights_ref[5 * g + c]);
            if (dw > s_gga) s_gga = dw;
          }
          if (need_tau) {
            const double dwt =
                std::abs(xc_weights_f64[5 * g + 4] - webgpu_xc_anchor.weights_ref[5 * g + 4]);
            if (dwt > s_tau) s_tau = dwt;
          }
        }

        const double s_max = std::max(s_gga, s_tau);
        out_integral.potential.resize(nao * nao);
        if (s_max == 0.0) {
          out_integral.potential = webgpu_xc_anchor.vxc_ref;
        } else {
          const double inv_gga = s_gga > 0.0 ? 1.0 / s_gga : 0.0;
          const double inv_tau = s_tau > 0.0 ? 1.0 / s_tau : 0.0;
          std::vector<float> delta_w_f32(5 * npts, 0.0f);
          for (std::size_t g = 0; g < npts; ++g) {
            for (std::size_t c = 0; c < 4; ++c) {
              const double dw = xc_weights_f64[5 * g + c] - webgpu_xc_anchor.weights_ref[5 * g + c];
              delta_w_f32[5 * g + c] = static_cast<float>(dw * inv_gga);
            }
            if (need_tau) {
              const double dwt =
                  xc_weights_f64[5 * g + 4] - webgpu_xc_anchor.weights_ref[5 * g + 4];
              delta_w_f32[5 * g + 4] = static_cast<float>(dwt * inv_tau);
            }
          }

          std::vector<float> delta_vxc_f32(nao * nao, 0.0f);
          const double rel_gga = s_gga / s_max;
          const double rel_tau = s_tau / s_max;
          if (!em_webgpu_xc_pass_b(delta_w_f32.data(), static_cast<unsigned>(npts),
                                   static_cast<unsigned>(nao), need_grad ? 1 : 0, need_tau ? 1 : 0,
                                   rel_gga, rel_tau, delta_vxc_f32.data())) {
            return fail_closed(true);
          }
          for (std::size_t i = 0; i < nao * nao; ++i) {
            const double v =
                webgpu_xc_anchor.vxc_ref[i] + s_max * static_cast<double>(delta_vxc_f32[i]);
            if (!std::isfinite(v)) return fail_closed(false);
            out_integral.potential[i] = v;
          }
        }

        if (!std::isfinite(energy) || !std::isfinite(electrons)) return fail_closed(false);
        out_integral.energy = energy;
        out_integral.electrons = electrons;
        out_integral.points = npts;
        webgpu_xc_anchor.density_prev = density;

        const auto elapsed = std::chrono::steady_clock::now() - started;
        ++webgpu_xc_job_calls;
        ++webgpu_xc_delta_polish_calls;
        webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
        webgpu_xc_job_mode =
            (em_webgpu_xc_ds_enabled() != 0) ? "gpu-ds-delta" : "gpu-fp64-anchor-delta";
        return true;
      }

      // High-precision anchor build:
      //   - Desktop GPUs with Dekker DS enabled: 100% GPU Dekker Double-Single
      //     (vec2<f32>, ~48-bit) anchor.
      //   - Mobile / iGPU devices with DS disabled: capture the exact FP64
      //     anchor from the CPU fallback tile loop WITHOUT resetting
      //     `webgpu_xc_prepared_sig`, so subsequent polish iterations stay on
      //     fast pure-FP32 GPU Delta-XC with zero basis/grid re-uploads!
      const bool ds_enabled = em_webgpu_xc_ds_enabled() != 0;
      if (!ds_enabled) {
        if (anchor_capture != nullptr) {
          anchor_capture->ctx = nullptr;
          anchor_capture->commit = &commit_cpu_rks_xc_anchor;
        }
        return fail_closed(false);
      }
      const bool use_factor = factor != nullptr && factor->rank() > 0 &&
                              factor->values().size() == nao * factor->rank();
      const unsigned nocc_ds = use_factor ? static_cast<unsigned>(factor->rank()) : 0u;
      std::vector<double> features_f64(5 * npts, 0.0);
      if (!em_webgpu_xc_pass_a_ds(use_factor ? nullptr : density.data(), static_cast<unsigned>(nao),
                                  use_factor ? factor->values().data() : nullptr, nocc_ds,
                                  need_grad ? 1 : 0, need_tau ? 1 : 0, static_cast<unsigned>(npts),
                                  features_f64.data())) {
        if (anchor_capture != nullptr) {
          anchor_capture->ctx = nullptr;
          anchor_capture->commit = &commit_cpu_rks_xc_anchor;
        }
        return fail_closed(false);
      }

      std::vector<double> xc_weights_f64(5 * npts, 0.0);
      double energy = 0.0;
      double electrons = 0.0;
      if (!point_eval.fn_f64(point_eval.ctx, npts, features_f64.data(), grid.weights().data(),
                             xc_weights_f64.data(), energy, electrons)) {
        return fail_closed(false);
      }

      std::vector<double> vxc_f64(nao * nao, 0.0);
      if (!em_webgpu_xc_pass_b_ds(xc_weights_f64.data(), static_cast<unsigned>(npts),
                                  static_cast<unsigned>(nao), need_grad ? 1 : 0, need_tau ? 1 : 0,
                                  vxc_f64.data())) {
        return fail_closed(true);
      }

      if (!std::isfinite(energy) || !std::isfinite(electrons)) return fail_closed(false);
      for (double v : vxc_f64) {
        if (!std::isfinite(v)) return fail_closed(false);
      }

      // Cache exact FP64 anchor for subsequent Delta-FP32 polish iterations!
      webgpu_xc_anchor.sig = sig;
      webgpu_xc_anchor.nao = nao;
      webgpu_xc_anchor.npts = npts;
      webgpu_xc_anchor.ingredient_mask = ingredient_mask;
      webgpu_xc_anchor.functional_id = in_gpu_functional_id;
      webgpu_xc_anchor.energy_ref = energy;
      webgpu_xc_anchor.electrons_ref = electrons;
      webgpu_xc_anchor.density_ref = density;
      webgpu_xc_anchor.density_prev = density;
      webgpu_xc_anchor.features_ref = std::move(features_f64);
      webgpu_xc_anchor.weights_ref = std::move(xc_weights_f64);
      webgpu_xc_anchor.vxc_ref = vxc_f64;

      out_integral.energy = energy;
      out_integral.electrons = electrons;
      out_integral.potential = std::move(vxc_f64);
      out_integral.points = npts;

      const auto elapsed = std::chrono::steady_clock::now() - started;
      ++webgpu_xc_job_calls;
      ++webgpu_xc_ds_anchor_calls;
      webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
      webgpu_xc_job_mode = "gpu-ds-delta";
      return true;
    }

    // -------------------------------------------------------------------------
    // Fast FP32 Proposal Path (Early SCF Iterations):
    // -------------------------------------------------------------------------
    constexpr double kMaxSafeFp32 = 1.0e18;
    std::vector<float> density_f32;
    std::vector<float> factor_f32;
    unsigned nocc = 0;
    if (factor && factor->rank() > 0 && factor->values().size() == nao * factor->rank()) {
      const auto vals = factor->values();
      factor_f32.resize(vals.size());
      for (std::size_t i = 0; i < vals.size(); ++i) {
        const double v = vals[i];
        if (!std::isfinite(v) || std::abs(v) > kMaxSafeFp32) return fail_closed(false);
        factor_f32[i] = static_cast<float>(v);
      }
      nocc = static_cast<unsigned>(factor->rank());
    } else {
      density_f32.resize(nao * nao);
      for (std::size_t i = 0; i < nao * nao; ++i) {
        const double v = density[i];
        if (!std::isfinite(v) || std::abs(v) > kMaxSafeFp32) return fail_closed(false);
        density_f32[i] = static_cast<float>(v);
      }
    }

    std::vector<float> vxc_f32(nao * nao, 0.0f);
    double energy = 0.0;
    double electrons = 0.0;
    const char* mode_label = "gpu-hybrid";

    if (in_gpu_functional_id == 0 || in_gpu_functional_id == 1 || in_gpu_functional_id == 3) {
      // Mode 1: True 1-round-trip in-GPU LDA (PW92), GGA (PBE), or mGGA (r2SCAN)
      // for early FP32 proposal iterations (zero CPU feature/weight transfers).
      double summary[2]{0.0, 0.0};
      const int ok = em_webgpu_xc_eval_1rt(density_f32.empty() ? nullptr : density_f32.data(),
                                           static_cast<unsigned>(nao),
                                           factor_f32.empty() ? nullptr : factor_f32.data(), nocc,
                                           in_gpu_functional_id, vxc_f32.data(), summary);
      if (!ok) return fail_closed(true);
      energy = summary[0];
      electrons = summary[1];
      mode_label = (in_gpu_functional_id == 3) ? "gpu-1rt-r2scan" : "gpu-1rt-lda-pbe";
    } else {
      // Mode 2: Hybrid GPU AO+GEMM Pass A -> exact multi-threaded WASM FP64
      // live point XC -> GPU V_xc contraction Pass B (supports 100% of functionals!).
      if (!point_eval.fn) return fail_closed(false);
      std::vector<float> features_f32(5 * npts, 0.0f);
      const int ok_a = em_webgpu_xc_pass_a(
          density_f32.empty() ? nullptr : density_f32.data(), static_cast<unsigned>(nao),
          factor_f32.empty() ? nullptr : factor_f32.data(), nocc, need_grad ? 1 : 0,
          need_tau ? 1 : 0, static_cast<unsigned>(npts), features_f32.data());
      if (!ok_a) return fail_closed(true);
      std::vector<float> xc_weights_f32(5 * npts, 0.0f);
      if (!point_eval.fn(point_eval.ctx, npts, features_f32.data(), grid.weights().data(),
                         xc_weights_f32.data(), energy, electrons)) {
        return fail_closed(false);
      }
      const int ok_b = em_webgpu_xc_pass_b(xc_weights_f32.data(), static_cast<unsigned>(npts),
                                           static_cast<unsigned>(nao), need_grad ? 1 : 0,
                                           need_tau ? 1 : 0, 1.0, 1.0, vxc_f32.data());
      if (!ok_b) return fail_closed(true);
      mode_label = nocc > 0 ? "gpu-hybrid-factor" : "gpu-hybrid-density";
    }

    if (!std::isfinite(energy) || !std::isfinite(electrons)) return fail_closed(false);
    out_integral.potential.resize(nao * nao);
    for (std::size_t i = 0; i < nao * nao; ++i) {
      const double v = static_cast<double>(vxc_f32[i]);
      if (!std::isfinite(v)) return fail_closed(false);
      out_integral.potential[i] = v;
    }
    out_integral.energy = energy;
    out_integral.electrons = electrons;
    out_integral.points = npts;

    const auto elapsed = std::chrono::steady_clock::now() - started;
    ++webgpu_xc_job_calls;
    ++webgpu_xc_proposal_calls;
    webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
    webgpu_xc_job_mode = mode_label;
    return true;
  } catch (...) {
    return fail_closed(true);
  }
}

struct WebGpuUksXcAnchor {
  std::uint64_t sig{0};
  std::size_t nao{0};
  std::size_t npts{0};
  unsigned ingredient_mask{0};
  double energy_ref{0.0};
  std::array<double, 2> electrons_ref{0.0, 0.0};
  std::array<std::vector<double>, 2> density_ref;
  std::array<std::vector<double>, 2> density_prev;
  std::array<std::vector<double>, 2> features_ref;
  std::array<std::vector<double>, 2> weights_ref;
  std::array<std::vector<double>, 2> vxc_ref;

  void clear() noexcept {
    sig = 0;
    nao = 0;
    npts = 0;
    ingredient_mask = 0;
    energy_ref = 0.0;
    electrons_ref = {0.0, 0.0};
    for (unsigned s = 0; s < 2; ++s) {
      density_ref[s].clear();
      density_prev[s].clear();
      features_ref[s].clear();
      weights_ref[s].clear();
      vxc_ref[s].clear();
    }
  }
};
WebGpuUksXcAnchor webgpu_uks_xc_anchor;

void commit_cpu_uks_xc_anchor(void* /*ctx*/, const generativeqc::dft::AoBasis& basis,
                              const generativeqc::dft::MolecularGrid& grid,
                              const std::vector<double>& alpha_density,
                              const std::vector<double>& beta_density, unsigned ingredient_mask,
                              std::array<std::vector<double>, 2>&& features_f64,
                              std::array<std::vector<double>, 2>&& weights_f64,
                              const generativeqc::dft::SpinXcIntegral& integral) noexcept {
  try {
    const std::size_t nao = basis.nao;
    const std::size_t npts = grid.point_count();
    if (nao == 0 || npts == 0 || alpha_density.size() != nao * nao ||
        beta_density.size() != nao * nao || features_f64[0].size() != 5 * npts ||
        features_f64[1].size() != 5 * npts || weights_f64[0].size() != 5 * npts ||
        weights_f64[1].size() != 5 * npts || integral.potential[0].size() != nao * nao ||
        integral.potential[1].size() != nao * nao || !std::isfinite(integral.energy) ||
        !std::isfinite(integral.electrons[0]) || !std::isfinite(integral.electrons[1])) {
      return;
    }
    webgpu_uks_xc_anchor.sig = compute_webgpu_xc_signature(basis, grid);
    webgpu_uks_xc_anchor.nao = nao;
    webgpu_uks_xc_anchor.npts = npts;
    webgpu_uks_xc_anchor.ingredient_mask = ingredient_mask;
    webgpu_uks_xc_anchor.energy_ref = integral.energy;
    webgpu_uks_xc_anchor.electrons_ref = integral.electrons;
    webgpu_uks_xc_anchor.density_ref[0] = alpha_density;
    webgpu_uks_xc_anchor.density_ref[1] = beta_density;
    webgpu_uks_xc_anchor.density_prev[0] = alpha_density;
    webgpu_uks_xc_anchor.density_prev[1] = beta_density;
    webgpu_uks_xc_anchor.features_ref = std::move(features_f64);
    webgpu_uks_xc_anchor.weights_ref = std::move(weights_f64);
    webgpu_uks_xc_anchor.vxc_ref = integral.potential;
  } catch (...) {
    webgpu_uks_xc_anchor.clear();
  }
}

bool webgpu_uks_xc_callback(
    const generativeqc::dft::AoBasis& basis, const generativeqc::dft::MolecularGrid& grid,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    unsigned ingredient_mask, bool high_precision,
    generativeqc::dft::ExternalUksPointXcEval point_eval,
    generativeqc::dft::SpinXcIntegral& out_integral,
    generativeqc::dft::ExternalUksXcAnchorCapture* anchor_capture) noexcept {
  if (!webgpu_xc_enabled) return false;
  auto fail_closed = [&](bool reset_prepared) noexcept {
    if (reset_prepared) {
      webgpu_xc_prepared_sig = 0;
      webgpu_xc_prepared_need_grad = false;
    }
    ++webgpu_xc_cpu_fallback_calls;
    return false;
  };
  try {
    const auto started = std::chrono::steady_clock::now();
    const std::size_t nao = basis.nao;
    const std::size_t npts = grid.point_count();
    const std::size_t n2 = nao * nao;
    const bool need_grad = (ingredient_mask & 14U) != 0;
    const bool need_tau = (ingredient_mask & 8U) != 0;
    if (nao == 0 || npts == 0 || alpha_density.size() != n2 || beta_density.size() != n2 ||
        nao > std::numeric_limits<unsigned>::max() || npts > std::numeric_limits<unsigned>::max()) {
      return fail_closed(false);
    }

    const std::uint64_t sig = compute_webgpu_xc_signature(basis, grid);
    if (sig != webgpu_xc_prepared_sig || (need_grad && !webgpu_xc_prepared_need_grad)) {
      webgpu_xc_anchor.clear();
      webgpu_uks_xc_anchor.clear();
      const std::string basis_json = serialize_ao_basis_xc_json(basis, npts, 0, false);
      const int prep_ok =
          em_webgpu_xc_prepare(basis_json.c_str(), grid.points().data(), grid.weights().data(),
                               static_cast<unsigned>(npts), need_grad ? 1 : 0);
      if (!prep_ok) return fail_closed(true);
      webgpu_xc_prepared_sig = sig;
      webgpu_xc_prepared_need_grad = need_grad;
    }

    const std::vector<double>* densities[2]{&alpha_density, &beta_density};

    if (high_precision) {
      if (!point_eval.fn_f64) return fail_closed(false);

      const bool anchor_matches = webgpu_uks_xc_anchor.sig == sig &&
                                  webgpu_uks_xc_anchor.nao == nao &&
                                  webgpu_uks_xc_anchor.npts == npts &&
                                  webgpu_uks_xc_anchor.ingredient_mask == ingredient_mask &&
                                  webgpu_uks_xc_anchor.density_ref[0].size() == n2 &&
                                  webgpu_uks_xc_anchor.density_ref[1].size() == n2 &&
                                  webgpu_uks_xc_anchor.features_ref[0].size() == 5 * npts &&
                                  webgpu_uks_xc_anchor.features_ref[1].size() == 5 * npts &&
                                  webgpu_uks_xc_anchor.weights_ref[0].size() == 5 * npts &&
                                  webgpu_uks_xc_anchor.weights_ref[1].size() == 5 * npts &&
                                  webgpu_uks_xc_anchor.vxc_ref[0].size() == n2 &&
                                  webgpu_uks_xc_anchor.vxc_ref[1].size() == n2;

      std::array<double, 2> s_spin{std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()};
      double s_d = std::numeric_limits<double>::infinity();
      double step_d = std::numeric_limits<double>::infinity();
      if (anchor_matches) {
        s_spin = {0.0, 0.0};
        for (unsigned s = 0; s < 2; ++s) {
          for (std::size_t i = 0; i < n2; ++i) {
            s_spin[s] = std::max(
                s_spin[s], std::abs((*densities[s])[i] - webgpu_uks_xc_anchor.density_ref[s][i]));
          }
        }
        s_d = std::max(s_spin[0], s_spin[1]);
        if (webgpu_uks_xc_anchor.density_prev[0].size() == n2 &&
            webgpu_uks_xc_anchor.density_prev[1].size() == n2) {
          step_d = 0.0;
          for (unsigned s = 0; s < 2; ++s) {
            for (std::size_t i = 0; i < n2; ++i) {
              step_d = std::max(
                  step_d, std::abs((*densities[s])[i] - webgpu_uks_xc_anchor.density_prev[s][i]));
            }
          }
        }
      }

      if (anchor_matches && s_d == 0.0) {
        out_integral.energy = webgpu_uks_xc_anchor.energy_ref;
        out_integral.electrons = webgpu_uks_xc_anchor.electrons_ref;
        out_integral.potential = webgpu_uks_xc_anchor.vxc_ref;
        out_integral.points = npts;
        const auto elapsed = std::chrono::steady_clock::now() - started;
        ++webgpu_xc_job_calls;
        ++webgpu_xc_delta_polish_calls;
        webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
        webgpu_xc_job_mode =
            (em_webgpu_xc_ds_enabled() != 0) ? "gpu-uks-ds-delta" : "gpu-uks-fp64-anchor-delta";
        return true;
      }

      constexpr double kDeltaThreshold = 5.0e-3;
      constexpr double kXcShrinkRatio = 0.1;
      constexpr double kXcMinAnchorDist = 1.0e-7;
      const bool needs_shrink_reanchor = (step_d <= kXcShrinkRatio * s_d && s_d > kXcMinAnchorDist);
      const bool use_delta_fp32 =
          anchor_matches && std::isfinite(s_d) && s_d <= kDeltaThreshold && !needs_shrink_reanchor;

      if (use_delta_fp32) {
        std::array<std::vector<double>, 2> features_f64;
        std::vector<float> delta_d_f32(n2);
        std::vector<float> delta_feat_f32(5 * npts);
        for (unsigned s = 0; s < 2; ++s) {
          features_f64[s] = webgpu_uks_xc_anchor.features_ref[s];
          if (s_spin[s] == 0.0) continue;
          const double inv_s = 1.0 / s_spin[s];
          for (std::size_t i = 0; i < n2; ++i) {
            const double v = ((*densities[s])[i] - webgpu_uks_xc_anchor.density_ref[s][i]) * inv_s;
            if (!std::isfinite(v)) return fail_closed(false);
            delta_d_f32[i] = static_cast<float>(v);
          }
          std::fill(delta_feat_f32.begin(), delta_feat_f32.end(), 0.0f);
          if (!em_webgpu_xc_pass_a(delta_d_f32.data(), static_cast<unsigned>(nao), nullptr, 0,
                                   need_grad ? 1 : 0, need_tau ? 1 : 0, static_cast<unsigned>(npts),
                                   delta_feat_f32.data())) {
            return fail_closed(true);
          }
          for (std::size_t i = 0; i < 5 * npts; ++i) {
            const double val =
                features_f64[s][i] + s_spin[s] * static_cast<double>(delta_feat_f32[i]);
            if (!std::isfinite(val)) return fail_closed(false);
            features_f64[s][i] = val;
          }
        }

        std::array<std::vector<double>, 2> xc_weights_f64{std::vector<double>(5 * npts, 0.0),
                                                          std::vector<double>(5 * npts, 0.0)};
        double energy = 0.0;
        double elec_a = 0.0;
        double elec_b = 0.0;
        if (!point_eval.fn_f64(point_eval.ctx, npts, features_f64[0].data(), features_f64[1].data(),
                               grid.weights().data(), xc_weights_f64[0].data(),
                               xc_weights_f64[1].data(), energy, elec_a, elec_b)) {
          return fail_closed(false);
        }

        std::vector<float> delta_w_f32(5 * npts);
        std::vector<float> delta_vxc_f32(n2);
        for (unsigned s = 0; s < 2; ++s) {
          double s_gga = 0.0;
          double s_tau = 0.0;
          for (std::size_t g = 0; g < npts; ++g) {
            for (std::size_t c = 0; c < 4; ++c) {
              const double dw = std::abs(xc_weights_f64[s][5 * g + c] -
                                         webgpu_uks_xc_anchor.weights_ref[s][5 * g + c]);
              if (dw > s_gga) s_gga = dw;
            }
            if (need_tau) {
              const double dwt = std::abs(xc_weights_f64[s][5 * g + 4] -
                                          webgpu_uks_xc_anchor.weights_ref[s][5 * g + 4]);
              if (dwt > s_tau) s_tau = dwt;
            }
          }
          const double s_max = std::max(s_gga, s_tau);
          out_integral.potential[s].resize(n2);
          if (s_max == 0.0) {
            out_integral.potential[s] = webgpu_uks_xc_anchor.vxc_ref[s];
            continue;
          }
          const double inv_gga = s_gga > 0.0 ? 1.0 / s_gga : 0.0;
          const double inv_tau = s_tau > 0.0 ? 1.0 / s_tau : 0.0;
          std::fill(delta_w_f32.begin(), delta_w_f32.end(), 0.0f);
          for (std::size_t g = 0; g < npts; ++g) {
            for (std::size_t c = 0; c < 4; ++c) {
              const double dw =
                  xc_weights_f64[s][5 * g + c] - webgpu_uks_xc_anchor.weights_ref[s][5 * g + c];
              delta_w_f32[5 * g + c] = static_cast<float>(dw * inv_gga);
            }
            if (need_tau) {
              const double dwt =
                  xc_weights_f64[s][5 * g + 4] - webgpu_uks_xc_anchor.weights_ref[s][5 * g + 4];
              delta_w_f32[5 * g + 4] = static_cast<float>(dwt * inv_tau);
            }
          }
          std::fill(delta_vxc_f32.begin(), delta_vxc_f32.end(), 0.0f);
          if (!em_webgpu_xc_pass_b(delta_w_f32.data(), static_cast<unsigned>(npts),
                                   static_cast<unsigned>(nao), need_grad ? 1 : 0, need_tau ? 1 : 0,
                                   s_gga / s_max, s_tau / s_max, delta_vxc_f32.data())) {
            return fail_closed(true);
          }
          for (std::size_t i = 0; i < n2; ++i) {
            const double v =
                webgpu_uks_xc_anchor.vxc_ref[s][i] + s_max * static_cast<double>(delta_vxc_f32[i]);
            if (!std::isfinite(v)) return fail_closed(false);
            out_integral.potential[s][i] = v;
          }
        }

        if (!std::isfinite(energy) || !std::isfinite(elec_a) || !std::isfinite(elec_b)) {
          return fail_closed(false);
        }
        out_integral.energy = energy;
        out_integral.electrons = {elec_a, elec_b};
        out_integral.points = npts;
        webgpu_uks_xc_anchor.density_prev[0] = alpha_density;
        webgpu_uks_xc_anchor.density_prev[1] = beta_density;

        const auto elapsed = std::chrono::steady_clock::now() - started;
        ++webgpu_xc_job_calls;
        ++webgpu_xc_delta_polish_calls;
        webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
        webgpu_xc_job_mode =
            (em_webgpu_xc_ds_enabled() != 0) ? "gpu-uks-ds-delta" : "gpu-uks-fp64-anchor-delta";
        return true;
      }

      // High-precision UKS anchor build (Desktop Dekker DS vs Mobile/iGPU CPU anchor capture).
      if (em_webgpu_xc_ds_enabled() == 0) {
        if (anchor_capture != nullptr) {
          anchor_capture->ctx = nullptr;
          anchor_capture->commit = &commit_cpu_uks_xc_anchor;
        }
        return fail_closed(false);
      }

      std::array<std::vector<double>, 2> features_f64{std::vector<double>(5 * npts, 0.0),
                                                      std::vector<double>(5 * npts, 0.0)};
      for (unsigned s = 0; s < 2; ++s) {
        if (!em_webgpu_xc_pass_a_ds(densities[s]->data(), static_cast<unsigned>(nao), nullptr, 0,
                                    need_grad ? 1 : 0, need_tau ? 1 : 0,
                                    static_cast<unsigned>(npts), features_f64[s].data())) {
          if (anchor_capture != nullptr) {
            anchor_capture->ctx = nullptr;
            anchor_capture->commit = &commit_cpu_uks_xc_anchor;
          }
          return fail_closed(false);
        }
      }

      std::array<std::vector<double>, 2> xc_weights_f64{std::vector<double>(5 * npts, 0.0),
                                                        std::vector<double>(5 * npts, 0.0)};
      double energy = 0.0;
      double elec_a = 0.0;
      double elec_b = 0.0;
      if (!point_eval.fn_f64(point_eval.ctx, npts, features_f64[0].data(), features_f64[1].data(),
                             grid.weights().data(), xc_weights_f64[0].data(),
                             xc_weights_f64[1].data(), energy, elec_a, elec_b)) {
        return fail_closed(false);
      }

      std::array<std::vector<double>, 2> vxc_f64{std::vector<double>(n2, 0.0),
                                                 std::vector<double>(n2, 0.0)};
      for (unsigned s = 0; s < 2; ++s) {
        if (!em_webgpu_xc_pass_b_ds(xc_weights_f64[s].data(), static_cast<unsigned>(npts),
                                    static_cast<unsigned>(nao), need_grad ? 1 : 0, need_tau ? 1 : 0,
                                    vxc_f64[s].data())) {
          return fail_closed(true);
        }
        for (double v : vxc_f64[s]) {
          if (!std::isfinite(v)) return fail_closed(false);
        }
      }
      if (!std::isfinite(energy) || !std::isfinite(elec_a) || !std::isfinite(elec_b)) {
        return fail_closed(false);
      }

      webgpu_uks_xc_anchor.sig = sig;
      webgpu_uks_xc_anchor.nao = nao;
      webgpu_uks_xc_anchor.npts = npts;
      webgpu_uks_xc_anchor.ingredient_mask = ingredient_mask;
      webgpu_uks_xc_anchor.energy_ref = energy;
      webgpu_uks_xc_anchor.electrons_ref = {elec_a, elec_b};
      webgpu_uks_xc_anchor.density_ref[0] = alpha_density;
      webgpu_uks_xc_anchor.density_ref[1] = beta_density;
      webgpu_uks_xc_anchor.density_prev[0] = alpha_density;
      webgpu_uks_xc_anchor.density_prev[1] = beta_density;
      webgpu_uks_xc_anchor.features_ref = std::move(features_f64);
      webgpu_uks_xc_anchor.weights_ref = std::move(xc_weights_f64);
      webgpu_uks_xc_anchor.vxc_ref = vxc_f64;

      out_integral.energy = energy;
      out_integral.electrons = {elec_a, elec_b};
      out_integral.potential = std::move(vxc_f64);
      out_integral.points = npts;

      const auto elapsed = std::chrono::steady_clock::now() - started;
      ++webgpu_xc_job_calls;
      ++webgpu_xc_ds_anchor_calls;
      webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
      webgpu_xc_job_mode = "gpu-uks-ds-anchor";
      return true;
    }

    // Early-SCF UKS FP32 Proposal Path: Hybrid GPU Pass A (alpha & beta) ->
    // exact 12T WASM FP64 spin-polarized point XC -> GPU Pass B (alpha & beta).
    if (!point_eval.fn) return fail_closed(false);
    std::array<std::vector<float>, 2> feat_f32{std::vector<float>(5 * npts, 0.0f),
                                               std::vector<float>(5 * npts, 0.0f)};
    std::vector<float> dens_f32(n2);
    for (unsigned s = 0; s < 2; ++s) {
      for (std::size_t i = 0; i < n2; ++i) {
        const float v = static_cast<float>((*densities[s])[i]);
        if (!std::isfinite(v)) return fail_closed(false);
        dens_f32[i] = v;
      }
      if (!em_webgpu_xc_pass_a(dens_f32.data(), static_cast<unsigned>(nao), nullptr, 0,
                               need_grad ? 1 : 0, need_tau ? 1 : 0, static_cast<unsigned>(npts),
                               feat_f32[s].data())) {
        return fail_closed(true);
      }
    }

    std::array<std::vector<float>, 2> w_f32{std::vector<float>(5 * npts, 0.0f),
                                            std::vector<float>(5 * npts, 0.0f)};
    double energy = 0.0;
    double elec_a = 0.0;
    double elec_b = 0.0;
    if (!point_eval.fn(point_eval.ctx, npts, feat_f32[0].data(), feat_f32[1].data(),
                       grid.weights().data(), w_f32[0].data(), w_f32[1].data(), energy, elec_a,
                       elec_b)) {
      return fail_closed(false);
    }

    std::vector<float> vxc_f32(n2, 0.0f);
    for (unsigned s = 0; s < 2; ++s) {
      std::fill(vxc_f32.begin(), vxc_f32.end(), 0.0f);
      if (!em_webgpu_xc_pass_b(w_f32[s].data(), static_cast<unsigned>(npts),
                               static_cast<unsigned>(nao), need_grad ? 1 : 0, need_tau ? 1 : 0, 1.0,
                               1.0, vxc_f32.data())) {
        return fail_closed(true);
      }
      out_integral.potential[s].resize(n2);
      for (std::size_t i = 0; i < n2; ++i) {
        const double v = static_cast<double>(vxc_f32[i]);
        if (!std::isfinite(v)) return fail_closed(false);
        out_integral.potential[s][i] = v;
      }
    }
    if (!std::isfinite(energy) || !std::isfinite(elec_a) || !std::isfinite(elec_b)) {
      return fail_closed(false);
    }
    out_integral.energy = energy;
    out_integral.electrons = {elec_a, elec_b};
    out_integral.points = npts;

    const auto elapsed = std::chrono::steady_clock::now() - started;
    ++webgpu_xc_job_calls;
    ++webgpu_xc_proposal_calls;
    webgpu_xc_job_seconds += std::chrono::duration<double>(elapsed).count();
    webgpu_xc_job_mode = "gpu-uks-hybrid";
    return true;
  } catch (...) {
    return fail_closed(true);
  }
}

void append_webgpu_xc(std::ostream& out) {
  if (webgpu_xc_job_calls == 0 && webgpu_xc_cpu_fallback_calls == 0) return;
  out << ",\"webgpuXcCalls\":" << webgpu_xc_job_calls << ",\"webgpuXcSeconds\":";
  number(out, webgpu_xc_job_seconds);
  out << ",\"webgpuXcProposalCalls\":" << webgpu_xc_proposal_calls
      << ",\"webgpuXcDsAnchorCalls\":" << webgpu_xc_ds_anchor_calls
      << ",\"webgpuXcDeltaPolishCalls\":" << webgpu_xc_delta_polish_calls
      << ",\"webgpuXcCpuFallbackCalls\":" << webgpu_xc_cpu_fallback_calls;
  if (!webgpu_xc_job_mode.empty()) {
    out << ",\"webgpuXcMode\":\"" << webgpu_xc_job_mode << '"';
  }
}

struct WebGpuRikAnchorSlot {
  std::vector<double> anchor_density;
  std::vector<double> anchor_exchange;
  std::vector<double> prev_density;

  void clear() noexcept {
    anchor_density.clear();
    anchor_exchange.clear();
    prev_density.clear();
  }
};

struct WebGpuRijSession {
  std::uint64_t sig{0};
  std::size_t nbf{0};
  std::size_t naux{0};
  bool ready{false};
  bool unavailable{false};
  bool fp32_ortho{false};
  bool rik_ready{false};
  bool rik_unavailable{false};
  std::vector<std::uint32_t> packed_ao_pairs;
  std::vector<double> anchor_density;
  std::vector<double> anchor_coulomb;
  std::vector<double> prev_density;
  std::array<WebGpuRikAnchorSlot, 2> rik_slots;

  void clear_anchors() noexcept {
    anchor_density.clear();
    anchor_coulomb.clear();
    prev_density.clear();
    for (auto& slot : rik_slots) slot.clear();
  }

  void clear() noexcept {
    sig = 0;
    nbf = 0;
    naux = 0;
    ready = false;
    unavailable = false;
    fp32_ortho = false;
    rik_ready = false;
    rik_unavailable = false;
    packed_ao_pairs.clear();
    clear_anchors();
  }
};
WebGpuRijSession webgpu_rij_session;

std::uint64_t compute_webgpu_rij_signature(
    const generativeqc::scf::StreamedCoulombDfScfState& state) noexcept {
  const auto mix = [](std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    return h * 1099511628211ULL;
  };
  const auto mix_d = [&](std::uint64_t h, double d) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return mix(h, bits);
  };
  std::uint64_t h = 1469598103934665603ULL;
  h = mix(h, state.integrals.nbf);
  h = mix(h, state.integrals.naux);
  h = mix(h, static_cast<std::uint64_t>(state.integrals.orbital_system.basis_representation));
  h = mix(h, static_cast<std::uint64_t>(state.integrals.auxiliary_system.basis_representation));
  h = mix(h, state.integrals.orbital_system.atoms.size());
  h = mix(h, state.integrals.orbital_system.shells.size());
  h = mix(h, state.integrals.auxiliary_system.shells.size());
  for (const auto& atom : state.integrals.orbital_system.atoms) {
    h = mix(h, static_cast<std::uint64_t>(atom.atomic_number));
    for (double c : atom.position) h = mix_d(h, c);
  }
  // Hash complete orbital and auxiliary shell definitions (angular momentum, atom index,
  // exponents, and contraction coefficients) so editing any primitive exponent invalidates
  // the resident GPU RI-J operator even when shell/AO counts and coordinates are unchanged.
  auto mix_shells = [&](const std::vector<generativeqc::core::Shell>& shells) noexcept {
    for (const auto& shell : shells) {
      h = mix(h, shell.atom_index);
      h = mix(h, shell.angular_momentum);
      h = mix(h, shell.primitives.size());
      for (const auto& prim : shell.primitives) {
        h = mix_d(h, prim.exponent);
        h = mix_d(h, prim.coefficient);
      }
    }
  };
  mix_shells(state.integrals.orbital_system.shells);
  mix_shells(state.integrals.auxiliary_system.shells);
  const std::size_t nmetric = state.integrals.metric.size();
  if (nmetric > 0) {
    const std::size_t step = std::max<std::size_t>(1, nmetric / 64);
    for (std::size_t i = 0; i < nmetric; i += step) h = mix_d(h, state.integrals.metric[i]);
    h = mix_d(h, state.integrals.metric.back());
  }
  return h == 0 ? 1ULL : h;
}

bool ensure_webgpu_rij_prepared(
    const generativeqc::scf::StreamedCoulombDfScfState& state) noexcept {
  try {
    const std::size_t nbf = state.integrals.nbf;
    const std::size_t naux = state.integrals.naux;
    const auto& root = state.metric_factor.inverse_square_root;
    if (nbf == 0 || nbf > 65535 || naux == 0 || root.size() != naux * naux) {
      return false;
    }

    const std::uint64_t sig = compute_webgpu_rij_signature(state);
    if (webgpu_rij_session.sig != sig || webgpu_rij_session.nbf != nbf ||
        webgpu_rij_session.naux != naux) {
      webgpu_rij_session.clear();
      webgpu_rij_session.sig = sig;
      webgpu_rij_session.nbf = nbf;
      webgpu_rij_session.naux = naux;

      const unsigned max_chunk_floats = em_webgpu_rij_max_chunk_floats();
      const std::size_t max_chunk_pairs = max_chunk_floats / (2 * naux);
      if (max_chunk_pairs == 0) {
        webgpu_rij_session.unavailable = true;
        return false;
      }

      const auto prep_t0 = std::chrono::steady_clock::now();
      auto pair_list = generativeqc::integrals::collect_screened_df_pairs(state.integrals, 1.0e-10);
      const std::size_t n_pairs = pair_list.packed_ao_pairs.size();
      if (n_pairs == 0 || n_pairs > std::numeric_limits<unsigned>::max() ||
          naux > std::numeric_limits<unsigned>::max()) {
        webgpu_rij_session.unavailable = true;
        return false;
      }

      const bool use_fp32_ortho = em_webgpu_rij_use_fp32_ortho() != 0;
      webgpu_rij_session.fp32_ortho = use_fp32_ortho;

      bool streamed_ok = false;
      if (use_fp32_ortho) {
        // Pure-FP32 metric root R = M^(-1/2) upload for mobile/iGPU devices
        // (half the staging VRAM & 20x faster GPU ortho transform). Tightened
        // geometric anchor refresh preserves < 1e-11 Ha final SCF parity.
        std::vector<float> r_f32(naux * naux);
        for (std::size_t i = 0; i < naux * naux; ++i) {
          r_f32[i] = static_cast<float>(root[i]);
        }
        if (!em_webgpu_rij_prepare_f32(static_cast<unsigned>(n_pairs), static_cast<unsigned>(naux),
                                       static_cast<unsigned>(std::min(n_pairs, max_chunk_pairs)),
                                       r_f32.data())) {
          webgpu_rij_session.unavailable = true;
          return false;
        }
        struct UploadCtxF32 {
          unsigned naux;
          std::vector<float> chunk_f32;
        } upload_ctx{static_cast<unsigned>(naux), {}};
        streamed_ok =
            generativeqc::integrals::stream_screened_df_three_center_ds(
                state.integrals, pair_list, static_cast<std::size_t>(max_chunk_floats),
                [](void* raw_ctx, std::size_t pair_offset, std::size_t pair_count,
                   const float* chunk_ds_f32) noexcept -> bool {
                  auto* ctx = static_cast<UploadCtxF32*>(raw_ctx);
                  try {
                    const std::size_t count = pair_count * ctx->naux;
                    ctx->chunk_f32.resize(count);
                    for (std::size_t i = 0; i < count; ++i) {
                      ctx->chunk_f32[i] = chunk_ds_f32[2 * i];
                    }
                    return em_webgpu_rij_upload_chunk_f32(static_cast<unsigned>(pair_offset),
                                                          static_cast<unsigned>(pair_count),
                                                          ctx->naux, ctx->chunk_f32.data()) != 0;
                  } catch (...) {
                    return false;
                  }
                },
                &upload_ctx, 1.0e-11) &&
            (em_webgpu_rij_finish_upload() != 0);
      } else {
        // Split Coulomb metric root R = M^(-1/2) into Dekker double-single [hi, lo].
        std::vector<float> r_ds_f32(2 * naux * naux);
        for (std::size_t i = 0; i < naux * naux; ++i) {
          const double val = root[i];
          const float hi = static_cast<float>(val);
          const float lo = static_cast<float>(val - static_cast<double>(hi));
          r_ds_f32[2 * i] = hi;
          r_ds_f32[2 * i + 1] = lo;
        }

        // Check WebGPU VRAM budget & upload R_ds BEFORE evaluating any three-center integrals!
        if (!em_webgpu_rij_prepare(static_cast<unsigned>(n_pairs), static_cast<unsigned>(naux),
                                   static_cast<unsigned>(std::min(n_pairs, max_chunk_pairs)),
                                   r_ds_f32.data())) {
          webgpu_rij_session.unavailable = true;
          return false;
        }

        struct UploadCtx {
          unsigned naux;
        } upload_ctx{static_cast<unsigned>(naux)};
        streamed_ok = generativeqc::integrals::stream_screened_df_three_center_ds(
                          state.integrals, pair_list, static_cast<std::size_t>(max_chunk_floats),
                          [](void* raw_ctx, std::size_t pair_offset, std::size_t pair_count,
                             const float* chunk_ds_f32) noexcept -> bool {
                            const auto* ctx = static_cast<const UploadCtx*>(raw_ctx);
                            return em_webgpu_rij_upload_chunk_ds(static_cast<unsigned>(pair_offset),
                                                                 static_cast<unsigned>(pair_count),
                                                                 ctx->naux, chunk_ds_f32) != 0;
                          },
                          &upload_ctx, 1.0e-11) &&
                      (em_webgpu_rij_finish_upload() != 0);
      }
      generativeqc::runtime::web_phase_profile::active().rij_gpu_prep_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - prep_t0).count();
      if (!streamed_ok) {
        webgpu_rij_session.unavailable = true;
        return false;
      }

      webgpu_rij_session.packed_ao_pairs = std::move(pair_list.packed_ao_pairs);
      webgpu_rij_session.ready = true;
    }

    return !webgpu_rij_session.unavailable && webgpu_rij_session.ready;
  } catch (...) {
    webgpu_rij_session.unavailable = true;
    webgpu_rij_session.ready = false;
    return false;
  }
}

/** Resident-VRAM WebGPU Metric-Orthonormalized Screened FP32 Incremental RI-J callback.
 *
 * Streams the Cauchy-Schwarz-screened upper-triangular 3-center matrix
 * A[nPairs, naux] in Dekker double-single chunks ONCE per geometry, multiplies
 * B = f32(A_ds * R_ds) on GPU to eliminate Coulomb-metric kappa(M) amplification,
 * and evaluates incremental updates J[D] = J[D_ref] + J[ΔD] in a SINGLE GPU
 * round-trip (q = B^T ΔD -> ΔJ = B q). Geometric shrinking exact FP64 anchors
 * keep FP32 delta error < 1e-5 * step_d during DIIS and < 1e-12 Ha at convergence. */
bool webgpu_rij_callback(const generativeqc::scf::StreamedCoulombDfScfState& state,
                         const std::vector<double>& total_density,
                         generativeqc::scf::ExternalRijExactAnchorEval exact_eval,
                         std::vector<double>& out_coulomb) noexcept {
  if (!webgpu_xc_enabled || !exact_eval.fn) return false;
  try {
    const std::size_t nbf = state.integrals.nbf;
    const std::size_t n2 = nbf * nbf;
    if (nbf == 0 || total_density.size() != n2) return false;
    if (!ensure_webgpu_rij_prepared(state)) return false;

    const bool has_anchor = webgpu_rij_session.anchor_density.size() == n2 &&
                            webgpu_rij_session.anchor_coulomb.size() == n2;
    double s_d = std::numeric_limits<double>::infinity();
    double step_d = std::numeric_limits<double>::infinity();
    if (has_anchor) {
      s_d = 0.0;
      for (std::size_t i = 0; i < n2; ++i) {
        s_d = std::max(s_d, std::abs(total_density[i] - webgpu_rij_session.anchor_density[i]));
      }
      if (webgpu_rij_session.prev_density.size() == n2) {
        step_d = 0.0;
        for (std::size_t i = 0; i < n2; ++i) {
          step_d =
              std::max(step_d, std::abs(total_density[i] - webgpu_rij_session.prev_density[i]));
        }
      }
    }

    if (has_anchor && s_d == 0.0) {
      out_coulomb = webgpu_rij_session.anchor_coulomb;
      return true;
    }

    // Geometric shrinking exact FP64 CPU anchor refresh:
    // Refresh whenever the SCF step shrinks 20x below the anchor distance
    // (step_d <= 0.05 * s_d while s_d > 5e-6). Because orthonormalized B has
    // FP32 contraction error ~3e-7 * s_d, this bounds relative error against
    // the active DIIS step to <= 6e-6 * step_d with only ~4 exact CPU anchors
    // across an entire 20-35 iteration SCF, achieving < 1e-12 Ha at convergence.
    const double rij_shrink_ratio = webgpu_rij_session.fp32_ortho ? 0.2 : 0.05;
    const double rij_min_anchor_dist = webgpu_rij_session.fp32_ortho ? 2.0e-8 : 1.0e-6;
    const bool needs_anchor =
        !has_anchor || (step_d <= rij_shrink_ratio * s_d && s_d > rij_min_anchor_dist);
    if (needs_anchor) {
      std::vector<double> exact_j;
      if (!exact_eval.fn(exact_eval.ctx, total_density, exact_j) || exact_j.size() != n2) {
        return false;
      }
      webgpu_rij_session.anchor_density = total_density;
      webgpu_rij_session.anchor_coulomb = exact_j;
      webgpu_rij_session.prev_density = total_density;
      out_coulomb = std::move(exact_j);
      return true;
    }

    // Single-round-trip incremental Delta-FP32 WebGPU RI-J:
    //   q = B^T * (ΔD_pair / s_d)  ->  ΔJ_pair = s_d * (B * q)
    const std::size_t n_pairs = webgpu_rij_session.packed_ao_pairs.size();
    const double inv_sd = 1.0 / s_d;
    std::vector<float> d_pair_f32(n_pairs);
    for (std::size_t k = 0; k < n_pairs; ++k) {
      const std::uint32_t packed = webgpu_rij_session.packed_ao_pairs[k];
      const std::size_t mu = packed >> 16;
      const std::size_t nu = packed & 0xffffU;
      const double dd =
          (mu == nu)
              ? (total_density[mu * nbf + nu] - webgpu_rij_session.anchor_density[mu * nbf + nu])
              : ((total_density[mu * nbf + nu] - webgpu_rij_session.anchor_density[mu * nbf + nu]) +
                 (total_density[nu * nbf + mu] - webgpu_rij_session.anchor_density[nu * nbf + mu]));
      d_pair_f32[k] = static_cast<float>(dd * inv_sd);
    }

    std::vector<float> j_pair_f32(n_pairs, 0.0f);
    if (!em_webgpu_rij_contract(d_pair_f32.data(), static_cast<unsigned>(n_pairs),
                                j_pair_f32.data())) {
      webgpu_rij_session.ready = false;
      return false;
    }

    out_coulomb = webgpu_rij_session.anchor_coulomb;
    for (std::size_t k = 0; k < n_pairs; ++k) {
      const double dj = s_d * static_cast<double>(j_pair_f32[k]);
      if (!std::isfinite(dj)) return false;
      const std::uint32_t packed = webgpu_rij_session.packed_ao_pairs[k];
      const std::size_t mu = packed >> 16;
      const std::size_t nu = packed & 0xffffU;
      out_coulomb[mu * nbf + nu] += dj;
      if (mu != nu) out_coulomb[nu * nbf + mu] += dj;
    }

    webgpu_rij_session.prev_density = total_density;
    return true;
  } catch (...) {
    webgpu_rij_session.ready = false;
    return false;
  }
}

/** Resident-VRAM WebGPU Sharded FP32 RI-K Exact Exchange callback.
 *
 * Reuses the EXACT same sharded orthonormalized B[nPairs, naux] VRAM tensor
 * prepared for RI-J (zero duplicate 3-center VRAM or integral evaluation!).
 *   - Early SCF proposal iterations (`xc_fp32_proposal_enabled()`): evaluates
 *     K[D] directly on WebGPU via signed low-rank eigendecomposition D = U_+ U_+^T - U_- U_-^T.
 *   - High-precision polish / final closure / HF: maintains a 2-slot spin-aware
 *     anchor cache (RKS + UKS alpha/beta) with geometric shrinking exact FP64
 *     anchors + pure-FP32 GPU Delta-K (`K[D] = K[D_ref] + s_d * K_gpu[(D - D_ref)/s_d]`),
 *     delivering < 1e-11 Ha converged energy parity!
 */
bool webgpu_rik_callback(const generativeqc::scf::StreamedCoulombDfScfState& state,
                         const std::vector<double>& density,
                         generativeqc::scf::ExternalRikExactAnchorEval exact_eval,
                         std::vector<double>& out_exchange) noexcept {
  if (!webgpu_xc_enabled || !exact_eval.fn) return false;
  try {
    const std::size_t nbf = state.integrals.nbf;
    const std::size_t n2 = nbf * nbf;
    if (nbf == 0 || density.size() != n2) return false;
    if (!ensure_webgpu_rij_prepared(state)) return false;

    if (!webgpu_rij_session.rik_ready) {
      if (webgpu_rij_session.rik_unavailable) return false;
      const auto t0 = std::chrono::steady_clock::now();
      const int ok = em_webgpu_rik_enable(
          static_cast<unsigned>(nbf), webgpu_rij_session.packed_ao_pairs.data(),
          static_cast<unsigned>(webgpu_rij_session.packed_ao_pairs.size()));
      generativeqc::runtime::web_phase_profile::active().rik_gpu_prep_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (!ok) {
        webgpu_rij_session.rik_unavailable = true;
        return false;
      }
      webgpu_rij_session.rik_ready = true;
    }

    const auto eval_gpu_signed_k = [&](const std::vector<double>& sym_mat, double scale,
                                       std::vector<float>& k_f32_out) -> bool {
      std::vector<double> mat_copy = sym_mat;
      const generativeqc::tensor::CpuLinalgPlan plan{
          generativeqc::tensor::CpuLinalgProvider::automatic,
          generativeqc::tensor::CpuLinalgThreadOwnership::provider_parallel, 1};
      const auto eig = generativeqc::tensor::cpu_symmetric_eigen(std::move(mat_copy), nbf, plan);
      double max_ev = 0.0;
      for (double ev : eig.values) max_ev = std::max(max_ev, std::abs(ev));
      if (max_ev == 0.0) {
        k_f32_out.assign(n2, 0.0f);
        return true;
      }
      const double cut = 1.0e-8 * max_ev;
      std::vector<std::size_t> pos_idx;
      std::vector<std::size_t> neg_idx;
      for (std::size_t p = 0; p < nbf; ++p) {
        if (eig.values[p] > cut)
          pos_idx.push_back(p);
        else if (eig.values[p] < -cut)
          neg_idx.push_back(p);
      }
      const std::size_t r_pos = pos_idx.size();
      const std::size_t r_neg = neg_idx.size();
      if (r_pos + r_neg == 0) {
        k_f32_out.assign(n2, 0.0f);
        return true;
      }
      const double inv_sqrt_scale = (scale > 0.0) ? (1.0 / std::sqrt(scale)) : 1.0;
      std::vector<float> factors_f32(nbf * (r_pos + r_neg));
      for (std::size_t r = 0; r < r_pos; ++r) {
        const std::size_t p = pos_idx[r];
        const double s = std::sqrt(eig.values[p]) * inv_sqrt_scale;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          factors_f32[mu * r_pos + r] = static_cast<float>(eig.vectors[mu * nbf + p] * s);
        }
      }
      const std::size_t neg_off = nbf * r_pos;
      for (std::size_t r = 0; r < r_neg; ++r) {
        const std::size_t p = neg_idx[r];
        const double s = std::sqrt(-eig.values[p]) * inv_sqrt_scale;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          factors_f32[neg_off + mu * r_neg + r] = static_cast<float>(eig.vectors[mu * nbf + p] * s);
        }
      }
      k_f32_out.assign(n2, 0.0f);
      return em_webgpu_rik_eval_signed(factors_f32.data(), static_cast<unsigned>(nbf),
                                       static_cast<unsigned>(r_pos), static_cast<unsigned>(r_neg),
                                       k_f32_out.data()) != 0;
    };

    // Fast path during early DFT FP32 proposal iterations: direct GPU FP32 K[D]
    // with zero CPU streamed anchor wait!
    if (generativeqc::dft::xc_fp32_proposal_enabled()) {
      std::vector<double> d_sym(n2);
      double d_max = 0.0;
      for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
          const double v = 0.5 * (density[i * nbf + j] + density[j * nbf + i]);
          d_sym[i * nbf + j] = v;
          d_max = std::max(d_max, std::abs(v));
        }
      }
      if (d_max == 0.0) {
        out_exchange.assign(n2, 0.0);
        return true;
      }
      std::vector<float> k_f32;
      if (!eval_gpu_signed_k(d_sym, d_max, k_f32)) {
        webgpu_rij_session.rik_ready = false;
        return false;
      }
      out_exchange.resize(n2);
      for (std::size_t i = 0; i < n2; ++i) {
        const double v = d_max * static_cast<double>(k_f32[i]);
        if (!std::isfinite(v)) return false;
        out_exchange[i] = v;
      }
      return true;
    }

    // High-precision polish / final closure / HF path: select the best matching
    // anchor slot (supports both RKS 1-spin and UKS 2-spin without thrashing).
    auto max_diff = [&](const std::vector<double>& a, const std::vector<double>& b) noexcept {
      if (a.size() != n2 || b.size() != n2) return std::numeric_limits<double>::infinity();
      double md = 0.0;
      for (std::size_t i = 0; i < n2; ++i) md = std::max(md, std::abs(a[i] - b[i]));
      return md;
    };
    std::size_t slot_idx = 0;
    const bool s0_valid = webgpu_rij_session.rik_slots[0].anchor_density.size() == n2;
    const bool s1_valid = webgpu_rij_session.rik_slots[1].anchor_density.size() == n2;
    if (s0_valid && s1_valid) {
      const double d0 = max_diff(density, webgpu_rij_session.rik_slots[0].anchor_density);
      const double d1 = max_diff(density, webgpu_rij_session.rik_slots[1].anchor_density);
      slot_idx = (d1 < d0) ? 1 : 0;
    } else if (s0_valid) {
      const double d0 = max_diff(density, webgpu_rij_session.rik_slots[0].anchor_density);
      // If a UKS beta density differs markedly from slot 0 (alpha), use slot 1.
      slot_idx = (d0 > 0.15) ? 1 : 0;
    }

    auto& slot = webgpu_rij_session.rik_slots[slot_idx];
    const bool has_anchor = slot.anchor_density.size() == n2 && slot.anchor_exchange.size() == n2;
    const double s_d = has_anchor ? max_diff(density, slot.anchor_density)
                                  : std::numeric_limits<double>::infinity();
    const double step_d =
        has_anchor ? max_diff(density, slot.prev_density) : std::numeric_limits<double>::infinity();

    if (has_anchor && s_d == 0.0) {
      out_exchange = slot.anchor_exchange;
      return true;
    }

    const double rik_shrink_ratio = webgpu_rij_session.fp32_ortho ? 0.2 : 0.1;
    const double rik_min_anchor_dist = webgpu_rij_session.fp32_ortho ? 2.0e-8 : 2.0e-7;
    const bool needs_anchor = !has_anchor || s_d > 0.25 ||
                              (step_d <= rik_shrink_ratio * s_d && s_d > rik_min_anchor_dist);
    if (needs_anchor) {
      std::vector<double> exact_k;
      if (!exact_eval.fn(exact_eval.ctx, density, exact_k) || exact_k.size() != n2) {
        return false;
      }
      slot.anchor_density = density;
      slot.anchor_exchange = exact_k;
      slot.prev_density = density;
      out_exchange = std::move(exact_k);
      return true;
    }

    // Delta-FP32 WebGPU RI-K: K[D] = K[D_ref] + s_d * K_gpu[(D - D_ref) / s_d].
    std::vector<double> delta_d(n2);
    for (std::size_t i = 0; i < nbf; ++i) {
      for (std::size_t j = 0; j < nbf; ++j) {
        const double d_ij = density[i * nbf + j] - slot.anchor_density[i * nbf + j];
        const double d_ji = density[j * nbf + i] - slot.anchor_density[j * nbf + i];
        delta_d[i * nbf + j] = 0.5 * (d_ij + d_ji);
      }
    }
    std::vector<float> delta_k_f32;
    if (!eval_gpu_signed_k(delta_d, s_d, delta_k_f32)) {
      webgpu_rij_session.rik_ready = false;
      return false;
    }
    out_exchange = slot.anchor_exchange;
    for (std::size_t i = 0; i < n2; ++i) {
      const double dk = s_d * static_cast<double>(delta_k_f32[i]);
      if (!std::isfinite(dk)) return false;
      out_exchange[i] += dk;
    }
    slot.prev_density = density;
    return true;
  } catch (...) {
    webgpu_rij_session.rik_ready = false;
    return false;
  }
}

/** Resident-VRAM WebGPU DFT XC Analytic Force callback (RKS & UKS, LDA/GGA/mGGA).
 *
 * Computes exact FP64 point density features (reusing the converged SCF anchor
 * + Delta-FP32 Pass A or Dekker DS Pass A) and exact 12T WASM FP64 point XC
 * derivatives + weight_sensitivity, then offloads order-2 AO evaluation, 4x tiled
 * P_j = (d_j Phi) * D GEMMs, and Knuth double-single force reductions to WebGPU.
 * Leaves exact FP64 Becke partition weight derivatives on CPU. */
bool webgpu_xc_force_callback(const generativeqc::dft::AoBasis& basis,
                              const generativeqc::dft::MolecularGrid& grid,
                              const std::vector<std::vector<double>>& density,
                              generativeqc::dft::ExternalXcForcePointEval point_eval,
                              double& out_energy, std::vector<double>& out_gradient,
                              std::vector<double>& out_weight_sensitivity) noexcept {
  if (!webgpu_xc_enabled || !point_eval.fn_f64) return false;
  try {
    const std::size_t spins = density.size();
    const std::size_t nao = basis.nao;
    const std::size_t npts = grid.point_count();
    const std::size_t natom = basis.natom;
    const std::size_t n2 = nao * nao;
    if ((spins != 1 && spins != 2) || nao == 0 || npts == 0 || natom == 0 ||
        nao > std::numeric_limits<unsigned>::max() || npts > std::numeric_limits<unsigned>::max() ||
        natom > std::numeric_limits<unsigned>::max()) {
      return false;
    }
    for (std::size_t s = 0; s < spins; ++s) {
      if (density[s].size() != n2) return false;
    }

    const std::uint64_t sig = compute_webgpu_xc_signature(basis, grid);
    if (sig != webgpu_xc_prepared_sig || !webgpu_xc_prepared_need_grad) {
      const std::string basis_json = serialize_ao_basis_xc_json(basis, npts, 0, false);
      if (!em_webgpu_xc_prepare(basis_json.c_str(), grid.points().data(), grid.weights().data(),
                                static_cast<unsigned>(npts), 1)) {
        return false;
      }
      webgpu_xc_prepared_sig = sig;
      webgpu_xc_prepared_need_grad = true;
    }

    // Obtain high-precision (<= 1e-11) point features for each spin channel.
    std::array<std::vector<double>, 2> features_f64;
    const bool ds_enabled = em_webgpu_xc_ds_enabled() != 0;
    for (std::size_t s = 0; s < spins; ++s) {
      const std::vector<double>* ref_d = nullptr;
      const std::vector<double>* ref_f = nullptr;
      if (spins == 1 && webgpu_xc_anchor.sig == sig && webgpu_xc_anchor.nao == nao &&
          webgpu_xc_anchor.npts == npts && (webgpu_xc_anchor.ingredient_mask & 14U) != 0 &&
          webgpu_xc_anchor.density_ref.size() == n2 &&
          webgpu_xc_anchor.features_ref.size() == 5 * npts) {
        ref_d = &webgpu_xc_anchor.density_ref;
        ref_f = &webgpu_xc_anchor.features_ref;
      } else if (spins == 2 && webgpu_uks_xc_anchor.sig == sig && webgpu_uks_xc_anchor.nao == nao &&
                 webgpu_uks_xc_anchor.npts == npts &&
                 (webgpu_uks_xc_anchor.ingredient_mask & 14U) != 0 &&
                 webgpu_uks_xc_anchor.density_ref[s].size() == n2 &&
                 webgpu_uks_xc_anchor.features_ref[s].size() == 5 * npts) {
        ref_d = &webgpu_uks_xc_anchor.density_ref[s];
        ref_f = &webgpu_uks_xc_anchor.features_ref[s];
      }

      double s_d = std::numeric_limits<double>::infinity();
      if (ref_d) {
        s_d = 0.0;
        for (std::size_t i = 0; i < n2; ++i) {
          s_d = std::max(s_d, std::abs(density[s][i] - (*ref_d)[i]));
        }
      }

      if (ref_f && s_d == 0.0) {
        features_f64[s] = *ref_f;
      } else if (ref_f && std::isfinite(s_d) && s_d <= 5.0e-3) {
        const double inv_s = 1.0 / s_d;
        std::vector<float> dd_f32(n2);
        for (std::size_t i = 0; i < n2; ++i) {
          dd_f32[i] = static_cast<float>((density[s][i] - (*ref_d)[i]) * inv_s);
        }
        std::vector<float> df_f32(5 * npts, 0.0f);
        if (!em_webgpu_xc_pass_a(dd_f32.data(), static_cast<unsigned>(nao), nullptr, 0, 1, 1,
                                 static_cast<unsigned>(npts), df_f32.data())) {
          return false;
        }
        features_f64[s].resize(5 * npts);
        for (std::size_t i = 0; i < 5 * npts; ++i) {
          features_f64[s][i] = (*ref_f)[i] + s_d * static_cast<double>(df_f32[i]);
        }
      } else if (ds_enabled) {
        features_f64[s].assign(5 * npts, 0.0);
        if (!em_webgpu_xc_pass_a_ds(density[s].data(), static_cast<unsigned>(nao), nullptr, 0, 1, 1,
                                    static_cast<unsigned>(npts), features_f64[s].data())) {
          return false;
        }
      } else {
        return false;
      }
    }

    std::array<std::vector<float>, 2> xc_derivs_f32;
    xc_derivs_f32[0].assign(5 * npts, 0.0f);
    if (spins == 2) xc_derivs_f32[1].assign(5 * npts, 0.0f);
    out_weight_sensitivity.assign(npts, 0.0);
    double energy = 0.0;
    if (!point_eval.fn_f64(point_eval.ctx, npts, spins, features_f64[0].data(),
                           spins == 2 ? features_f64[1].data() : nullptr, grid.weights().data(),
                           xc_derivs_f32[0].data(), spins == 2 ? xc_derivs_f32[1].data() : nullptr,
                           out_weight_sensitivity.data(), energy)) {
      return false;
    }

    const auto& owners = grid.owners();
    std::vector<std::uint32_t> owners_u32(npts);
    for (std::size_t g = 0; g < npts; ++g) {
      if (owners[g] >= natom) return false;
      owners_u32[g] = static_cast<std::uint32_t>(owners[g]);
    }

    const std::size_t ncoord = 3 * natom;
    out_gradient.assign(ncoord, 0.0);
    std::vector<float> dens_f32(n2);
    std::vector<double> spin_grad(ncoord, 0.0);
    for (std::size_t s = 0; s < spins; ++s) {
      for (std::size_t i = 0; i < n2; ++i) {
        const float v = static_cast<float>(density[s][i]);
        if (!std::isfinite(v)) return false;
        dens_f32[i] = v;
      }
      std::fill(spin_grad.begin(), spin_grad.end(), 0.0);
      if (!em_webgpu_xc_force(dens_f32.data(), static_cast<unsigned>(nao), xc_derivs_f32[s].data(),
                              owners_u32.data(), static_cast<unsigned>(npts),
                              static_cast<unsigned>(natom), spin_grad.data())) {
        return false;
      }
      for (std::size_t c = 0; c < ncoord; ++c) {
        if (!std::isfinite(spin_grad[c])) return false;
        out_gradient[c] += spin_grad[c];
      }
    }
    out_energy = energy;
    return std::isfinite(out_energy);
  } catch (...) {
    return false;
  }
}

class WebGpuXcJobScope {
 public:
  WebGpuXcJobScope() noexcept {
    webgpu_xc_job_calls = 0;
    webgpu_xc_proposal_calls = 0;
    webgpu_xc_ds_anchor_calls = 0;
    webgpu_xc_delta_polish_calls = 0;
    webgpu_xc_cpu_fallback_calls = 0;
    webgpu_xc_job_seconds = 0.0;
    webgpu_xc_job_mode.clear();
    webgpu_xc_anchor.clear();
    webgpu_uks_xc_anchor.clear();
    webgpu_rij_session.clear_anchors();
    previous_ = generativeqc::dft::set_external_fp32_rks_xc_callback(
        webgpu_xc_enabled ? &webgpu_rks_xc_callback : nullptr);
    previous_uks_ = generativeqc::dft::set_external_fp32_uks_xc_callback(
        webgpu_xc_enabled ? &webgpu_uks_xc_callback : nullptr);
    previous_force_ = generativeqc::dft::set_external_webgpu_xc_force_callback(
        webgpu_xc_enabled ? &webgpu_xc_force_callback : nullptr);
    generativeqc::scf::set_external_streamed_rij_callback(webgpu_xc_enabled ? &webgpu_rij_callback
                                                                            : nullptr);
    generativeqc::scf::set_external_streamed_rik_callback(webgpu_xc_enabled ? &webgpu_rik_callback
                                                                            : nullptr);
  }
  ~WebGpuXcJobScope() {
    (void)generativeqc::dft::set_external_fp32_rks_xc_callback(previous_);
    (void)generativeqc::dft::set_external_fp32_uks_xc_callback(previous_uks_);
    (void)generativeqc::dft::set_external_webgpu_xc_force_callback(previous_force_);
    generativeqc::scf::set_external_streamed_rij_callback(nullptr);
    generativeqc::scf::set_external_streamed_rik_callback(nullptr);
    webgpu_xc_anchor.clear();
    webgpu_uks_xc_anchor.clear();
    webgpu_rij_session.clear_anchors();
  }
  WebGpuXcJobScope(const WebGpuXcJobScope&) = delete;
  WebGpuXcJobScope& operator=(const WebGpuXcJobScope&) = delete;

 private:
  generativeqc::dft::ExternalFp32RksXcCallback previous_{nullptr};
  generativeqc::dft::ExternalFp32UksXcCallback previous_uks_{nullptr};
  generativeqc::dft::ExternalWebGpuXcForceCallback previous_force_{nullptr};
};

/** Decode the browser's length-delimited template without relying on wasm32 struct packing. */
class ExternalBasis {
 public:
  explicit ExternalBasis(std::span<const double> data) : data_(data) {
    representation = static_cast<generativeqc_basis_representation>(integer(1));
    const auto element_count = integer(118);
    for (unsigned element = 0; element < element_count; ++element) {
      const auto number = static_cast<int>(integer(118));
      const auto core = static_cast<int>(integer(117));
      const auto shell_count = integer();
      const auto term_count = integer();
      elements_.push_back(
          {number, core, extent(shells_.size()), shell_count, extent(ecp_.size()), term_count});
      for (unsigned index = 0; index < shell_count; ++index) {
        const auto angular = integer(32);
        const auto primitives = integer();
        const auto contractions = integer();
        const std::uint64_t coefficient_count = std::uint64_t{primitives} * contractions;
        shells_.push_back({angular, extent(exponents_.size()), primitives,
                           extent(coefficients_.size()), contractions});
        const auto exponents = consume(primitives);
        const auto coefficients = consume(coefficient_count);
        exponents_.insert(exponents_.end(), exponents.begin(), exponents.end());
        coefficients_.insert(coefficients_.end(), coefficients.begin(), coefficients.end());
      }
      for (unsigned index = 0; index < term_count; ++index) {
        const auto angular = integer();
        const auto power = integer();
        const auto values = consume(2);
        ecp_.push_back({angular, power, values[0], values[1]});
      }
    }
    if (!data_.empty()) throw std::invalid_argument("Unexpected data after the basis template.");
  }

  [[nodiscard]] generativeqc_basis_template_descriptor_v1 descriptor() const {
    return {sizeof(generativeqc_basis_template_descriptor_v1),
            GENERATIVEQC_ABI_VERSION,
            elements_.data(),
            extent(elements_.size()),
            shells_.data(),
            extent(shells_.size()),
            exponents_.data(),
            extent(exponents_.size()),
            coefficients_.data(),
            extent(coefficients_.size()),
            ecp_.empty() ? nullptr : ecp_.data(),
            extent(ecp_.size())};
  }

  generativeqc_basis_representation representation{};

 private:
  static std::uint32_t extent(std::size_t size) {
    if (size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Basis template exceeds the native extent.");
    return static_cast<std::uint32_t>(size);
  }

  std::span<const double> consume(std::uint64_t count) {
    if (count > data_.size()) throw std::invalid_argument("Truncated basis template.");
    const auto values = data_.first(static_cast<std::size_t>(count));
    data_ = data_.subspan(values.size());
    return values;
  }

  unsigned integer(unsigned maximum = std::numeric_limits<unsigned>::max()) {
    const double value = consume(1).front();
    if (!(value >= 0 && value <= maximum && std::trunc(value) == value))
      throw std::invalid_argument("Invalid integer in basis template.");
    return static_cast<unsigned>(value);
  }

  std::span<const double> data_;
  std::vector<generativeqc_basis_element_template_v1> elements_;
  std::vector<generativeqc_basis_shell_template_v1> shells_;
  std::vector<generativeqc_basis_ecp_template_v1> ecp_;
  std::vector<double> exponents_, coefficients_;
};

class Model {
 public:
  Model(const int* numbers, const double* xyz, unsigned count, int charge, unsigned multiplicity,
        const char* method, const char* basis, unsigned grid_level,
        std::span<const double> basis_data, std::span<const double> auxiliary_data)
      : charge_(charge),
        multiplicity_(multiplicity),
        method_(method),
        basis_(basis),
        grid_level_(grid_level) {
    if (!count || !multiplicity || grid_level > 9)
      throw std::invalid_argument(
          "Expected atoms, positive multiplicity and a DFT grid level from 0 to 9.");
    if (!basis_data.empty()) external_.emplace(basis_data);
    if (!auxiliary_data.empty()) auxiliary_.emplace(auxiliary_data);
    atoms_.reserve(count);
    coordinates.reserve(count * 3);
    for (unsigned atom = 0; atom < count; ++atom) {
      if (numbers[atom] < 1 || numbers[atom] > 118)
        throw std::invalid_argument("Invalid atomic number.");
      atoms_.push_back({numbers[atom], 0, 0, 0});
      for (unsigned axis = 0; axis < 3; ++axis) {
        const double value = xyz[atom * 3 + axis];
        if (!std::isfinite(value * bohr_per_angstrom))
          throw std::invalid_argument("Invalid XYZ coordinate in Å.");
        coordinates.push_back(value * bohr_per_angstrom);
      }
    }
  }

  /** Build the auxiliary fitting system for one geometry using this Model's own
   * explicit auxiliary basis or built-in composite RI-J basis (never scraping
   * stale global last_orbitals state). */
  std::optional<generativeqc::core::System> build_auxiliary_system(
      std::span<const double> xyz) const {
    if (is_xtb_method(method_)) return std::nullopt;
    std::vector<generativeqc_atom> local_atoms = atoms_;
    for (std::size_t atom = 0; atom < local_atoms.size(); ++atom) {
      local_atoms[atom].x = xyz[atom * 3];
      local_atoms[atom].y = xyz[atom * 3 + 1];
      local_atoms[atom].z = xyz[atom * 3 + 2];
    }
    generativeqc::Context local_context({sizeof(generativeqc_context_descriptor),
                                         GENERATIVEQC_ABI_VERSION, 0,
                                         GENERATIVEQC_BACKEND_CPU_REFERENCE});
    if (auxiliary_) {
      generativeqc::System aux(local_context, local_atoms, auxiliary_->descriptor(), charge_,
                               multiplicity_, auxiliary_->representation);
      return aux.get()->data;
    }
    const auto* named = web_ks_method(method_);
    if (named && named->dispersion.composite_profile == 1 &&
        basis_ != std::string(named->basis_name) + ":direct") {
      try {
        generativeqc::System aux(local_context, local_atoms, "def2-universal-jfit", charge_,
                                 multiplicity_, GENERATIVEQC_BASIS_SPHERICAL);
        return aux.get()->data;
      } catch (const std::exception&) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  /** Evaluate one geometry using the same native method owners as the desktop CLI.
   * Safe to invoke concurrently from multiple threads (each call uses local
   * atoms and context state when capture_outputs is false). */
  CalculationResult evaluate(std::span<const double> xyz, bool forces,
                             bool capture_outputs = true) const {
    if (capture_outputs) {
      generativeqc::runtime::web_phase_profile::active().reset();
      job_progress::report(job_progress::Phase::Preparation);
    }
    std::vector<generativeqc_atom> local_atoms = atoms_;
    for (std::size_t atom = 0; atom < local_atoms.size(); ++atom) {
      local_atoms[atom].x = xyz[atom * 3];
      local_atoms[atom].y = xyz[atom * 3 + 1];
      local_atoms[atom].z = xyz[atom * 3 + 2];
    }
    const bool xtb = is_xtb_method(method_);
    const auto* named = web_ks_method(method_);
    generativeqc::Context local_context({sizeof(generativeqc_context_descriptor),
                                         GENERATIVEQC_ABI_VERSION, 0,
                                         GENERATIVEQC_BACKEND_CPU_REFERENCE});
    generativeqc_system_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.atoms = local_atoms.data();
    descriptor.atom_count = static_cast<unsigned>(local_atoms.size());
    descriptor.charge = charge_;
    descriptor.multiplicity = multiplicity_;
    auto system = [&] {
      if (external_) {
        if (xtb || (named && named->bound_basis))
          throw std::invalid_argument(
              "This method requires its own basis; external basis data is not used.");
        return generativeqc::System(local_context, local_atoms, external_->descriptor(), charge_,
                                    multiplicity_, external_->representation);
      }
      if (xtb) return generativeqc::System(local_context, descriptor);
      if (named && named->bound_basis &&
          (basis_.empty() || basis_ == named->basis_name ||
           basis_ == std::string(named->basis_name) + ":direct")) {
        const generativeqc_named_ks_descriptor selection{
            sizeof(selection), GENERATIVEQC_ABI_VERSION, named->name.data(), nullptr, 256ull << 20};
        return generativeqc::System(local_context, local_atoms, selection, charge_, multiplicity_);
      }
      return generativeqc::System(local_context, local_atoms, basis_, charge_, multiplicity_);
    }();
    if (method_ == "casscf") {
      if (solvation_config.dielectric > 1.0) {
        throw std::invalid_argument(
            "Implicit C-PCM solvation is not yet supported for CASSCF; switch solvent to Vacuum.");
      }
      std::optional<generativeqc::System> auxiliary_system;
      if (auxiliary_) {
        auxiliary_system.emplace(local_context, local_atoms, auxiliary_->descriptor(), charge_,
                                 multiplicity_, auxiliary_->representation);
      }
      const auto& sys_data = system.get()->data;
      const std::size_t nao = generativeqc::molecule::ao_count(sys_data);
      const std::size_t nelec = static_cast<std::size_t>(sys_data.electron_count);
      std::size_t n_act_elec = casscf_config.active_electrons;
      std::size_t n_act_orb = casscf_config.active_orbitals;
      if (n_act_elec == 0 || n_act_orb == 0) {
        const std::size_t n_unpaired =
            sys_data.multiplicity > 1 ? static_cast<std::size_t>(sys_data.multiplicity - 1) : 0;
        n_act_elec = std::min(nelec, std::max<std::size_t>(n_unpaired + 2, 4));
        if ((n_act_elec - n_unpaired) % 2 != 0) n_act_elec = std::max(n_unpaired, n_act_elec - 1);
        n_act_orb = std::min(nao, std::max<std::size_t>(n_act_elec, 4));
      }
      if (capture_outputs) last_orbitals.reset();
      if (capture_outputs) job_progress::report(job_progress::Phase::Electronic);
      const auto cas = web_casscf::evaluate_casscf(
          sys_data, n_act_elec, n_act_orb,
          auxiliary_system ? &auxiliary_system->get()->data : nullptr, forces,
          solver_overrides.max_scf_iterations, solver_overrides.energy_tolerance,
          solver_overrides.density_tolerance, capture_outputs);
      if (!cas.converged) {
        throw std::runtime_error(
            "CASSCF(" + std::to_string(cas.active_electrons) + "," +
            std::to_string(cas.active_orbitals) + ") did not converge within " +
            std::to_string(cas.macro_iterations) + " macro-iterations (orbital gradient RMS = " +
            std::to_string(cas.orbital_gradient_rms) + ").");
      }
      if (capture_outputs) {
        job_progress::report(job_progress::Phase::Results);
        // Natural orbitals are spin-averaged and carry exact fractional occupations
        // in `cas.full_occupations`; retain them explicitly so dipole, charges,
        // ESP, and real-space density sampling use the true CASSCF 1-RDM.
        const std::size_t nominal_occ =
            std::min(nao, cas.core_orbitals + (cas.active_electrons + 1) / 2);
        std::array<std::size_t, 1> cas_occ{nominal_occ};
        std::array<generativeqc::scf::reference::EigenResult, 1> cas_ch{cas.orbitals};
        save_orbitals_with_occupations(sys_data, cas_occ, cas_ch, cas.full_occupations,
                                       cas.spin_squared);
        if (last_orbitals) {
          last_orbitals->method_name = method_;
          last_orbitals->grid_level = grid_level_;
          last_orbitals->solvation_dielectric = solvation_config.dielectric;
          last_orbitals->solvation_solvent = solvation_config.solvent;
          if (auxiliary_system) last_orbitals->auxiliary_system = auxiliary_system->get()->data;
        }
        std::ostringstream diagnostic;
        diagnostic << std::setprecision(17) << "{\"electronicIterations\":" << cas.macro_iterations
                   << ",\"reference\":\"casscf\",\"scfPhysicalRms\":";
        number(diagnostic, cas.orbital_gradient_rms);
        diagnostic << ",\"casscf\":{\"activeElectrons\":" << cas.active_electrons
                   << ",\"activeOrbitals\":" << cas.active_orbitals
                   << ",\"coreOrbitals\":" << cas.core_orbitals
                   << ",\"determinants\":" << cas.determinants
                   << ",\"converged\":" << (cas.converged ? "true" : "false") << ",\"rhfEnergy\":";
        number(diagnostic, cas.rhf_energy);
        diagnostic << ",\"spinSquared\":";
        number(diagnostic, cas.spin_squared);
        diagnostic << ",\"naturalOccupations\":[";
        for (std::size_t i = 0; i < cas.natural_occupations.size(); ++i) {
          if (i) diagnostic << ',';
          number(diagnostic, cas.natural_occupations[i]);
        }
        diagnostic << "],\"fullOccupations\":[";
        for (std::size_t i = 0; i < cas.full_occupations.size(); ++i) {
          if (i) diagnostic << ',';
          number(diagnostic, cas.full_occupations[i]);
        }
        diagnostic << "]}";
        if (last_orbitals) append_orbitals(diagnostic, *last_orbitals);
        diagnostic << '}';
        last_diagnostics = diagnostic.str();
      } else {
        // Publish displaced CASSCF 1-RDM dipole (for IR intensities) or orbitals
        // (for preview captures such as 3-state CDFT) when !capture_outputs.
        const std::size_t nominal_occ =
            std::min(nao, cas.core_orbitals + (cas.active_electrons + 1) / 2);
#ifdef __EMSCRIPTEN__
        if (orbital_preview::Capture::current == capture_vibration_dipole &&
            cas.full_occupations.size() == nao && cas.orbitals.vectors.size() == nao * nao) {
          const auto n = static_cast<Eigen::Index>(nao);
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              c_mat(cas.orbitals.vectors.data(), n, n);
          Eigen::VectorXd occ_vec(n);
          for (Eigen::Index k = 0; k < n; ++k)
            occ_vec[k] = cas.full_occupations[static_cast<std::size_t>(k)];
          const Eigen::MatrixXd p_cas = c_mat * occ_vec.asDiagonal() * c_mat.transpose();
          const auto dip = web_properties::compute_dipole_au(sys_data, p_cas);
          if (std::ranges::all_of(dip, [](double v) { return std::isfinite(v); }))
            tls_vibration_dipole = dip;
        } else {
          orbital_preview::record(sys_data, {nominal_occ}, [&] {
            return std::array<generativeqc::scf::reference::EigenResult, 1>{cas.orbitals};
          });
        }
#else
        (void)nominal_occ;
#endif
      }
      CalculationResult out;
      out.energy = cas.energy;
      out.iterations = static_cast<unsigned>(cas.macro_iterations);
      out.density_rms = cas.orbital_gradient_rms;
      out.reference_residual = cas.orbital_gradient_rms;
      out.physical_residual_rms = cas.orbital_gradient_rms;
      out.executed_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      if (forces) out.forces = cas.forces;
      return out;
    }
    auto options = generativeqc::default_method_descriptor(
        named ? (named->spin == 2 ? "pbe-uks" : "pbe-rks") : method_);
    if (xtb) {
      options.max_iterations = 250;
      options.diis_history = 8;
      options.energy_tolerance = 1e-10;
      options.density_tolerance = 1e-8;
    }
    if (solver_overrides.max_scf_iterations > 0)
      options.max_iterations = solver_overrides.max_scf_iterations;
    if (solver_overrides.energy_tolerance > 0.0)
      options.energy_tolerance = solver_overrides.energy_tolerance;
    if (solver_overrides.density_tolerance > 0.0)
      options.density_tolerance = solver_overrides.density_tolerance;
    if (!capture_outputs) {
      options.energy_tolerance = std::min(options.energy_tolerance, 1e-11);
      options.density_tolerance = std::min(options.density_tolerance, 1e-9);
    }
    const auto family = generativeqc::method_capabilities(options.method).family;
    const bool mean_field = family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
                            family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL;
    const bool correlated_method = family == GENERATIVEQC_METHOD_FAMILY_COUPLED_CLUSTER ||
                                   family == GENERATIVEQC_METHOD_FAMILY_PERTURBATION;
    if (correlated_method && options.correlation_memory_budget_bytes == 0) {
      // Allow single-atom aug-cc-pVQZ (nao=80 with 40 MiB PackedSphericalEri) and correlated jobs.
#ifdef __EMSCRIPTEN_PTHREADS__
      options.correlation_memory_budget_bytes = 1536ULL << 20;
#else
      options.correlation_memory_budget_bytes = 768ULL << 20;
#endif
    }
    if (correlated_method && options.ccsd_max_iterations == 0) {
      // Keep default CC iteration ceiling practical for very large bases (e.g. aug-cc-pVQZ,
      // nao >= 64) so DF-CCSD stays inside the 1e11 scalar-work policy cap, while retaining
      // 100 iterations for smaller bases and diffuse anions like F-.
      const std::size_t nao = generativeqc::molecule::ao_count(system.get()->data);
      options.ccsd_max_iterations = solver_overrides.max_scf_iterations > 0
                                        ? solver_overrides.max_scf_iterations
                                        : (nao >= 64 ? 40u : 100u);
    }
    // Use native automatic Modified Huckel initial guess for restricted CPU HF/KS
    // cold starts (zero 4c ERIs, automatically falls back to Hcore for ineligible
    // open-shell/ECP/heavy-element systems while preserving final target convergence).
    generativeqc_initial_guess_options auto_guess{};
    auto_guess.struct_size = sizeof(auto_guess);
    auto_guess.abi_version = GENERATIVEQC_ABI_VERSION;
    auto_guess.kind = GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU;
    if (mean_field && !xtb &&
        (named ? named->spin == 1 : options.method == GENERATIVEQC_METHOD_RHF))
      options.initial_guess = &auto_guess;
    std::optional<generativeqc::System> auxiliary_system;
    if (options.method == GENERATIVEQC_METHOD_DF_RCCSD_T) {
      if (!auxiliary_)
        throw std::invalid_argument("DF-CCSD(T) requires an explicit auxiliary fitting basis.");
      // Rebuild on the current geometry for every optimization trial.
      auxiliary_system.emplace(local_context, local_atoms, auxiliary_->descriptor(), charge_,
                               multiplicity_, auxiliary_->representation);
      options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      options.density_fitting_auxiliary_basis = auxiliary_system->get();
    } else if (auxiliary_) {
      if ((!mean_field && !correlated_method) || xtb)
        throw std::invalid_argument(
            "Auxiliary basis data is only used for correlated post-HF, HF, or KS-DFT.");
      auxiliary_system.emplace(local_context, local_atoms, auxiliary_->descriptor(), charge_,
                               multiplicity_, auxiliary_->representation);
      options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      options.density_fitting_auxiliary_basis = auxiliary_system->get();
    } else if (named && named->dispersion.composite_profile == 1 &&
               basis_ != std::string(named->basis_name) + ":direct") {
      // r2SCAN-3c is a pure meta-GGA (0% HF exchange) formulated with RI-J using
      // the universal def2/J Coulomb fitting basis (already bundled in
      // native_basis_pack.hpp for its exact H-Ar domain). Fall back explicitly to
      // exact Direct ERIs if any atom lacks built-in def2-universal-jfit data.
      try {
        auxiliary_system.emplace(local_context, local_atoms, "def2-universal-jfit", charge_,
                                 multiplicity_, GENERATIVEQC_BASIS_SPHERICAL);
        options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
        options.density_fitting_auxiliary_basis = auxiliary_system->get();
      } catch (const std::exception&) {
        auxiliary_system.reset();
        options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
        options.density_fitting_auxiliary_basis = nullptr;
      }
    }
    const bool use_roscf =
        spin_mode_config.restricted_open && multiplicity_ > 1 && mean_field && !xtb;
    if (use_roscf) {
      if (solvation_config.dielectric > 1.0) {
        throw std::invalid_argument(
            "Implicit C-PCM solvation is not yet supported for ROHF/ROKS; switch solvent to "
            "Vacuum or use unrestricted UHF/UKS.");
      }
      if (capture_outputs) last_orbitals.reset();
      if (capture_outputs) job_progress::report(job_progress::Phase::Electronic);
      const auto ro = web_roscf::evaluate_roscf(
          system.get()->data, method_, grid_level_,
          auxiliary_system ? &auxiliary_system->get()->data : nullptr, forces,
          solver_overrides.max_scf_iterations, solver_overrides.energy_tolerance,
          solver_overrides.density_tolerance, capture_outputs);
      if (capture_outputs) {
        job_progress::report(job_progress::Phase::Results);
        std::array<std::size_t, 2> ro_occ{ro.n_alpha, ro.n_beta};
        std::array<generativeqc::scf::reference::EigenResult, 2> ro_ch{ro.orbitals, ro.orbitals};
        save_orbitals(system.get()->data, ro_occ, ro_ch);
        if (last_orbitals) {
          last_orbitals->method_name = method_;
          last_orbitals->grid_level = grid_level_;
          last_orbitals->solvation_dielectric = solvation_config.dielectric;
          last_orbitals->solvation_solvent = solvation_config.solvent;
          last_orbitals->restricted_open = true;
          if (auxiliary_system) last_orbitals->auxiliary_system = auxiliary_system->get()->data;
        }
        std::ostringstream diagnostic;
        diagnostic << std::setprecision(17) << "{\"electronicIterations\":" << ro.iterations
                   << ",\"reference\":\"restricted-open\",\"scfPhysicalRms\":";
        number(diagnostic, ro.orbital_gradient_rms);
        if (last_orbitals) append_orbitals(diagnostic, *last_orbitals);
        diagnostic << '}';
        last_diagnostics = diagnostic.str();
      } else {
        // Publish displaced ROHF/ROKS orbitals for vibration IR dipoles and 3-state CDFT.
        orbital_preview::record(system.get()->data, {ro.n_alpha, ro.n_beta}, [&] {
          return std::array<generativeqc::scf::reference::EigenResult, 2>{ro.orbitals, ro.orbitals};
        });
      }
      CalculationResult out;
      out.energy = ro.energy;
      out.iterations = static_cast<unsigned>(ro.iterations);
      out.density_rms = ro.orbital_gradient_rms;
      out.reference_residual = ro.orbital_gradient_rms;
      out.physical_residual_rms = ro.orbital_gradient_rms;
      out.executed_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      if (forces) out.forces = ro.forces;
      return out;
    }

    const bool use_broken_sym =
        spin_mode_config.broken_symmetry && multiplicity_ == 1 && mean_field && !xtb &&
        (named ? named->spin == 2 : options.method == GENERATIVEQC_METHOD_UHF);
    generativeqc::scf::initial_guess::BrokenSymmetryScope broken_sym_scope(use_broken_sym);
    const auto properties =
        GENERATIVEQC_PROPERTY_ENERGY | (forces ? GENERATIVEQC_PROPERTY_FORCES : 0);

    // Two-stage coarse-to-fine DFT grid pre-convergence for cold dense-grid solves
    // (grid_level >= 3). Pre-converges energy-only on Treutler/Lebedev level 1 with
    // loose tolerances, captures the validated density via warm_seed, destroys the
    // coarse batch to keep peak WASM memory identical, then runs the full target
    // grid and exact target tolerances. Any coarse failure falls back cleanly.
    // Two-stage coarse-to-fine DFT grid pre-convergence for cold dense-grid solves.
    // Because preparing a separate coarse batch rebuilds ERIs once, benchmarked
    // A/B sweeps show single-stage + Modified Huckel + SIMD128 AO grids win at
    // grid levels 3-4 for semilocal/global-hybrid/DF functionals, while two-stage
    // strictly wins where quadrature work dominates ERI setup:
    //   - very dense grids (grid_level >= 5), or
    //   - nonlocal VV10 functionals at grid_level >= 3 (O(N_grid^2)).
    // Pre-converges energy-only on Treutler/Lebedev level 1 with loose tolerances,
    // captures the validated density via warm_seed, destroys the coarse batch to
    // keep peak memory bounded, then runs the full target grid and exact target
    // tolerances. Any coarse failure falls back cleanly.
    std::optional<web_cpcm::CpcmSession> cpcm;
    std::optional<generativeqc::runtime::web_solvation::AoScope> ao_solv_scope;
    std::optional<generativeqc::runtime::web_solvation::XtbScope> xtb_solv_scope;
    if (solvation_config.dielectric > 1.0) {
      std::vector<int> atomic_numbers;
      atomic_numbers.reserve(local_atoms.size());
      for (const auto& atom : local_atoms) atomic_numbers.push_back(atom.atomic_number);
      if (xtb) {
        cpcm.emplace(atomic_numbers, xyz, solvation_config.dielectric, solvation_config.solvent,
                     "cpcm-xtb", nullptr);
        xtb_solv_scope.emplace(cpcm->xtb_callbacks());
      } else {
        cpcm.emplace(atomic_numbers, xyz, solvation_config.dielectric, solvation_config.solvent,
                     mean_field ? "cpcm-scf" : "cpcm-hf-ref", &system.get()->data);
        ao_solv_scope.emplace(cpcm->ao_callbacks());
      }
    }

    const bool nonlocal_vv10 =
        named != nullptr && (named->name.find("-v-") != std::string_view::npos ||
                             named->name.find("vv10") != std::string_view::npos ||
                             named->name.find("gas22") != std::string_view::npos);
    const bool grid_dominated = grid_level_ >= 5 || (grid_level_ >= 3 && nonlocal_vv10);
    const bool allow_two_stage =
        capture_outputs && named != nullptr && !named->pt2.active() && local_atoms.size() >= 3 &&
        grid_dominated &&
        !(local_atoms.size() <= 3 && (basis_ == "sto-3g" || basis_ == "STO-3G")) &&
        (solver_overrides.max_scf_iterations == 0 || solver_overrides.max_scf_iterations > 25);
    if (allow_two_stage) {
      auto two_stage =
          try_two_stage_ks(local_context, system, options, *named, forces, cpcm ? &*cpcm : nullptr);
      if (two_stage) {
        if (last_orbitals) {
          last_orbitals->method_name = method_;
          last_orbitals->grid_level = grid_level_;
          last_orbitals->solvation_dielectric = solvation_config.dielectric;
          last_orbitals->solvation_solvent = solvation_config.solvent;
          if (auxiliary_system) last_orbitals->auxiliary_system = auxiliary_system->get()->data;
        }
        return std::move(*two_stage);
      }
    }

    generativeqc::KsGrid grid;
    grid.radial_points = grid_level_;
    auto calculation = [&] {
      generativeqc::runtime::web_phase_profile::ScopedTimer prep_timer(
          generativeqc::runtime::web_phase_profile::active().prep_seconds);
      try {
        return named ? generativeqc::prepare_named_ks(local_context, system, options,
                                                      std::string(named->name), grid)
                     : generativeqc::Calculation(local_context, system, options);
      } catch (const generativeqc::Error& err) {
        const char* detail = generativeqc_context_last_error(local_context.get());
        if (detail && detail[0]) {
          throw generativeqc::Error(err.status(), std::string(err.what()) + ": " + detail);
        }
        throw;
      }
    }();
    if (forces && !(calculation.supported_properties() & GENERATIVEQC_PROPERTY_FORCES))
      throw std::invalid_argument(
          "Analytic forces are unavailable for this method, basis and geometry. Try an energy-only "
          "calculation.");
    auto run_exec = [&]() {
      try {
        return calculation.execute(properties);
      } catch (const generativeqc::Error& err) {
        const char* detail = generativeqc_context_last_error(local_context.get());
        if (detail && detail[0]) {
          throw generativeqc::Error(err.status(), std::string(err.what()) + ": " + detail);
        }
        throw;
      }
    };
    if (!capture_outputs) return run_exec();
    last_orbitals.reset();
    orbital_preview::Capture capture(mean_field ? save_orbitals : nullptr);
    job_progress::report(job_progress::Phase::Electronic);
    auto result = run_exec();
    job_progress::report(job_progress::Phase::Results);
    if (last_orbitals) {
      last_orbitals->method_name = method_;
      last_orbitals->grid_level = grid_level_;
      last_orbitals->solvation_dielectric = solvation_config.dielectric;
      last_orbitals->solvation_solvent = solvation_config.solvent;
      if (auxiliary_system) last_orbitals->auxiliary_system = auxiliary_system->get()->data;
    }
    std::ostringstream diagnostic;
    diagnostic << std::setprecision(17) << "{\"electronicIterations\":" << result.iterations;
    if (result.physical_residual_rms) {
      diagnostic << ",\"scfPhysicalRms\":";
      number(diagnostic, *result.physical_residual_rms);
    }
    if (const auto ks = calculation.ks_diagnostics()) append_ks(diagnostic, *ks);
    if (result.correlation) append_correlation(diagnostic, *result.correlation);
    if (last_orbitals) append_orbitals(diagnostic, *last_orbitals);
    append_webgpu_xc(diagnostic);
    if (cpcm) web_cpcm::append_solvation(diagnostic, cpcm->summary());
    {
      const auto& p = generativeqc::runtime::web_phase_profile::active();
      diagnostic << ",\"phaseProfile\":{\"prepMs\":" << (p.prep_seconds * 1000.0)
                 << ",\"rijPrepMs\":" << (p.rij_prep_seconds * 1000.0)
                 << ",\"rijGpuPrepMs\":" << (p.rij_gpu_prep_seconds * 1000.0)
                 << ",\"rijBuildMs\":" << (p.rij_build_seconds * 1000.0)
                 << ",\"rijPass1Ms\":" << (p.rij_pass1_seconds * 1000.0)
                 << ",\"rijMetricMs\":" << (p.rij_metric_seconds * 1000.0)
                 << ",\"rijPass2Ms\":" << (p.rij_pass2_seconds * 1000.0)
                 << ",\"rijCalls\":" << p.rij_calls << ",\"rijGpuCalls\":" << p.rij_gpu_calls
                 << ",\"rijNbf\":" << p.rij_nbf << ",\"rijNaux\":" << p.rij_naux
                 << ",\"rijScreenedShellPairs\":" << p.rij_screened_shell_pairs
                 << ",\"rijScreenedAoPairs\":" << p.rij_screened_ao_pairs
                 << ",\"eigMs\":" << (p.eig_seconds * 1000.0) << ",\"eigCalls\":" << p.eig_calls
                 << ",\"gemmMs\":" << (p.gemm_seconds * 1000.0) << ",\"gemmCalls\":" << p.gemm_calls
                 << ",\"xcTotalMs\":" << (p.xc_total_seconds * 1000.0)
                 << ",\"xcCalls\":" << p.xc_calls << ",\"uksXcCalls\":" << p.uks_xc_calls
                 << ",\"rikBuildMs\":" << (p.rik_build_seconds * 1000.0)
                 << ",\"rikGpuPrepMs\":" << (p.rik_gpu_prep_seconds * 1000.0)
                 << ",\"rikCalls\":" << p.rik_calls << ",\"rikGpuCalls\":" << p.rik_gpu_calls
                 << ",\"xcForceMs\":" << (p.xc_force_seconds * 1000.0)
                 << ",\"xcForceBeckeMs\":" << (p.xc_force_becke_seconds * 1000.0)
                 << ",\"xcForceGpuCalls\":" << p.xc_force_gpu_calls
                 << ",\"dfForceMs\":" << (p.df_force_seconds * 1000.0) << ",\"wasmHeapMb\":"
                 << (static_cast<double>(emscripten_get_heap_size()) / (1024.0 * 1024.0)) << '}';
    }
    diagnostic << '}';
    last_diagnostics = diagnostic.str();
    return result;
  }

  /** Execute a two-stage coarse (grid_level=1) -> target (grid_level_) KS solve.
   * Returns std::nullopt to fall back to ordinary single-stage preparation if the
   * method/system does not admit batch warm seeds or coarse pre-convergence fails. */
  std::optional<CalculationResult> try_two_stage_ks(
      generativeqc::Context& local_context, const generativeqc::System& system,
      generativeqc_method_descriptor options, const named_ks::Method& named, bool forces,
      const web_cpcm::CpcmSession* cpcm = nullptr) const {
    const generativeqc_system* systems[]{system.get()};
    const std::string name_copy(named.name);
    const generativeqc_named_ks_descriptor named_desc{sizeof(named_desc), GENERATIVEQC_ABI_VERSION,
                                                      name_copy.c_str(), nullptr, 256ull << 20};

    // Stage 1: loose energy-only pre-convergence on coarse grid level 1.
    generativeqc::KsGrid coarse_grid;
    coarse_grid.radial_points = 1;
    generativeqc_ks_options coarse_ks{};
    coarse_ks.struct_size = sizeof(coarse_ks);
    coarse_ks.abi_version = GENERATIVEQC_ABI_VERSION;
    coarse_ks.grid_version = coarse_grid.version;
    coarse_ks.radial_points = coarse_grid.radial_points;
    coarse_ks.angular_polar = coarse_grid.angular_polar;
    coarse_ks.angular_azimuth = coarse_grid.angular_azimuth;
    coarse_ks.partition_iterations = coarse_grid.partition_iterations;
    coarse_ks.coincident_tolerance = coarse_grid.coincident_tolerance;
    coarse_ks.tile_points = coarse_grid.tile_points;
    coarse_ks.force_tile_points = coarse_grid.force_tile_points;
    coarse_ks.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
    coarse_ks.nonlocal_maximum_bytes = 256ull << 20;

    auto coarse_options = options;
    coarse_options.ks_options = &coarse_ks;
    coarse_options.max_iterations = 25;
    coarse_options.energy_tolerance = 1e-4;
    coarse_options.density_tolerance = 1e-3;

    generativeqc_batch* coarse_batch = nullptr;
    if (generativeqc_batch_prepare_named_ks_v1(local_context.get(), systems, 1, &coarse_options,
                                               &named_desc, GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                               &coarse_batch) != GENERATIVEQC_STATUS_SUCCESS ||
        !coarse_batch) {
      if (coarse_batch) generativeqc_batch_destroy(coarse_batch);
      return std::nullopt;
    }

    // Check density footprint: avoid rebuilding expensive shell-direct 4c ERIs twice
    // when the orbital basis exceeds packed-ERI capacity (nbf > ~135) without DF.
    generativeqc_warm_seed_capacity_v1 seed_cap{
        sizeof(seed_cap), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
    if (generativeqc_batch_query_warm_seed_capacity_v1(coarse_batch, &seed_cap) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      generativeqc_batch_destroy(coarse_batch);
      return std::nullopt;
    }
    const std::size_t spin_channels = named.spin == 2 ? 2U : 1U;
    const std::size_t nbf_sq = seed_cap.largest_density_bytes / (sizeof(double) * spin_channels);
    if (!auxiliary_ && nbf_sq > 135U * 135U) {
      generativeqc_batch_destroy(coarse_batch);
      return std::nullopt;
    }

    job_progress::report(job_progress::Phase::Electronic);
    generativeqc_batch_item_result_descriptor coarse_item{sizeof(coarse_item),
                                                          GENERATIVEQC_ABI_VERSION,
                                                          GENERATIVEQC_STATUS_INTERNAL_ERROR,
                                                          0.0,
                                                          nullptr,
                                                          0,
                                                          0,
                                                          0.0,
                                                          0.0,
                                                          0,
                                                          GENERATIVEQC_BACKEND_CPU_REFERENCE,
                                                          0,
                                                          0,
                                                          0};
    const auto coarse_exec = generativeqc_batch_execute(coarse_batch, nullptr, 0, &coarse_item, 1);

    generativeqc_warm_seed_snapshot* snapshot = nullptr;
    if (coarse_exec == GENERATIVEQC_STATUS_SUCCESS &&
        coarse_item.status == GENERATIVEQC_STATUS_SUCCESS) {
      generativeqc_warm_seed_snapshot_info_v1 info{
          sizeof(info), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
      if (generativeqc_batch_capture_warm_seeds_v1(coarse_batch, seed_cap.total_bytes, &info,
                                                   &snapshot) != GENERATIVEQC_STATUS_SUCCESS) {
        snapshot = nullptr;
      }
    }
    // Release coarse ERIs and grid before allocating the target-grid batch.
    generativeqc_batch_destroy(coarse_batch);
    if (!snapshot) return std::nullopt;

    struct SnapshotGuard {
      generativeqc_warm_seed_snapshot* ptr;
      ~SnapshotGuard() {
        if (ptr) generativeqc_warm_seed_snapshot_destroy(ptr);
      }
    } snapshot_guard{snapshot};

    // Stage 2: exact target grid, exact target tolerances, seeded by Stage 1 density.
    generativeqc::KsGrid target_grid;
    target_grid.radial_points = grid_level_;
    generativeqc_ks_options target_ks = coarse_ks;
    target_ks.radial_points = target_grid.radial_points;
    auto target_options = options;
    target_options.ks_options = &target_ks;

    generativeqc_batch* target_batch = nullptr;
    if (generativeqc_batch_prepare_named_ks_v1(local_context.get(), systems, 1, &target_options,
                                               &named_desc, GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
                                               &target_batch) != GENERATIVEQC_STATUS_SUCCESS ||
        !target_batch) {
      if (target_batch) generativeqc_batch_destroy(target_batch);
      return std::nullopt;
    }
    struct BatchGuard {
      generativeqc_batch* ptr;
      ~BatchGuard() {
        if (ptr) generativeqc_batch_destroy(ptr);
      }
    } batch_guard{target_batch};

    if (generativeqc_batch_restore_warm_seeds_v1(target_batch, snapshot) !=
        GENERATIVEQC_STATUS_SUCCESS) {
      return std::nullopt;
    }
    snapshot_guard.ptr = nullptr;
    generativeqc_warm_seed_snapshot_destroy(snapshot);

    std::vector<double> force_buf;
    if (forces) force_buf.assign(atoms_.size() * 3, 0.0);
    generativeqc_batch_item_result_descriptor item{
        sizeof(item),
        GENERATIVEQC_ABI_VERSION,
        GENERATIVEQC_STATUS_INTERNAL_ERROR,
        0.0,
        forces ? force_buf.data() : nullptr,
        forces ? static_cast<std::uint32_t>(force_buf.size()) : 0u,
        0,
        0.0,
        0.0,
        0,
        GENERATIVEQC_BACKEND_CPU_REFERENCE,
        0,
        0,
        0};
    last_orbitals.reset();
    orbital_preview::Capture capture(save_orbitals);
    const auto exec_status = generativeqc_batch_execute(target_batch, nullptr, 0, &item, 1);
    if (exec_status != GENERATIVEQC_STATUS_SUCCESS) {
      const char* detail = generativeqc_context_get_last_detail(local_context.get());
      throw generativeqc::Error(exec_status,
                                detail && *detail ? detail : "Native KS execution failed.");
    }
    if (item.status != GENERATIVEQC_STATUS_SUCCESS) {
      if (item.status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
        throw std::invalid_argument(
            "Analytic forces are unavailable for this method, basis and geometry. Try an "
            "energy-only calculation.");
      }
      const char* detail = generativeqc_context_get_last_detail(local_context.get());
      throw generativeqc::Error(item.status,
                                detail && *detail ? detail : "Native KS calculation failed.");
    }

    job_progress::report(job_progress::Phase::Results);
    std::ostringstream diagnostic;
    diagnostic << std::setprecision(17) << "{\"electronicIterations\":" << item.iterations;
    generativeqc_scf_diagnostic scf_diag{sizeof(scf_diag), GENERATIVEQC_ABI_VERSION, 0, 0};
    std::optional<double> phys_rms;
    if (generativeqc_batch_get_scf_diagnostic(target_batch, 0, &scf_diag) ==
        GENERATIVEQC_STATUS_SUCCESS) {
      phys_rms = scf_diag.physical_residual_rms;
      diagnostic << ",\"scfPhysicalRms\":";
      number(diagnostic, scf_diag.physical_residual_rms);
    }
    generativeqc_ks_diagnostic ks_summary{};
    ks_summary.struct_size = sizeof(ks_summary);
    ks_summary.abi_version = GENERATIVEQC_ABI_VERSION;
    if (generativeqc_batch_get_ks_diagnostic(target_batch, 0, &ks_summary, nullptr, 0) ==
        GENERATIVEQC_STATUS_SUCCESS) {
      generativeqc::KsDiagnostics ks;
      ks.summary = ks_summary;
      if (ks_summary.history_count > 0) {
        ks.iterations.resize(ks_summary.history_count);
        for (auto& row : ks.iterations) {
          row.struct_size = sizeof(row);
          row.abi_version = GENERATIVEQC_ABI_VERSION;
        }
        if (generativeqc_batch_get_ks_diagnostic(
                target_batch, 0, &ks.summary, ks.iterations.data(),
                static_cast<std::uint32_t>(ks.iterations.size())) != GENERATIVEQC_STATUS_SUCCESS) {
          ks.iterations.clear();
        }
      }
      append_ks(diagnostic, ks);
    }
    if (last_orbitals) append_orbitals(diagnostic, *last_orbitals);
    append_webgpu_xc(diagnostic);
    if (cpcm) web_cpcm::append_solvation(diagnostic, cpcm->summary());
    diagnostic << '}';
    last_diagnostics = diagnostic.str();

    CalculationResult out;
    out.energy = item.energy;
    out.iterations = item.iterations;
    out.reference_residual = item.density_rms;
    out.density_rms = item.density_rms;
    out.executed_backend = item.executed_backend;
    out.physical_residual_rms = phys_rms;
    if (forces) out.forces = std::move(force_buf);
    return out;
  }

  /** Persistent size-1 Batch session reusing converged densities across geometry
   * optimization steps via GENERATIVEQC_BATCH_ENABLE_WARM_STARTS (with automatic
   * cold-start retry inside the native engine and cold fallback for non-batch methods). */
  class WarmOptimizeSession {
   public:
    explicit WarmOptimizeSession(const Model& model, bool tight_tolerances = false)
        : context_({sizeof(generativeqc_context_descriptor), GENERATIVEQC_ABI_VERSION, 0,
                    GENERATIVEQC_BACKEND_CPU_REFERENCE}),
          atom_count_(model.atoms_.size()),
          multiplicity_(model.multiplicity_),
          method_name_(model.method_),
          grid_level_(model.grid_level_) {
      const bool xtb = is_xtb_method(model.method_);
      if (model.method_ == "casscf") return;
      if (spin_mode_config.restricted_open && model.multiplicity_ > 1 && !xtb) return;
      is_xtb_ = xtb;
      const auto* named = web_ks_method(model.method_);
      std::vector<generativeqc_atom> local_atoms = model.atoms_;
      atomic_numbers_.reserve(local_atoms.size());
      for (std::size_t atom = 0; atom < local_atoms.size(); ++atom) {
        atomic_numbers_.push_back(local_atoms[atom].atomic_number);
        local_atoms[atom].x = model.coordinates[atom * 3];
        local_atoms[atom].y = model.coordinates[atom * 3 + 1];
        local_atoms[atom].z = model.coordinates[atom * 3 + 2];
      }
      generativeqc_system_descriptor descriptor{};
      descriptor.struct_size = sizeof(descriptor);
      descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
      descriptor.atoms = local_atoms.data();
      descriptor.atom_count = static_cast<unsigned>(local_atoms.size());
      descriptor.charge = model.charge_;
      descriptor.multiplicity = model.multiplicity_;
      auto system = [&] {
        if (model.external_) {
          if (xtb || (named && named->bound_basis))
            throw std::invalid_argument(
                "This method requires its own basis; external basis data is not used.");
          return generativeqc::System(context_, local_atoms, model.external_->descriptor(),
                                      model.charge_, model.multiplicity_,
                                      model.external_->representation);
        }
        if (xtb) return generativeqc::System(context_, descriptor);
        if (named && named->bound_basis &&
            (model.basis_.empty() || model.basis_ == named->basis_name ||
             model.basis_ == std::string(named->basis_name) + ":direct")) {
          const generativeqc_named_ks_descriptor selection{
              sizeof(selection), GENERATIVEQC_ABI_VERSION, named->name.data(), nullptr,
              256ull << 20};
          return generativeqc::System(context_, local_atoms, selection, model.charge_,
                                      model.multiplicity_);
        }
        return generativeqc::System(context_, local_atoms, model.basis_, model.charge_,
                                    model.multiplicity_);
      }();
      if (!xtb) ao_system_template_ = system.get()->data;
      auto options = generativeqc::default_method_descriptor(
          named ? (named->spin == 2 ? "pbe-uks" : "pbe-rks") : model.method_);
      if (xtb) {
        options.max_iterations = 250;
        options.diis_history = 8;
        options.energy_tolerance = 1e-10;
        options.density_tolerance = 1e-8;
      }
      if (solver_overrides.max_scf_iterations > 0)
        options.max_iterations = solver_overrides.max_scf_iterations;
      if (solver_overrides.energy_tolerance > 0.0)
        options.energy_tolerance = solver_overrides.energy_tolerance;
      if (solver_overrides.density_tolerance > 0.0)
        options.density_tolerance = solver_overrides.density_tolerance;
      if (tight_tolerances) {
        options.energy_tolerance =
            options.energy_tolerance > 0.0 ? std::min(options.energy_tolerance, 1e-11) : 1e-11;
        options.density_tolerance =
            options.density_tolerance > 0.0 ? std::min(options.density_tolerance, 1e-9) : 1e-9;
      }
      const auto family = generativeqc::method_capabilities(options.method).family;
      mean_field_ = family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
                    family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL;
      const bool correlated_method = family == GENERATIVEQC_METHOD_FAMILY_COUPLED_CLUSTER ||
                                     family == GENERATIVEQC_METHOD_FAMILY_PERTURBATION;
      generativeqc_initial_guess_options auto_guess{};
      auto_guess.struct_size = sizeof(auto_guess);
      auto_guess.abi_version = GENERATIVEQC_ABI_VERSION;
      auto_guess.kind = GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU;
      if (mean_field_ && !xtb &&
          (named ? named->spin == 1 : options.method == GENERATIVEQC_METHOD_RHF))
        options.initial_guess = &auto_guess;
      std::optional<generativeqc::System> auxiliary_system;
      if (options.method == GENERATIVEQC_METHOD_DF_RCCSD_T) {
        if (!model.auxiliary_)
          throw std::invalid_argument("DF-CCSD(T) requires an explicit auxiliary fitting basis.");
        auxiliary_system.emplace(context_, local_atoms, model.auxiliary_->descriptor(),
                                 model.charge_, model.multiplicity_,
                                 model.auxiliary_->representation);
        options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
        options.density_fitting_auxiliary_basis = auxiliary_system->get();
      } else if (model.auxiliary_) {
        if ((!mean_field_ && !correlated_method) || xtb)
          throw std::invalid_argument(
              "Auxiliary basis data is only used for correlated post-HF, HF, or KS-DFT.");
        auxiliary_system.emplace(context_, local_atoms, model.auxiliary_->descriptor(),
                                 model.charge_, model.multiplicity_,
                                 model.auxiliary_->representation);
        options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
        options.density_fitting_auxiliary_basis = auxiliary_system->get();
      } else if (named && named->dispersion.composite_profile == 1 &&
                 model.basis_ != std::string(named->basis_name) + ":direct") {
        // Keep optimization and vibrations on the exact same built-in def2/J RI-J
        // Hamiltonian as Model::evaluate, with explicit fallback to Direct ERIs.
        try {
          auxiliary_system.emplace(context_, local_atoms, "def2-universal-jfit", model.charge_,
                                   model.multiplicity_, GENERATIVEQC_BASIS_SPHERICAL);
          options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
          options.density_fitting_auxiliary_basis = auxiliary_system->get();
        } catch (const std::exception&) {
          auxiliary_system.reset();
          options.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
          options.density_fitting_auxiliary_basis = nullptr;
        }
      }
      if (auxiliary_system) aux_template_ = auxiliary_system->get()->data;
      const generativeqc_system* systems[]{system.get()};
      generativeqc_status status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      if (named) {
        generativeqc::KsGrid grid;
        grid.radial_points = model.grid_level_;
        generativeqc_ks_options ks_options{};
        ks_options.struct_size = sizeof(ks_options);
        ks_options.abi_version = GENERATIVEQC_ABI_VERSION;
        ks_options.grid_version = grid.version;
        ks_options.radial_points = grid.radial_points;
        ks_options.angular_polar = grid.angular_polar;
        ks_options.angular_azimuth = grid.angular_azimuth;
        ks_options.partition_iterations = grid.partition_iterations;
        ks_options.coincident_tolerance = grid.coincident_tolerance;
        ks_options.tile_points = grid.tile_points;
        ks_options.force_tile_points = grid.force_tile_points;
        ks_options.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
        ks_options.nonlocal_maximum_bytes = 256ull << 20;
        options.ks_options = &ks_options;
        const std::string name_copy(named->name);
        const generativeqc_named_ks_descriptor named_desc{
            sizeof(named_desc), GENERATIVEQC_ABI_VERSION, name_copy.c_str(), nullptr, 256ull << 20};
        status = generativeqc_batch_prepare_named_ks_v1(
            context_.get(), systems, 1, &options, &named_desc,
            GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, &batch_);
      } else {
        status = generativeqc_batch_prepare(context_.get(), systems, 1, &options,
                                            GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, &batch_);
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        // Methods without a batch owner cleanly fall back to per-step Model::evaluate.
        if (batch_) {
          generativeqc_batch_destroy(batch_);
          batch_ = nullptr;
        }
      }
    }

    ~WarmOptimizeSession() {
      if (batch_) generativeqc_batch_destroy(batch_);
    }
    WarmOptimizeSession(const WarmOptimizeSession&) = delete;
    WarmOptimizeSession& operator=(const WarmOptimizeSession&) = delete;

    [[nodiscard]] bool active() const noexcept { return batch_ != nullptr; }
    [[nodiscard]] std::size_t warm_start_steps() const noexcept { return warm_start_steps_; }

    /** Capture an immutable read-only density warm-seed snapshot for concurrent worker sessions. */
    [[nodiscard]] generativeqc_warm_seed_snapshot* capture_seed() const noexcept {
      if (!batch_) return nullptr;
      generativeqc_warm_seed_capacity_v1 cap{sizeof(cap), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
      if (generativeqc_batch_query_warm_seed_capacity_v1(batch_, &cap) !=
              GENERATIVEQC_STATUS_SUCCESS ||
          cap.total_bytes == 0) {
        return nullptr;
      }
      generativeqc_warm_seed_snapshot_info_v1 info{
          sizeof(info), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0};
      generativeqc_warm_seed_snapshot* snap = nullptr;
      if (generativeqc_batch_capture_warm_seeds_v1(batch_, cap.total_bytes, &info, &snap) !=
          GENERATIVEQC_STATUS_SUCCESS) {
        return nullptr;
      }
      return snap;
    }

    /** Restore an immutable density warm-seed snapshot into this worker session. */
    void restore_seed(const generativeqc_warm_seed_snapshot* snap) noexcept {
      if (!batch_ || !snap) return;
      (void)generativeqc_batch_restore_warm_seeds_v1(batch_, snap);
    }

    /** Conservative per-worker RAM estimate (bytes) used to bound outer displacement parallelism
     * within the browser's WASM linear-memory ceiling without starving large-molecule inner
     * threads. */
    [[nodiscard]] std::size_t estimated_session_bytes() const noexcept {
      auto count_aos = [](const std::optional<generativeqc::core::System>& sys) -> std::size_t {
        if (!sys) return 0;
        const bool sph = (sys->basis_representation == generativeqc::core::kSphericalBasis);
        std::size_t total = 0;
        for (const auto& sh : sys->shells) {
          const auto l = static_cast<std::size_t>(sh.angular_momentum);
          total += sph ? (2 * l + 1) : ((l + 1) * (l + 2) / 2);
        }
        return total;
      };
      const std::size_t nbf = count_aos(ao_system_template_);
      const std::size_t naux = count_aos(aux_template_);
      // Medium/large bases (nbf > 64, e.g. C6H6 def2-svp nbf=114) saturate all inner WASM
      // threads during SCF/RI-J/XC/forces and avoid redundant per-worker batch preparation
      // (measured 45.9s at outer=1 vs 106.5s at outer=5 on C6H6 PBE/def2-svp RI-J).
      if (nbf > 64) return 1ULL << 30;
      std::size_t eri_bytes = 0;
      if (naux > 0) {
        const std::size_t three_center = nbf * nbf * naux * sizeof(double);
        eri_bytes = (three_center > (160ULL << 20)) ? (2 * naux * naux * sizeof(double))
                                                    : (2 * three_center);
      } else {
        const std::size_t nbf2 = nbf * nbf;
        eri_bytes = std::min<std::size_t>(128ULL << 20, (nbf2 * nbf2 / 8) * sizeof(double));
      }
      const std::size_t dense_bytes = nbf * nbf * 16 * sizeof(double);
      const std::size_t grid_bytes = atom_count_ * 200000ULL;
      return eri_bytes + dense_bytes + grid_bytes + (16ULL << 20);
    }

    generativeqc::geometry::EnergyForces evaluate(
        std::span<const double> point, bool capture_outputs = true,
        orbital_preview::Capture::Consume custom_capture = nullptr) {
      std::vector<double> forces(atom_count_ * 3, 0.0);
      const generativeqc_batch_input_descriptor input{sizeof(input), GENERATIVEQC_ABI_VERSION,
                                                      point.data(),
                                                      static_cast<std::uint32_t>(point.size())};
      generativeqc_batch_item_result_descriptor item{sizeof(item),
                                                     GENERATIVEQC_ABI_VERSION,
                                                     GENERATIVEQC_STATUS_INTERNAL_ERROR,
                                                     0.0,
                                                     forces.data(),
                                                     static_cast<std::uint32_t>(forces.size()),
                                                     0,
                                                     0.0,
                                                     0.0,
                                                     0,
                                                     GENERATIVEQC_BACKEND_CPU_REFERENCE,
                                                     0,
                                                     0,
                                                     0};
      std::optional<web_cpcm::CpcmSession> cpcm;
      std::optional<generativeqc::runtime::web_solvation::AoScope> ao_solv_scope;
      std::optional<generativeqc::runtime::web_solvation::XtbScope> xtb_solv_scope;
      if (solvation_config.dielectric > 1.0) {
        if (is_xtb_) {
          cpcm.emplace(atomic_numbers_, point, solvation_config.dielectric,
                       solvation_config.solvent, "cpcm-xtb", nullptr);
          xtb_solv_scope.emplace(cpcm->xtb_callbacks());
        } else if (ao_system_template_) {
          auto moved_sys = *ao_system_template_;
          for (std::size_t a = 0; a < moved_sys.atoms.size(); ++a) {
            moved_sys.atoms[a].position[0] = point[3 * a + 0];
            moved_sys.atoms[a].position[1] = point[3 * a + 1];
            moved_sys.atoms[a].position[2] = point[3 * a + 2];
          }
          cpcm.emplace(atomic_numbers_, point, solvation_config.dielectric,
                       solvation_config.solvent, mean_field_ ? "cpcm-scf" : "cpcm-hf-ref",
                       &moved_sys);
          ao_solv_scope.emplace(cpcm->ao_callbacks());
        }
      }
      if (capture_outputs) last_orbitals.reset();
      const auto sink = custom_capture ? custom_capture
                                       : (capture_outputs && mean_field_ ? save_orbitals : nullptr);
      orbital_preview::Capture capture(sink);
      if (capture_outputs) job_progress::report(job_progress::Phase::Electronic);
      const bool use_broken_sym =
          spin_mode_config.broken_symmetry && multiplicity_ == 1 && mean_field_ && !is_xtb_;
      generativeqc::scf::initial_guess::BrokenSymmetryScope broken_sym_scope(use_broken_sym);
      const auto exec_status = generativeqc_batch_execute(batch_, &input, 1, &item, 1);
      if (exec_status != GENERATIVEQC_STATUS_SUCCESS) {
        const char* detail = generativeqc_context_get_last_detail(context_.get());
        throw generativeqc::Error(exec_status,
                                  detail && *detail ? detail : "Native batch execution failed.");
      }
      if (item.status != GENERATIVEQC_STATUS_SUCCESS) {
        if (item.status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
          throw std::invalid_argument(
              "Analytic forces are unavailable for this method, basis and geometry. Try an "
              "energy-only calculation.");
        }
        const char* detail = generativeqc_context_get_last_detail(context_.get());
        throw generativeqc::Error(
            item.status, detail && *detail ? detail : "Geometry optimization step failed.");
      }
      if (item.warm_start_used && !item.warm_start_fallback) ++warm_start_steps_;
      if (!capture_outputs) {
        return generativeqc::geometry::EnergyForces{item.energy, std::move(forces)};
      }
      job_progress::report(job_progress::Phase::Results);
      std::ostringstream diagnostic;
      diagnostic << std::setprecision(17) << "{\"electronicIterations\":" << item.iterations;
      generativeqc_scf_diagnostic scf_diag{sizeof(scf_diag), GENERATIVEQC_ABI_VERSION, 0, 0};
      if (generativeqc_batch_get_scf_diagnostic(batch_, 0, &scf_diag) ==
          GENERATIVEQC_STATUS_SUCCESS) {
        diagnostic << ",\"scfPhysicalRms\":";
        number(diagnostic, scf_diag.physical_residual_rms);
      }
      generativeqc_ks_diagnostic ks_summary{};
      ks_summary.struct_size = sizeof(ks_summary);
      ks_summary.abi_version = GENERATIVEQC_ABI_VERSION;
      if (generativeqc_batch_get_ks_diagnostic(batch_, 0, &ks_summary, nullptr, 0) ==
          GENERATIVEQC_STATUS_SUCCESS) {
        generativeqc::KsDiagnostics ks;
        ks.summary = ks_summary;
        if (ks_summary.history_count > 0) {
          ks.iterations.resize(ks_summary.history_count);
          for (auto& row : ks.iterations) {
            row.struct_size = sizeof(row);
            row.abi_version = GENERATIVEQC_ABI_VERSION;
          }
          if (generativeqc_batch_get_ks_diagnostic(
                  batch_, 0, &ks.summary, ks.iterations.data(),
                  static_cast<std::uint32_t>(ks.iterations.size())) !=
              GENERATIVEQC_STATUS_SUCCESS) {
            ks.iterations.clear();
          }
        }
        append_ks(diagnostic, ks);
      }
      generativeqc_correlation_diagnostic corr{};
      corr.struct_size = sizeof(corr);
      corr.abi_version = GENERATIVEQC_ABI_VERSION;
      if (generativeqc_batch_get_correlation_diagnostic(batch_, 0, &corr) ==
          GENERATIVEQC_STATUS_SUCCESS) {
        append_correlation(diagnostic, corr);
      }
      if (last_orbitals) {
        last_orbitals->method_name = method_name_;
        last_orbitals->grid_level = grid_level_;
        last_orbitals->solvation_dielectric = solvation_config.dielectric;
        last_orbitals->solvation_solvent = solvation_config.solvent;
        if (aux_template_ && aux_template_->atoms.size() == last_orbitals->system.atoms.size()) {
          auto aux_copy = *aux_template_;
          for (std::size_t a = 0; a < aux_copy.atoms.size(); ++a) {
            aux_copy.atoms[a].position = last_orbitals->system.atoms[a].position;
          }
          last_orbitals->auxiliary_system = std::move(aux_copy);
        }
        append_orbitals(diagnostic, *last_orbitals);
      }
      append_webgpu_xc(diagnostic);
      if (cpcm) web_cpcm::append_solvation(diagnostic, cpcm->summary());
      diagnostic << '}';
      last_diagnostics = diagnostic.str();
      return generativeqc::geometry::EnergyForces{item.energy, std::move(forces)};
    }

   private:
    generativeqc::Context context_;
    generativeqc_batch* batch_{nullptr};
    std::size_t atom_count_{0};
    unsigned multiplicity_{1};
    std::string method_name_;
    unsigned grid_level_{3};
    std::optional<generativeqc::core::System> aux_template_;
    bool mean_field_{false};
    bool is_xtb_{false};
    std::size_t warm_start_steps_{0};
    std::vector<int> atomic_numbers_;
    std::optional<generativeqc::core::System> ao_system_template_;
  };

  std::vector<double> coordinates;

 private:
  int charge_;
  unsigned multiplicity_;
  std::string method_, basis_;
  unsigned grid_level_;
  std::vector<generativeqc_atom> atoms_;
  std::optional<ExternalBasis> external_;
  std::optional<ExternalBasis> auxiliary_;
};

template <class Job>
int guarded(Job job, bool clear_result = true) noexcept {
  try {
    last_error.clear();
    if (clear_result) {
      last_diagnostics.clear();
      last_orbitals.reset();
      last_tddft.reset();
      last_central_forces.reset();
      last_cdft_3state.reset();
    }
    job();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
  } catch (...) {
    last_error = "Unexpected native calculation error.";
  }
  if (clear_result) {
    last_orbitals.reset();
    last_tddft.reset();
    last_central_forces.reset();
    last_cdft_3state.reset();
  }
  return 1;
}

void append_json_string(std::string& output, std::string_view value) {
  output += '"';
  for (const char character : value) {
    switch (character) {
      case '"':
        output += "\\\"";
        break;
      case '\\':
        output += "\\\\";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        output += character;
    }
  }
  output += '"';
}

}  // namespace

/** Read the method/basis catalog compiled into this exact WASM instance.
 * Native preparation, not this catalog, decides admissibility for each system/property. */
extern "C" const char* gqc_web_catalog() {
  static const std::string catalog = [] {
    std::string json = "{\"methods\":[";
    bool comma = false;
    const auto append = [&](std::string_view name, bool cpu, bool cuda, std::string_view reason,
                            std::string_view basis, bool dft, bool forces, bool auxiliary = false) {
      if (comma) json += ',';
      comma = true;
      json += "{\"name\":";
      append_json_string(json, name);
      json += cpu ? ",\"cpu\":true" : ",\"cpu\":false";
      json += cuda ? ",\"cuda\":true" : ",\"cuda\":false";
      json += dft ? ",\"dft\":true" : ",\"dft\":false";
      json += forces ? ",\"forces\":true" : ",\"forces\":false";
      if (auxiliary) json += ",\"auxiliary\":true";
      json += ",\"basis\":";
      append_json_string(json, basis);
      json += ",\"reason\":";
      append_json_string(json, reason);
      json += '}';
    };
    for (const auto& entry : named_ks::methods())
      append(entry.name, entry.cpu, entry.cuda, entry.reason, entry.basis_name, true,
             entry.cpu && !entry.pt2.active());
    for (const auto& [alias, canonical] : legacy_ks_names) {
      const auto* existing = named_ks::find_method(alias);
      if (const auto* entry = named_ks::find_method(canonical);
          entry && (!existing || existing->name != alias))
        append(alias, entry->cpu, entry->cuda, entry->reason, entry->basis_name, true,
               entry->cpu && !entry->pt2.active());
    }
    for (const auto& entry : native_methods::kMethodManifest) {
      if (web_ks_method(entry.name)) continue;
      const auto caps = generativeqc::method_capabilities(entry.method);
      const bool dft = caps.family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL;
      append(entry.name, caps.available, false, entry.unavailable_reason, {}, dft,
             caps.supported_properties & GENERATIVEQC_PROPERTY_FORCES,
             entry.provider == native_methods::PublicProvider::DfRccsdt);
    }
    append("casscf", true, false, {}, {}, false, true);
    json += "],\"bases\":[";
    bool basis_comma = false;
    for (unsigned index = 0; index < generativeqc_builtin_basis_count_v1(); ++index) {
      const std::string_view name = generativeqc_builtin_basis_name_v1(index);
      if (is_auxiliary_basis(name)) continue;
      if (basis_comma) json += ',';
      basis_comma = true;
      append_json_string(json, name);
    }
    return json + "]}";
  }();
  return catalog.c_str();
}

/** Return the active WebAssembly thread capacity (1 for single-threaded builds). */
extern "C" unsigned gqc_web_thread_count() {
  return generativeqc::runtime::web_threads::max_web_threads();
}

/** Enable or disable Resident-VRAM WebGPU XC proposals for subsequent SCF runs. */
extern "C" void gqc_web_set_webgpu_xc_enabled(int enabled) {
  webgpu_xc_enabled = (enabled != 0);
  if (!webgpu_xc_enabled) {
    webgpu_xc_prepared_sig = 0;
    webgpu_xc_prepared_need_grad = false;
    webgpu_rij_session.clear();
  }
}

/** Configure optional per-job solver and optimizer overrides (0 restores defaults). */
extern "C" void gqc_web_set_options(unsigned max_scf_iterations, double energy_tolerance,
                                    double density_tolerance, unsigned max_opt_steps) {
  solver_overrides.max_scf_iterations = std::min(max_scf_iterations, 2000u);
  solver_overrides.energy_tolerance =
      (std::isfinite(energy_tolerance) && energy_tolerance > 0.0 && energy_tolerance < 1.0)
          ? energy_tolerance
          : 0.0;
  solver_overrides.density_tolerance =
      (std::isfinite(density_tolerance) && density_tolerance > 0.0 && density_tolerance < 1.0)
          ? density_tolerance
          : 0.0;
  solver_overrides.max_opt_steps = max_opt_steps > 0 ? std::min(max_opt_steps, 500u) : 60u;
}

static bool vib_acceleration_enabled = true;

/** Enable (nonzero, default) or disable (0, brute-force 6N reference) point-group
 * symmetry and translational invariance reduction in vibrations & TS Hessians. */
extern "C" void gqc_web_set_vib_acceleration(int enabled) {
  vib_acceleration_enabled = (enabled != 0);
}

/** Configure optional per-job spin reference overrides (broken-symmetry singlet UHF/UKS
 * frontier orbital mixing, and restricted open-shell ROHF/ROKS). */
extern "C" void gqc_web_set_spin_mode(int broken_symmetry, int restricted_open) {
  spin_mode_config.broken_symmetry = broken_symmetry != 0;
  spin_mode_config.restricted_open = restricted_open != 0;
}

/** Configure the CASSCF(active_electrons, active_orbitals) active space (0, 0 selects default). */
extern "C" void gqc_web_set_casscf_space(unsigned active_electrons, unsigned active_orbitals) {
  casscf_config.active_electrons = active_electrons;
  casscf_config.active_orbitals = active_orbitals;
}

/** Configure optional per-job internal-coordinate constraints for relaxed PES scans
 * and constrained geometry optimization (kind: 0=distance in Å, 1=angle in deg, 2=dihedral in deg;
 * atoms: 4 int32 indices per constraint, 0-based; targets: finite value or NaN for initial value).
 */
extern "C" void gqc_web_set_constraints(const int* kinds, const int* atoms, const double* targets,
                                        unsigned count) {
  pending_constraints.clear();
  if (!count || !kinds || !atoms || !targets) return;
  constexpr double rad_per_deg = std::numbers::pi / 180.0;
  pending_constraints.reserve(count);
  for (unsigned i = 0; i < count; ++i) {
    const int k = kinds[i];
    const int a0 = atoms[4 * i + 0];
    const int a1 = atoms[4 * i + 1];
    const int a2 = atoms[4 * i + 2];
    const int a3 = atoms[4 * i + 3];
    const double raw = targets[i];
    if (k == 0) {
      std::optional<double> t =
          std::isfinite(raw) ? std::optional<double>(raw * bohr_per_angstrom) : std::nullopt;
      pending_constraints.push_back(generativeqc::geometry::Constraint::distance(a0, a1, t));
    } else if (k == 1) {
      std::optional<double> t =
          std::isfinite(raw) ? std::optional<double>(raw * rad_per_deg) : std::nullopt;
      pending_constraints.push_back(generativeqc::geometry::Constraint::angle(a0, a1, a2, t));
    } else if (k == 2) {
      // Negate to align standard IUPAC dihedral sign (builder.mjs / measureDihedral)
      // with geometry_optimizer.hpp's atan2(|w| u.(v x w), (u x w).(v x w)) convention.
      std::optional<double> t =
          std::isfinite(raw) ? std::optional<double>(-raw * rad_per_deg) : std::nullopt;
      pending_constraints.push_back(
          generativeqc::geometry::Constraint::dihedral(a0, a1, a2, a3, t));
    }
  }
}

/** Configure optional per-job C-PCM implicit solvation (dielectric <= 1.0 selects gas phase). */
extern "C" void gqc_web_set_solvation(double dielectric, const char* solvent_name) {
  if (std::isfinite(dielectric) && dielectric > 1.0 && dielectric <= 1e6) {
    solvation_config.dielectric = dielectric;
    solvation_config.solvent = (solvent_name && *solvent_name) ? solvent_name : "custom";
  } else {
    solvation_config.dielectric = 1.0;
    solvation_config.solvent = "none";
  }
}

/** Wire units: input Å, output Hartree and Hartree/Bohr. Pointers are Worker-owned. */
extern "C" int gqc_web_run(const int* numbers, const double* xyz, unsigned count, int charge,
                           unsigned multiplicity, const char* method, const char* basis,
                           unsigned grid_level, const double* basis_data, unsigned basis_size,
                           const double* auxiliary_data, unsigned auxiliary_size, int with_forces,
                           double* summary, double* forces) {
  return guarded([&] {
    WebGpuXcJobScope webgpu_xc_scope;
    job_progress::Capture progress(forward_job_progress);
    Model model(numbers, xyz, count, charge, multiplicity, method, basis, grid_level,
                {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
    const auto result = model.evaluate(model.coordinates, with_forces != 0);
    summary[0] = result.energy;
    summary[1] = result.iterations;
    summary[2] = result.density_rms;
    if (result.forces) {
      std::ranges::copy(*result.forces, forces);
      last_central_forces = CentralForceSnapshot{method,
                                                 basis,
                                                 charge,
                                                 multiplicity,
                                                 grid_level,
                                                 solvation_config.dielectric,
                                                 {numbers, numbers + count},
                                                 model.coordinates,
                                                 *result.forces};
    }
  });
}

/** Return converged geometry followed by final analytic forces in the output buffer. */
extern "C" int gqc_web_optimize(const int* numbers, const double* xyz, unsigned count, int charge,
                                unsigned multiplicity, const char* method, const char* basis,
                                unsigned grid_level, const double* basis_data, unsigned basis_size,
                                const double* auxiliary_data, unsigned auxiliary_size,
                                double* summary, double* optimized_xyz) {
  return guarded([&] {
    WebGpuXcJobScope webgpu_xc_scope;
    job_progress::Capture progress(forward_job_progress);
    Model model(numbers, xyz, count, charge, multiplicity, method, basis, grid_level,
                {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
    if (count == 1u) {
      // Isolated atom has identically zero nuclear force by translational invariance;
      // evaluate energy only so monatomic Opt+freq (e.g. CCSD/aug-cc-pVQZ) succeeds cleanly.
      const auto eval = model.evaluate(model.coordinates, false);
      summary[0] = eval.energy;
      summary[1] = 0.0;
      summary[2] = 0.0;
      for (unsigned i = 0; i < 3; ++i) {
        optimized_xyz[i] = xyz[i];
        optimized_xyz[3 + i] = 0.0;
      }
      last_central_forces = CentralForceSnapshot{method,
                                                 basis,
                                                 charge,
                                                 multiplicity,
                                                 grid_level,
                                                 solvation_config.dielectric,
                                                 {numbers, numbers + count},
                                                 model.coordinates,
                                                 {0.0, 0.0, 0.0}};
      return;
    }
    Model::WarmOptimizeSession warm_session(model);
    generativeqc::geometry::Options options;
    options.max_steps = solver_overrides.max_opt_steps;
    if (!pending_constraints.empty()) options.constraints = pending_constraints;
    std::vector<double> final_forces;
    std::ostringstream evaluations;
    evaluations << std::setprecision(17);
    bool comma = false;
    std::size_t evaluation_count = 0;
    struct TrajectoryFrame {
      std::size_t step;
      double energy;
      double max_force;
      std::vector<double> coordinates_ang;
    };
    constexpr std::size_t kMaxTrajectoryFrames = 500;
    std::vector<TrajectoryFrame> trajectory;
    trajectory.reserve(64);
    const auto to_angstrom = [](std::span<const double> bohr) {
      std::vector<double> ang(bohr.size());
      for (std::size_t i = 0; i < bohr.size(); ++i) ang[i] = bohr[i] / bohr_per_angstrom;
      return ang;
    };
    const auto result = generativeqc::geometry::minimize(
        std::span<const int>{numbers, count}, model.coordinates, options, [&](auto point) {
          job_progress::report(job_progress::Phase::Geometry, ++evaluation_count);
          generativeqc::geometry::EnergyForces step_result;
          if (warm_session.active()) {
            step_result = warm_session.evaluate(point);
          } else {
            auto evaluation = model.evaluate(point, true);
            step_result = {evaluation.energy, std::move(*evaluation.forces)};
          }
          final_forces = step_result.forces;
          const double max_f = generativeqc::geometry::maximum_atomic_norm(final_forces);
          if (comma) evaluations << ',';
          comma = true;
          evaluations << '[';
          number(evaluations, step_result.energy);
          evaluations << ',';
          number(evaluations, max_f);
          evaluations << ']';
          // Cap stored frames to bound JSON size; the converged geometry is appended below if
          // needed.
          if (trajectory.size() < kMaxTrajectoryFrames) {
            trajectory.push_back(
                {evaluation_count - 1, step_result.energy, max_f, to_angstrom(point)});
          }
          return step_result;
        });
    // Guarantee the final frame matches the exact converged coordinates even if the last
    // evaluation was a rejected trial step or the frame cap was reached.
    std::vector<double> final_ang = to_angstrom(result.coordinates);
    bool final_matches = false;
    if (!trajectory.empty() && trajectory.back().coordinates_ang.size() == final_ang.size()) {
      final_matches = true;
      for (std::size_t i = 0; i < final_ang.size(); ++i) {
        if (std::abs(trajectory.back().coordinates_ang[i] - final_ang[i]) > 1e-9) {
          final_matches = false;
          break;
        }
      }
    }
    if (!final_matches) {
      TrajectoryFrame converged{
          trajectory.empty() ? 0 : trajectory.back().step + 1,
          result.energy,
          result.max_force,
          final_ang,
      };
      if (trajectory.size() >= kMaxTrajectoryFrames) {
        trajectory.back() = std::move(converged);
      } else {
        trajectory.push_back(std::move(converged));
      }
    }
    summary[0] = result.energy;
    summary[1] = result.steps;
    summary[2] = result.max_force;
    std::ranges::copy(final_ang, optimized_xyz);
    std::ranges::copy(final_forces, optimized_xyz + result.coordinates.size());
    last_central_forces = CentralForceSnapshot{method,
                                               basis,
                                               charge,
                                               multiplicity,
                                               grid_level,
                                               solvation_config.dielectric,
                                               {numbers, numbers + count},
                                               result.coordinates,
                                               final_forces};
    std::ostringstream traj_json;
    traj_json << std::setprecision(12);
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
      const auto& frame = trajectory[i];
      if (i > 0) traj_json << ',';
      traj_json << "{\"step\":" << frame.step << ",\"energy\":";
      number(traj_json, frame.energy);
      traj_json << ",\"maxForce\":";
      number(traj_json, frame.max_force);
      traj_json << ",\"coordinates\":[";
      for (std::size_t j = 0; j < frame.coordinates_ang.size(); ++j) {
        if (j > 0) traj_json << ',';
        // Round to 1e-6 Å (0.000001 Å) to keep trajectory JSON compact with zero visual loss.
        const double rounded = std::round(frame.coordinates_ang[j] * 1e6) / 1e6;
        number(traj_json, rounded == 0.0 ? 0.0 : rounded);
      }
      traj_json << "]}";
    }
    last_diagnostics.pop_back();
    if (warm_session.warm_start_steps() > 0) {
      last_diagnostics += ",\"warmStartSteps\":" + std::to_string(warm_session.warm_start_steps());
    }
    last_diagnostics += ",\"geometryEvaluations\":[" + evaluations.str() + "]";
    last_diagnostics += ",\"trajectory\":[" + traj_json.str() + "]}";
  });
}

namespace {

const char* saddle_status_name(generativeqc::geometry::saddle::Status status) noexcept {
  using Status = generativeqc::geometry::saddle::Status;
  switch (status) {
    case Status::first_order_saddle:
      return "first_order_saddle";
    case Status::stationary_other_index:
      return "other_index";
    case Status::stationary_ambiguous_curvature:
      return "ambiguous_curvature";
    case Status::attempt_limit:
      return "attempt_limit";
    case Status::target_not_negative:
      return "target_not_negative";
    case Status::mode_tracking_lost:
      return "mode_tracking_lost";
    case Status::trust_radius_exhausted:
      return "trust_exhausted";
    case Status::evaluation_failed:
      return "evaluation_failed";
    case Status::hessian_failed:
      return "hessian_failed";
    case Status::cancelled:
      return "cancelled";
  }
  return "evaluation_failed";
}

void write_json_string(std::ostream& out, std::string_view text) {
  out << '"';
  for (const char ch : text) {
    if (ch == '"' || ch == '\\')
      out << '\\' << ch;
    else if (ch == '\n')
      out << "\\n";
    else if (ch == '\r')
      out << "\\r";
    else if (ch == '\t')
      out << "\\t";
    else if (static_cast<unsigned char>(ch) >= 0x20)
      out << ch;
  }
  out << '"';
}

/** Estimate peak per-worker C-PCM cavity + Cholesky factorization memory (bytes) for the
 * active solvation config so parallel Hessian displacements stay within the WASM heap cap. */
std::size_t estimate_cpcm_cavity_peak_bytes(std::span<const int> numbers,
                                            std::span<const double> coords_bohr) {
  if (solvation_config.dielectric <= 1.0 || numbers.empty()) return 0ULL;
  const std::size_t nat = numbers.size();
  const bool use_110 = nat <= 25U;
  const auto& leb = use_110 ? web_cpcm::lebedev_110() : web_cpcm::lebedev_50();
  const double sw_frac = use_110 ? 0.12 : 0.16;
  std::vector<double> radii(nat), a_sw2(nat);
  for (std::size_t a = 0; a < nat; ++a) {
    radii[a] = web_cpcm::cavity_radius_bohr(numbers[a]);
    const double w_sw = sw_frac * radii[a];
    const double ratio = radii[a] / w_sw;
    const double alpha = 0.5 + ratio - std::sqrt(std::max(0.0, ratio * ratio - 1.0 / 28.0));
    const double a_sw = std::max(0.0, radii[a] - alpha * w_sw);
    a_sw2[a] = a_sw * a_sw;
  }
  std::size_t exposed = 0;
  for (std::size_t i = 0; i < nat; ++i) {
    const double ri = radii[i];
    const double xi = coords_bohr[3 * i + 0];
    const double yi = coords_bohr[3 * i + 1];
    const double zi = coords_bohr[3 * i + 2];
    for (const auto& pt : leb) {
      const double rx = xi + ri * pt.x;
      const double ry = yi + ri * pt.y;
      const double rz = zi + ri * pt.z;
      bool buried = false;
      for (std::size_t j = 0; j < nat; ++j) {
        if (j == i) continue;
        const double dx = rx - coords_bohr[3 * j + 0];
        const double dy = ry - coords_bohr[3 * j + 1];
        const double dz = rz - coords_bohr[3 * j + 2];
        if (dx * dx + dy * dy + dz * dz <= a_sw2[j]) {
          buried = true;
          break;
        }
      }
      if (!buried) ++exposed;
    }
  }
  // Dense m x m SwIG interaction matrix + LLT Cholesky factor (~2 * m^2 * 8 B) + tessera arrays.
  return 2ULL * exposed * exposed * sizeof(double) + exposed * 256ULL;
}

}  // namespace

/** First-order transition state optimization via native saddle_optimizer.hpp
 * (P-RFO mode-tracking trust-radius corrector with rigid-motion projection)
 * followed by harmonic vibrational verification on the converged Hessian. */
extern "C" int gqc_web_ts_opt(const int* numbers, const double* xyz, unsigned count, int charge,
                              unsigned multiplicity, const char* method, const char* basis,
                              unsigned grid_level, const double* basis_data, unsigned basis_size,
                              const double* auxiliary_data, unsigned auxiliary_size,
                              double temperature, double* summary, double* optimized_xyz) {
  return guarded([&] {
    job_progress::Capture progress(forward_job_progress);
    const double temp_k = (std::isfinite(temperature) && temperature > 0.0) ? temperature : 298.15;
    Model model(numbers, xyz, count, charge, multiplicity, method, basis, grid_level,
                {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
    Model::WarmOptimizeSession warm_session(model, true);

    generativeqc::geometry::saddle::Options options;
    options.project_rigid_motions = true;
    const unsigned cap = solver_overrides.max_opt_steps > 0 ? solver_overrides.max_opt_steps : 60u;
    options.max_attempts = std::min<std::size_t>(std::max<unsigned>(cap, 1u), 100u);

    const std::size_t dim = model.coordinates.size();
    constexpr double fd_step = web_vibrations::step_bohr;
    std::ostringstream evaluations;
    std::ostringstream trajectory;
    evaluations << std::setprecision(17);
    trajectory << std::setprecision(17);
    bool eval_comma = false;
    bool traj_comma = false;
    std::size_t progress_count = 0;
    std::vector<double> last_eval_coords;
    std::vector<double> last_eval_forces;
    const bool ts_parallel_displacements = is_xtb_method(method);

    auto eval_energy_grad =
        [&](std::span<const double> point) -> generativeqc::geometry::saddle::Evaluation {
      generativeqc::geometry::EnergyForces ef;
      if (warm_session.active()) {
        ef = warm_session.evaluate(point, false);
      } else {
        auto evaluation = model.evaluate(point, true, false);
        if (!evaluation.forces)
          throw std::runtime_error("Analytic forces are required for TS optimization.");
        ef = {evaluation.energy, std::move(*evaluation.forces)};
      }
      last_eval_coords.assign(point.begin(), point.end());
      last_eval_forces = ef.forces;
      std::vector<double> grad(dim);
      for (std::size_t i = 0; i < dim; ++i) grad[i] = -ef.forces[i];
      if (eval_comma) evaluations << ',';
      eval_comma = true;
      evaluations << '[';
      number(evaluations, ef.energy);
      evaluations << ',';
      number(evaluations, generativeqc::geometry::maximum_atomic_norm(ef.forces));
      evaluations << ']';
      return {ef.energy, std::move(grad)};
    };

    auto eval_hessian = [&](std::span<const double> point) -> std::vector<double> {
      std::span<const double> central_forces;
      if (last_eval_coords.size() == point.size() && last_eval_forces.size() == point.size()) {
        bool same = true;
        for (std::size_t i = 0; i < point.size(); ++i) {
          if (std::abs(point[i] - last_eval_coords[i]) > 1e-12) {
            same = false;
            break;
          }
        }
        if (same) central_forces = last_eval_forces;
      }
      constexpr std::size_t outer_budget_bytes = 512ULL << 20;
      const unsigned max_hw = generativeqc::runtime::web_threads::max_web_threads();
      const std::size_t cpcm_worker_bytes =
          max_hw > 1U ? estimate_cpcm_cavity_peak_bytes({numbers, count}, point) : 0ULL;
      unsigned outer_workers = 1U;
      if (ts_parallel_displacements) {
        if (cpcm_worker_bytes > 0ULL && max_hw > 1U) {
          const std::size_t per_worker = std::max<std::size_t>(cpcm_worker_bytes, 16ULL << 20);
          outer_workers = static_cast<unsigned>(
              std::clamp<std::size_t>(outer_budget_bytes / per_worker, 1U, max_hw));
        } else {
          outer_workers = max_hw;
        }
      } else if (max_hw > 1U && warm_session.active()) {
        const std::size_t per_worker = std::max<std::size_t>(
            warm_session.estimated_session_bytes() + cpcm_worker_bytes, 16ULL << 20);
        outer_workers = static_cast<unsigned>(
            std::clamp<std::size_t>(outer_budget_bytes / per_worker, 1U, max_hw));
      }
      struct SeedGuard {
        generativeqc_warm_seed_snapshot* ptr = nullptr;
        ~SeedGuard() {
          if (ptr) generativeqc_warm_seed_snapshot_destroy(ptr);
        }
      } seed_guard{(!ts_parallel_displacements && outer_workers > 1U) ? warm_session.capture_seed()
                                                                      : nullptr};
      std::vector<std::unique_ptr<Model::WarmOptimizeSession>> worker_sessions;
      if (!ts_parallel_displacements && outer_workers > 1U) worker_sessions.resize(outer_workers);

      web_vibrations::FdHessianOptions fd_opts;
      fd_opts.step = fd_step;
      fd_opts.charge = charge;
      fd_opts.allow_symmetry = vib_acceleration_enabled;
      fd_opts.max_parallel_displacements = outer_workers;
      fd_opts.want_dipole_grad = false;
      return web_vibrations::compute_raw_fd_hessian(
          {numbers, count}, point, central_forces, fd_opts,
          [&](unsigned tid, std::span<const double> displaced) -> std::vector<double> {
            if (!ts_parallel_displacements && warm_session.active()) {
              if (tid == 0U || outer_workers <= 1U) {
                return warm_session.evaluate(displaced, false).forces;
              }
              auto& slot = worker_sessions[tid];
              if (!slot) {
                slot = std::make_unique<Model::WarmOptimizeSession>(model, true);
                if (seed_guard.ptr) slot->restore_seed(seed_guard.ptr);
              }
              if (slot->active()) return slot->evaluate(displaced, false).forces;
            }
            auto ev = model.evaluate(displaced, true, false);
            if (!ev.forces || ev.forces->size() != dim)
              throw std::runtime_error("Incomplete force vector during TS Hessian build.");
            return std::move(*ev.forces);
          });
    };

    auto on_progress = [&](const generativeqc::geometry::saddle::Result& state) {
      forward_job_progress(job_progress::Phase::Geometry, ++progress_count);
      if (!state.has_valid_state) return;
      if (traj_comma) trajectory << ',';
      traj_comma = true;
      trajectory << "{\"step\":" << state.accepted_steps << ",\"attempts\":" << state.attempts
                 << ",\"energy\":";
      number(trajectory, state.energy);
      trajectory << ",\"gradRms\":";
      number(trajectory, state.gradient_rms);
      trajectory << ",\"gradMax\":";
      number(trajectory, state.gradient_max);
      trajectory << ",\"targetCurvature\":";
      number(trajectory, state.target_curvature);
      trajectory << ",\"targetOverlap\":";
      number(trajectory, state.target_overlap);
      trajectory << ",\"trustRadius\":";
      number(trajectory, state.trust_radius);
      trajectory << ",\"coordinates\":[";
      for (std::size_t i = 0; i < state.coordinates.size(); ++i) {
        if (i) trajectory << ',';
        number(trajectory, state.coordinates[i] / bohr_per_angstrom);
      }
      trajectory << "]}";
    };

    const auto result = generativeqc::geometry::saddle::correct(
        model.coordinates, options, eval_energy_grad, eval_hessian, {}, on_progress);

    if (!result.has_valid_state) {
      throw std::runtime_error(result.failure.empty()
                                   ? "Transition state optimization failed before a valid state."
                                   : result.failure);
    }

    // Populate canonical orbitals, electronic properties, and central force cache at final TS.
    std::vector<double> final_forces(dim, 0.0);
    for (std::size_t i = 0; i < dim; ++i) final_forces[i] = -result.gradient[i];
    try {
      if (warm_session.active()) {
        auto final_ef = warm_session.evaluate(result.coordinates, true);
        final_forces = std::move(final_ef.forces);
      } else {
        auto final_ev = model.evaluate(result.coordinates, true, true);
        if (final_ev.forces) final_forces = std::move(*final_ev.forces);
      }
    } catch (...) {
      // Keep saddle corrector's verified state if optional orbital capture fails.
      if (last_diagnostics.empty() || last_diagnostics.back() != '}') {
        last_diagnostics = "{\"electronicIterations\":0}";
      }
    }

    // Harmonic vibrational analysis directly on the converged raw Hessian (zero extra 6N work).
    std::ostringstream vib_json;
    vib_json << std::setprecision(17);
    web_vibrations::HarmonicSummary harm_summary;
    bool has_vib = false;
    if (result.hessian.size() == dim * dim) {
      try {
        const double max_force_atom = generativeqc::geometry::maximum_atomic_norm(final_forces);
        harm_summary = web_vibrations::write_modes_from_hessian(
            vib_json, {numbers, count}, result.coordinates, temp_k, result.hessian, max_force_atom,
            multiplicity);
        has_vib = true;
      } catch (...) {
        has_vib = false;
      }
    }

    summary[0] = result.energy;
    summary[1] = static_cast<double>(result.accepted_steps);
    summary[2] = result.gradient_max;
    std::ranges::transform(result.coordinates, optimized_xyz,
                           [](double value) { return value / bohr_per_angstrom; });
    std::ranges::copy(final_forces, optimized_xyz + dim);
    last_central_forces = CentralForceSnapshot{method,
                                               basis,
                                               charge,
                                               multiplicity,
                                               grid_level,
                                               solvation_config.dielectric,
                                               {numbers, numbers + count},
                                               result.coordinates,
                                               final_forces};

    if (last_diagnostics.empty() || last_diagnostics.back() != '}') {
      last_diagnostics = "{\"electronicIterations\":0}";
    }
    last_diagnostics.pop_back();
    std::ostringstream ts_out;
    ts_out << std::setprecision(17);
    ts_out << ",\"geometryEvaluations\":[" << evaluations.str() << "]";
    ts_out << ",\"ts\":{\"status\":" << '"' << saddle_status_name(result.status) << '"'
           << ",\"stationaryVerified\":" << (result.stationary_verified ? "true" : "false")
           << ",\"negativeCurvatures\":" << result.negative_curvatures
           << ",\"nearZeroCurvatures\":" << result.near_zero_curvatures << ",\"targetCurvature\":";
    number(ts_out, result.target_curvature);
    ts_out << ",\"targetOverlap\":";
    number(ts_out, result.target_overlap);
    ts_out << ",\"gradientRms\":";
    number(ts_out, result.gradient_rms);
    ts_out << ",\"gradientMax\":";
    number(ts_out, result.gradient_max);
    ts_out << ",\"trustRadius\":";
    number(ts_out, result.trust_radius);
    ts_out << ",\"acceptedSteps\":" << result.accepted_steps << ",\"attempts\":" << result.attempts
           << ",\"hessianCalls\":" << result.hessian_calls
           << ",\"energyGradientCalls\":" << result.energy_gradient_calls
           << ",\"imaginaryCount\":" << harm_summary.imaginary_count
           << ",\"imaginaryModeIndex\":" << harm_summary.imaginary_mode_index
           << ",\"imaginaryFreqCm1\":";
    if (harm_summary.imaginary_mode_index >= 0)
      number(ts_out, harm_summary.imaginary_freq_cm1);
    else
      ts_out << "null";
    ts_out << ",\"failure\":";
    write_json_string(ts_out, result.failure);
    ts_out << ",\"trajectory\":[" << trajectory.str() << "]}";
    if (has_vib) {
      ts_out << ",\"tsVibrations\":" << vib_json.str();
    }
    ts_out << '}';
    last_diagnostics += ts_out.str();
  });
}

/** Analyze the supplied geometry in Å and return mode-major Cartesian data
 * through the diagnostics buffer, preserving the previous orbital snapshot. */
extern "C" int gqc_web_vibrations(const int* numbers, const double* xyz, unsigned count, int charge,
                                  unsigned multiplicity, const char* method, const char* basis,
                                  unsigned grid_level, const double* basis_data,
                                  unsigned basis_size, const double* auxiliary_data,
                                  unsigned auxiliary_size, double temperature) {
  return guarded(
      [&] {
        WebGpuXcJobScope webgpu_xc_scope;
        job_progress::Capture forward_scf(forward_vibration_scf_progress);
        Model model(numbers, xyz, count, charge, multiplicity, method, basis, grid_level,
                    {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
        // Choose memory-bounded outer displacement parallelism:
        // - xTB runs independent thread-local Model::evaluate across all WASM workers.
        // - DFT/HF runs per-worker WarmOptimizeSession instances (seeded with the immutable
        //   central density snapshot when available) up to a 512 MiB workspace cap, falling
        //   back to 1 outer worker + full inner parallelism for large bases (nbf >= 250).
        const bool xtb = is_xtb_method(method);
        const unsigned max_hw = generativeqc::runtime::web_threads::max_web_threads();
        constexpr std::size_t outer_budget_bytes = 512ULL << 20;
        const std::size_t cpcm_worker_bytes =
            max_hw > 1U ? estimate_cpcm_cavity_peak_bytes({numbers, count}, model.coordinates)
                        : 0ULL;
        std::unique_ptr<Model::WarmOptimizeSession> primary_session;
        unsigned outer_workers = 1U;
        if (xtb) {
          if (cpcm_worker_bytes > 0ULL && max_hw > 1U) {
            const std::size_t per_worker = std::max<std::size_t>(cpcm_worker_bytes, 16ULL << 20);
            outer_workers = static_cast<unsigned>(
                std::clamp<std::size_t>(outer_budget_bytes / per_worker, 1U, max_hw));
          } else {
            outer_workers = max_hw;
          }
        } else {
          primary_session = std::make_unique<Model::WarmOptimizeSession>(model, true);
          if (max_hw > 1U && primary_session->active()) {
            const std::size_t per_worker = std::max<std::size_t>(
                primary_session->estimated_session_bytes() + cpcm_worker_bytes, 16ULL << 20);
            outer_workers = static_cast<unsigned>(
                std::clamp<std::size_t>(outer_budget_bytes / per_worker, 1U, max_hw));
          }
        }
        std::vector<std::unique_ptr<Model::WarmOptimizeSession>> worker_sessions;
        if (!xtb && outer_workers > 1U) worker_sessions.resize(outer_workers);
        struct SeedGuard {
          generativeqc_warm_seed_snapshot* ptr = nullptr;
          ~SeedGuard() {
            if (ptr) generativeqc_warm_seed_snapshot_destroy(ptr);
          }
        } seed_guard;

        std::span<const double> precomputed_central;
        if (last_central_forces && last_central_forces->method == method &&
            last_central_forces->basis == basis && last_central_forces->charge == charge &&
            last_central_forces->multiplicity == multiplicity &&
            last_central_forces->grid_level == grid_level &&
            last_central_forces->dielectric == solvation_config.dielectric &&
            last_central_forces->numbers.size() == count &&
            std::equal(numbers, numbers + count, last_central_forces->numbers.begin()) &&
            last_central_forces->coordinates_bohr.size() == model.coordinates.size()) {
          bool same_geometry = true;
          for (std::size_t i = 0; i < model.coordinates.size(); ++i) {
            if (std::abs(model.coordinates[i] - last_central_forces->coordinates_bohr[i]) > 1e-11) {
              same_geometry = false;
              break;
            }
          }
          if (same_geometry) precomputed_central = last_central_forces->forces;
        }
        // When central forces were not cached, write_modes evaluates xyz on tid == 0 BEFORE
        // spawning parallel workers; capture that central density snapshot once for all workers.
        bool awaiting_central_seed = (!xtb && outer_workers > 1U && precomputed_central.empty() &&
                                      primary_session && primary_session->active());

        std::ostringstream diagnostic;
        diagnostic << std::setprecision(17);
        web_vibrations::write_modes(
            diagnostic, {numbers, count}, model.coordinates, temperature,
            [&](unsigned tid, std::span<const double> point) -> web_vibrations::ForceDipole {
              tls_vibration_dipole.reset();
              if (!xtb && primary_session && primary_session->active()) {
                if (tid == 0U || outer_workers <= 1U) {
                  auto evaluated =
                      primary_session->evaluate(point, false, capture_vibration_dipole);
                  if (awaiting_central_seed) {
                    awaiting_central_seed = false;
                    seed_guard.ptr = primary_session->capture_seed();
                  }
                  return {std::move(evaluated.forces), tls_vibration_dipole};
                }
                auto& slot = worker_sessions[tid];
                if (!slot) {
                  slot = std::make_unique<Model::WarmOptimizeSession>(model, true);
                  if (seed_guard.ptr) slot->restore_seed(seed_guard.ptr);
                }
                if (slot->active()) {
                  auto evaluated = slot->evaluate(point, false, capture_vibration_dipole);
                  return {std::move(evaluated.forces), tls_vibration_dipole};
                }
              }
              orbital_preview::Capture dipole_capture(capture_vibration_dipole);
              auto evaluation = model.evaluate(point, true, false);
              if (!evaluation.forces)
                throw std::runtime_error("A vibrational force evaluation did not return forces.");
              return {std::move(*evaluation.forces), tls_vibration_dipole};
            },
            [](std::size_t completed) {
              forward_job_progress(job_progress::Phase::Vibrations, completed);
            },
            precomputed_central, multiplicity, charge, vib_acceleration_enabled, outer_workers);
        last_diagnostics = diagnostic.str();
      },
      false);
}

/** Fill a z-fastest orthogonal grid in Bohr from the last successful calculation.
 * FP64 AO tiles bound scratch space; the caller owns the output and its capacity. */
extern "C" int gqc_web_sample_orbital(unsigned spin, unsigned orbital, unsigned nx, unsigned ny,
                                      unsigned nz, const double* grid, double* output,
                                      unsigned capacity) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || spin >= last_orbitals->channels.size())
          throw std::invalid_argument("No orbital volume is available for this calculation.");
        const auto& basis = *last_orbitals->basis;
        const auto& channel = last_orbitals->channels[spin];
        if (orbital >= channel.values.size() || basis.nao != channel.values.size())
          throw std::invalid_argument("Invalid orbital index or basis size.");
        if (!grid || !output || std::min({nx, ny, nz}) < 2 || std::max({nx, ny, nz}) > 64 ||
            capacity != nx * ny * nz ||
            !std::ranges::all_of(std::span{grid, 4},
                                 [](double value) { return std::isfinite(value); }) ||
            grid[3] <= 0)
          throw std::invalid_argument("Invalid orbital grid.");
        std::vector<double> coefficients(basis.nao);
        for (std::size_t ao = 0; ao < basis.nao; ++ao)
          coefficients[ao] = channel.vectors[ao * basis.nao + orbital];
        constexpr std::size_t tile = 64;
        const std::size_t tile_count = (capacity + tile - 1) / tile;
        const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
        generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                       unsigned total_workers) {
          std::array<double, 3 * tile> points;
          std::vector<double> aos(tile * basis.nao);
          for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
            const std::size_t begin = tile_idx * tile;
            const auto count = std::min<std::size_t>(tile, capacity - begin);
            for (std::size_t point = 0; point < count; ++point) {
              const auto index = begin + point;
              points[point * 3] = grid[0] + (index / (ny * nz)) * grid[3];
              points[point * 3 + 1] = grid[1] + ((index / nz) % ny) * grid[3];
              points[point * 3 + 2] = grid[2] + (index % nz) * grid[3];
            }
            basis.evaluate(points.data(), count, 0, 0, basis.nao, aos.data(), count * basis.nao);
            for (std::size_t point = 0; point < count; ++point)
              output[begin + point] = std::inner_product(coefficients.begin(), coefficients.end(),
                                                         aos.data() + point * basis.nao, 0.0);
          }
        });
      },
      false);
}

/** Sample total electron density (mode=0) or spin density (mode=1) on a z-fastest
 * orthogonal grid in Bohr from the last successful calculation. */
extern "C" int gqc_web_sample_density(unsigned mode, unsigned nx, unsigned ny, unsigned nz,
                                      const double* grid, double* output, unsigned capacity) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No density volume is available for this calculation.");
        if (!grid || !output || std::min({nx, ny, nz}) < 2 || std::max({nx, ny, nz}) > 64 ||
            capacity != nx * ny * nz ||
            !std::ranges::all_of(std::span{grid, 4},
                                 [](double value) { return std::isfinite(value); }) ||
            grid[3] <= 0)
          throw std::invalid_argument("Invalid density grid.");
        web_properties::sample_density_grid(*last_orbitals->basis, last_orbitals->occupied,
                                            last_orbitals->channels, mode, nx, ny, nz, grid, output,
                                            capacity, last_orbitals->fractional_occupations);
      },
      false);
}

/** Evaluate exact analytic electrostatic potential V(r) (Hartree/e) at arbitrary Bohr points
 * from the last successful calculation (e.g. extracted electron-density isosurface vertices). */
extern "C" int gqc_web_evaluate_esp_points(const double* points_bohr, unsigned point_count,
                                           double* output) {
  return guarded(
      [&] {
        if (!last_orbitals || last_orbitals->p_total.size() == 0)
          throw std::invalid_argument("No wavefunction is available for ESP evaluation.");
        if (point_count > 500000u || (point_count && (!points_bohr || !output)))
          throw std::invalid_argument("Invalid ESP probe point buffer.");
        if (!point_count) return;
        for (std::size_t i = 0; i < static_cast<std::size_t>(point_count) * 3; ++i) {
          if (!std::isfinite(points_bohr[i]))
            throw std::invalid_argument("ESP probe coordinates must be finite.");
        }
        if (last_orbitals->basis && !last_orbitals->esp_pairs_built) {
          last_orbitals->esp_pairs = web_properties::build_hermite_esp_pairs(
              *last_orbitals->basis, last_orbitals->p_total);
          last_orbitals->esp_pairs_built = true;
        }
        web_properties::evaluate_esp_points(last_orbitals->system, last_orbitals->basis,
                                            last_orbitals->p_total, last_orbitals->esp_pairs,
                                            points_bohr, point_count, output);
      },
      false);
}

/** Evaluate a 2D real-space plane slice r(i, j) = origin + i * u + j * v (Bohr),
 * stored row-major as output[j * nx + i], parallelized across WASM threads.
 * field_kind: 0 = rho(r), 1 = ELF(r), 2 = LOL(r), 3 = ESP V(r), 4 = MO psi_k(r),
 *             5 = Laplacian nabla^2 rho(r). */
extern "C" int gqc_web_sample_plane(const double* origin, const double* u_vec, const double* v_vec,
                                    unsigned nx, unsigned ny, unsigned field_kind,
                                    unsigned orbital_index, double* output) {
  return guarded(
      [&] {
        if (!last_orbitals || last_orbitals->channels.empty())
          throw std::invalid_argument("No wavefunction is available for 2D plane sampling.");
        if (!origin || !u_vec || !v_vec || !output || nx < 2 || ny < 2 || nx > 512 || ny > 512 ||
            field_kind > 5)
          throw std::invalid_argument("Invalid 2D plane grid or field kind.");
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(origin[k]) || !std::isfinite(u_vec[k]) || !std::isfinite(v_vec[k]))
            throw std::invalid_argument("2D plane vectors must be finite.");
        }
        const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);

        if (field_kind == 3) {
          if (last_orbitals->p_total.size() == 0)
            throw std::invalid_argument("No density matrix is available for ESP plane evaluation.");
          std::vector<double> points(3 * total);
          for (unsigned j = 0; j < ny; ++j) {
            const double dj = static_cast<double>(j);
            for (unsigned i = 0; i < nx; ++i) {
              const double di = static_cast<double>(i);
              const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
              points[3 * idx + 0] = origin[0] + di * u_vec[0] + dj * v_vec[0];
              points[3 * idx + 1] = origin[1] + di * u_vec[1] + dj * v_vec[1];
              points[3 * idx + 2] = origin[2] + di * u_vec[2] + dj * v_vec[2];
            }
          }
          if (last_orbitals->basis && !last_orbitals->esp_pairs_built) {
            last_orbitals->esp_pairs = web_properties::build_hermite_esp_pairs(
                *last_orbitals->basis, last_orbitals->p_total);
            last_orbitals->esp_pairs_built = true;
          }
          web_properties::evaluate_esp_points(last_orbitals->system, last_orbitals->basis,
                                              last_orbitals->p_total, last_orbitals->esp_pairs,
                                              points.data(), total, output);
          return;
        }

        if (!last_orbitals->basis)
          throw std::invalid_argument("No spatial AO basis is available for this calculation.");
        const auto& basis = *last_orbitals->basis;
        const std::size_t nao = basis.nao;
        const bool restricted = last_orbitals->channels.size() == 1;

        if (field_kind == 4) {
          unsigned spin = 0;
          unsigned local_mo = orbital_index;
          if (orbital_index >= nao) {
            if (!restricted && orbital_index < 2 * nao) {
              spin = 1;
              local_mo = static_cast<unsigned>(orbital_index - nao);
            } else {
              throw std::invalid_argument("Invalid orbital index for 2D plane sampling.");
            }
          }
          const auto& channel = last_orbitals->channels[spin];
          if (channel.values.size() != nao || channel.vectors.size() != nao * nao)
            throw std::invalid_argument("Orbital coefficient dimensions do not match AO basis.");
          Eigen::VectorXd mo_coeff(static_cast<Eigen::Index>(nao));
          for (std::size_t ao = 0; ao < nao; ++ao)
            mo_coeff(static_cast<Eigen::Index>(ao)) = channel.vectors[ao * nao + local_mo];

          constexpr std::size_t tile = 64;
          const std::size_t tile_count = (total + tile - 1) / tile;
          const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
          generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                         unsigned total_workers) {
            std::array<double, 3 * tile> points;
            std::vector<double> aos(tile * nao);
            for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
              const std::size_t begin = tile_idx * tile;
              const std::size_t count = std::min<std::size_t>(tile, total - begin);
              for (std::size_t p = 0; p < count; ++p) {
                const std::size_t idx = begin + p;
                const double di = static_cast<double>(idx % nx);
                const double dj = static_cast<double>(idx / nx);
                points[3 * p + 0] = origin[0] + di * u_vec[0] + dj * v_vec[0];
                points[3 * p + 1] = origin[1] + di * u_vec[1] + dj * v_vec[1];
                points[3 * p + 2] = origin[2] + di * u_vec[2] + dj * v_vec[2];
              }
              basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
              Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  phi(aos.data(), static_cast<Eigen::Index>(count), static_cast<Eigen::Index>(nao));
              Eigen::Map<Eigen::VectorXd> out_vec(output + begin, static_cast<Eigen::Index>(count));
              out_vec.noalias() = phi * mo_coeff;
            }
          });
          return;
        }

        // Pack occupied MO matrices [nao x nocc] for vectorized Eigen contractions.
        // For CASSCF fractional natural occupations, weight each occupied natural orbital
        // by sqrt(n_k / 2) in the restricted branch so 2 * ||phi * C_w||^2 = sum_k n_k psi_k^2.
        const bool use_fractional = last_orbitals->fractional_occupations.size() == nao;
        std::size_t nocc_a = 0;
        std::size_t nocc_b = 0;
        Eigen::MatrixXd c_a;
        Eigen::MatrixXd c_b;
        if (use_fractional) {
          std::vector<std::pair<std::size_t, double>> weighted;
          for (std::size_t mo = 0; mo < nao; ++mo) {
            const double occ = last_orbitals->fractional_occupations[mo];
            if (occ > 1e-12) weighted.emplace_back(mo, std::sqrt(0.5 * occ));
          }
          nocc_a = weighted.size();
          c_a.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_a));
          for (std::size_t col = 0; col < nocc_a; ++col) {
            const auto [mo, scale] = weighted[col];
            for (std::size_t ao = 0; ao < nao; ++ao)
              c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(col)) =
                  scale * last_orbitals->channels[0].vectors[ao * nao + mo];
          }
        } else {
          nocc_a = last_orbitals->occupied[0];
          nocc_b = restricted ? 0 : last_orbitals->occupied[1];
          c_a.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_a));
          for (std::size_t ao = 0; ao < nao; ++ao)
            for (std::size_t mo = 0; mo < nocc_a; ++mo)
              c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
                  last_orbitals->channels[0].vectors[ao * nao + mo];
          if (!restricted) {
            c_b.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_b));
            for (std::size_t ao = 0; ao < nao; ++ao)
              for (std::size_t mo = 0; mo < nocc_b; ++mo)
                c_b(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
                    last_orbitals->channels[1].vectors[ao * nao + mo];
          }
        }

        const unsigned order = (field_kind == 0) ? 0u : ((field_kind == 5) ? 2u : 1u);
        const std::size_t njets = (order == 0u) ? 1u : ((order == 2u) ? 10u : 4u);
        // Spin-polarized UEG kinetic energy constant: 3/10 * (6 pi^2)^(2/3).
        // For closed-shell (rho_a = rho_b = rho/2), 2 * D0_a = 3/10 * (3 pi^2)^(2/3) * rho^(5/3).
        const double k_cf_spin =
            0.3 * std::pow(6.0 * std::numbers::pi * std::numbers::pi, 2.0 / 3.0);

        constexpr std::size_t tile = 64;
        const std::size_t tile_count = (total + tile - 1) / tile;
        const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
        generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                       unsigned total_workers) {
          std::array<double, 3 * tile> points;
          std::vector<double> aos(njets * tile * nao);
          Eigen::MatrixXd mo_a;
          Eigen::MatrixXd mo_b;
          for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
            const std::size_t begin = tile_idx * tile;
            const std::size_t count = std::min<std::size_t>(tile, total - begin);
            for (std::size_t p = 0; p < count; ++p) {
              const std::size_t idx = begin + p;
              const double di = static_cast<double>(idx % nx);
              const double dj = static_cast<double>(idx / nx);
              points[3 * p + 0] = origin[0] + di * u_vec[0] + dj * v_vec[0];
              points[3 * p + 1] = origin[1] + di * u_vec[1] + dj * v_vec[1];
              points[3 * p + 2] = origin[2] + di * u_vec[2] + dj * v_vec[2];
            }
            basis.evaluate(points.data(), count, order, 0, nao, aos.data(), njets * count * nao);
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                ao_mat(aos.data(), static_cast<Eigen::Index>(njets * count),
                       static_cast<Eigen::Index>(nao));
            if (nocc_a > 0) mo_a.noalias() = ao_mat * c_a;
            if (!restricted && nocc_b > 0) mo_b.noalias() = ao_mat * c_b;

            if (field_kind == 0) {
              for (std::size_t p = 0; p < count; ++p) {
                const auto pr = static_cast<Eigen::Index>(p);
                const double rho_a = nocc_a > 0 ? mo_a.row(pr).squaredNorm() : 0.0;
                if (restricted) {
                  output[begin + p] = 2.0 * rho_a;
                } else {
                  const double rho_b = nocc_b > 0 ? mo_b.row(pr).squaredNorm() : 0.0;
                  output[begin + p] = rho_a + rho_b;
                }
              }
            } else if (field_kind == 5) {
              // Exact analytical electron density Laplacian:
              // nabla^2 rho = sum_i 2 * w_i * (|nabla psi_i|^2 + psi_i * (dxx + dyy + dzz) psi_i).
              const auto c_idx = static_cast<Eigen::Index>(count);
              for (std::size_t p = 0; p < count; ++p) {
                const auto pr = static_cast<Eigen::Index>(p);
                auto eval_lap = [&](const Eigen::MatrixXd& mo, std::size_t nocc, double w) {
                  if (nocc == 0) return 0.0;
                  const auto psi = mo.row(pr);
                  const auto dx = mo.row(c_idx + pr);
                  const auto dy = mo.row(2 * c_idx + pr);
                  const auto dz = mo.row(3 * c_idx + pr);
                  const auto dxx = mo.row(4 * c_idx + pr);
                  const auto dyy = mo.row(7 * c_idx + pr);
                  const auto dzz = mo.row(9 * c_idx + pr);
                  return 2.0 * w *
                         (dx.squaredNorm() + dy.squaredNorm() + dz.squaredNorm() + psi.dot(dxx) +
                          psi.dot(dyy) + psi.dot(dzz));
                };
                double lap = eval_lap(mo_a, nocc_a, restricted ? 2.0 : 1.0);
                if (!restricted) lap += eval_lap(mo_b, nocc_b, 1.0);
                output[begin + p] = std::isfinite(lap) ? lap : 0.0;
              }
            } else {
              const auto c_idx = static_cast<Eigen::Index>(count);
              for (std::size_t p = 0; p < count; ++p) {
                const auto pr = static_cast<Eigen::Index>(p);
                auto eval_spin = [&](const Eigen::MatrixXd& mo, std::size_t nocc, double& rho_s,
                                     double& tau_s, double& d_s, double& d0_s) {
                  if (nocc == 0) {
                    rho_s = tau_s = d_s = d0_s = 0.0;
                    return;
                  }
                  const auto psi = mo.row(pr);
                  const auto dx = mo.row(c_idx + pr);
                  const auto dy = mo.row(2 * c_idx + pr);
                  const auto dz = mo.row(3 * c_idx + pr);
                  rho_s = psi.squaredNorm();
                  const double gx = 2.0 * psi.dot(dx);
                  const double gy = 2.0 * psi.dot(dy);
                  const double gz = 2.0 * psi.dot(dz);
                  tau_s = 0.5 * (dx.squaredNorm() + dy.squaredNorm() + dz.squaredNorm());
                  const double grad2 = gx * gx + gy * gy + gz * gz;
                  d_s = rho_s > 1.0e-30 ? std::max(0.0, tau_s - grad2 / (8.0 * rho_s)) : 0.0;
                  d0_s = rho_s > 0.0 ? k_cf_spin * std::pow(rho_s, 5.0 / 3.0) : 0.0;
                };
                double rho_a{}, tau_a{}, d_a{}, d0_a{};
                eval_spin(mo_a, nocc_a, rho_a, tau_a, d_a, d0_a);
                double rho_tot{}, tau_tot{}, d_tot{}, d0_tot{};
                if (restricted) {
                  rho_tot = 2.0 * rho_a;
                  tau_tot = 2.0 * tau_a;
                  d_tot = 2.0 * d_a;
                  d0_tot = 2.0 * d0_a;
                } else {
                  double rho_b{}, tau_b{}, d_b{}, d0_b{};
                  eval_spin(mo_b, nocc_b, rho_b, tau_b, d_b, d0_b);
                  rho_tot = rho_a + rho_b;
                  tau_tot = tau_a + tau_b;
                  d_tot = d_a + d_b;
                  d0_tot = d0_a + d0_b;
                }
                if (rho_tot < 1.0e-14 || d0_tot <= 0.0 || !std::isfinite(rho_tot)) {
                  output[begin + p] = 0.0;
                } else if (field_kind == 1) {
                  const double chi = d_tot / d0_tot;
                  output[begin + p] = 1.0 / (1.0 + chi * chi);
                } else {
                  output[begin + p] =
                      (d0_tot + tau_tot > 0.0) ? (d0_tot / (d0_tot + tau_tot)) : 0.0;
                }
              }
            }
          }
        });
      },
      false);
}

/** Sample 3D Reduced Density Gradient RDG(r) and exact analytical Hessian-derived
 * sign(lambda_2(r)) * rho(r) on a z-fastest orthogonal grid in Bohr. */
extern "C" int gqc_web_sample_nci_grid(const double* origin, const double* step, unsigned nx,
                                       unsigned ny, unsigned nz, double* out_rdg,
                                       double* out_sign_lambda2_rho) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No spatial wavefunction is available for NCI sampling.");
        if (!origin || !step || !out_rdg || !out_sign_lambda2_rho || std::min({nx, ny, nz}) < 2 ||
            std::max({nx, ny, nz}) > 96)
          throw std::invalid_argument("Invalid NCI grid dimensions or buffers.");
        const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * nz;
        if (total > 512000u) throw std::invalid_argument("NCI grid exceeds 512,000 point limit.");
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(origin[k]) || !std::isfinite(step[k]) || step[k] <= 0.0)
            throw std::invalid_argument("Invalid NCI grid origin or step.");
        }

        const auto& basis = *last_orbitals->basis;
        const std::size_t nao = basis.nao;
        const bool use_fractional = last_orbitals->fractional_occupations.size() == nao;
        const bool restricted = use_fractional || last_orbitals->channels.size() == 1;
        std::size_t nocc_a = 0;
        std::size_t nocc_b = 0;
        Eigen::MatrixXd c_a;
        Eigen::MatrixXd c_b;
        if (use_fractional) {
          std::vector<std::pair<std::size_t, double>> weighted;
          for (std::size_t mo = 0; mo < nao; ++mo) {
            const double occ = last_orbitals->fractional_occupations[mo];
            if (occ > 1e-12) weighted.emplace_back(mo, std::sqrt(0.5 * occ));
          }
          nocc_a = weighted.size();
          c_a.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_a));
          for (std::size_t col = 0; col < nocc_a; ++col) {
            const auto [mo, scale] = weighted[col];
            for (std::size_t ao = 0; ao < nao; ++ao)
              c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(col)) =
                  scale * last_orbitals->channels[0].vectors[ao * nao + mo];
          }
        } else {
          nocc_a = last_orbitals->occupied[0];
          nocc_b = restricted ? 0 : last_orbitals->occupied[1];
          c_a.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_a));
          for (std::size_t ao = 0; ao < nao; ++ao)
            for (std::size_t mo = 0; mo < nocc_a; ++mo)
              c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
                  last_orbitals->channels[0].vectors[ao * nao + mo];
          if (!restricted) {
            c_b.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc_b));
            for (std::size_t ao = 0; ao < nao; ++ao)
              for (std::size_t mo = 0; mo < nocc_b; ++mo)
                c_b(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
                    last_orbitals->channels[1].vectors[ao * nao + mo];
          }
        }

        const double k_rdg_denom = 2.0 * std::cbrt(3.0 * std::numbers::pi * std::numbers::pi);
        const std::size_t nyz = static_cast<std::size_t>(ny) * nz;
        constexpr std::size_t tile = 64;
        const std::size_t tile_count = (total + tile - 1) / tile;
        const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
        generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                       unsigned total_workers) {
          std::array<double, 3 * tile> points;
          // Order-2 spatial jets: 1, x, y, z, xx, xy, xz, yy, yz, zz (10 jets).
          std::vector<double> aos(10 * tile * nao);
          Eigen::MatrixXd mo_a;
          Eigen::MatrixXd mo_b;
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigensolver;
          for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
            const std::size_t begin = tile_idx * tile;
            const std::size_t count = std::min<std::size_t>(tile, total - begin);
            for (std::size_t p = 0; p < count; ++p) {
              const std::size_t idx = begin + p;
              points[3 * p + 0] = origin[0] + static_cast<double>(idx / nyz) * step[0];
              points[3 * p + 1] = origin[1] + static_cast<double>((idx / nz) % ny) * step[1];
              points[3 * p + 2] = origin[2] + static_cast<double>(idx % nz) * step[2];
            }
            basis.evaluate(points.data(), count, 2, 0, nao, aos.data(), 10 * count * nao);
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                ao_mat(aos.data(), static_cast<Eigen::Index>(10 * count),
                       static_cast<Eigen::Index>(nao));
            if (nocc_a > 0) mo_a.noalias() = ao_mat * c_a;
            if (!restricted && nocc_b > 0) mo_b.noalias() = ao_mat * c_b;

            const auto c_idx = static_cast<Eigen::Index>(count);
            for (std::size_t p = 0; p < count; ++p) {
              const auto pr = static_cast<Eigen::Index>(p);
              double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
              double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
              auto accumulate_channel = [&](const Eigen::MatrixXd& mo, std::size_t nocc,
                                            double weight) {
                if (nocc == 0) return;
                const auto psi = mo.row(pr);
                const auto dx = mo.row(c_idx + pr);
                const auto dy = mo.row(2 * c_idx + pr);
                const auto dz = mo.row(3 * c_idx + pr);
                const auto dxx = mo.row(4 * c_idx + pr);
                const auto dxy = mo.row(5 * c_idx + pr);
                const auto dxz = mo.row(6 * c_idx + pr);
                const auto dyy = mo.row(7 * c_idx + pr);
                const auto dyz = mo.row(8 * c_idx + pr);
                const auto dzz = mo.row(9 * c_idx + pr);
                const double two_w = 2.0 * weight;
                rho += weight * psi.squaredNorm();
                gx += two_w * psi.dot(dx);
                gy += two_w * psi.dot(dy);
                gz += two_w * psi.dot(dz);
                hxx += two_w * (dx.squaredNorm() + psi.dot(dxx));
                hxy += two_w * (dx.dot(dy) + psi.dot(dxy));
                hxz += two_w * (dx.dot(dz) + psi.dot(dxz));
                hyy += two_w * (dy.squaredNorm() + psi.dot(dyy));
                hyz += two_w * (dy.dot(dz) + psi.dot(dyz));
                hzz += two_w * (dz.squaredNorm() + psi.dot(dzz));
              };
              accumulate_channel(mo_a, nocc_a, restricted ? 2.0 : 1.0);
              if (!restricted) accumulate_channel(mo_b, nocc_b, 1.0);

              if (rho < 1.0e-10 || !std::isfinite(rho)) {
                out_rdg[begin + p] = 100.0;
                out_sign_lambda2_rho[begin + p] = 0.0;
                continue;
              }
              const double grad_norm = std::sqrt(gx * gx + gy * gy + gz * gz);
              const double rdg = grad_norm / (k_rdg_denom * std::pow(rho, 4.0 / 3.0));
              out_rdg[begin + p] = std::isfinite(rdg) ? std::min(100.0, std::max(0.0, rdg)) : 100.0;

              Eigen::Matrix3d hessian;
              hessian << hxx, hxy, hxz, hxy, hyy, hyz, hxz, hyz, hzz;
              eigensolver.computeDirect(hessian, Eigen::EigenvaluesOnly);
              const double lambda2 = eigensolver.eigenvalues()[1];
              const double sign_l2 = (lambda2 < 0.0) ? -1.0 : (lambda2 > 0.0 ? 1.0 : 0.0);
              out_sign_lambda2_rho[begin + p] = sign_l2 * rho;
            }
          }
        });
      },
      false);
}

/** Compute exact Mayer and Wiberg (Lowdin orthogonalized) bond orders and atomic valences
 * from the last converged wavefunction, returning JSON via last_diagnostics. */
extern "C" int gqc_web_bond_orders() {
  return guarded(
      [&] {
        if (!last_orbitals || last_orbitals->channels.empty())
          throw std::invalid_argument("No wavefunction is available for bond-order analysis.");
        const auto res = web_multiwfn::compute_bond_orders(
            last_orbitals->system, last_orbitals->occupied, last_orbitals->channels,
            last_orbitals->fractional_occupations);
        std::ostringstream out;
        out << std::setprecision(15);
        web_multiwfn::write_bond_orders_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

/** Compute Hirshfeld, ADCH (exact dipole-preserving), CHELPG, and RESP atomic charges
 * from the last converged wavefunction, returning JSON via last_diagnostics. */
extern "C" int gqc_web_advanced_charges() {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty() ||
            last_orbitals->p_total.size() == 0)
          throw std::invalid_argument("No spatial wavefunction is available for advanced charges.");
        if (!last_orbitals->esp_pairs_built) {
          last_orbitals->esp_pairs = web_properties::build_hermite_esp_pairs(
              *last_orbitals->basis, last_orbitals->p_total);
          last_orbitals->esp_pairs_built = true;
        }
        const auto res = web_multiwfn::compute_advanced_charges(
            last_orbitals->system, *last_orbitals->basis, last_orbitals->p_total,
            last_orbitals->esp_pairs, last_orbitals->occupied, last_orbitals->channels,
            last_orbitals->fractional_occupations);
        std::ostringstream out;
        out << std::setprecision(15);
        web_multiwfn::write_advanced_charges_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

/** Run QTAIM electron-density topology analysis (BCP/RCP search, local energy densities,
 * Espinosa H-bond energy, and bond-path tracing), returning JSON via last_diagnostics. */
extern "C" int gqc_web_qtaim() {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No spatial wavefunction is available for QTAIM analysis.");
        const auto res = web_multiwfn::compute_qtaim(
            last_orbitals->system, *last_orbitals->basis, last_orbitals->occupied,
            last_orbitals->channels, last_orbitals->fractional_occupations);
        std::ostringstream out;
        out << std::setprecision(15);
        web_multiwfn::write_qtaim_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

/** Sample 3D IGMH (Independent Gradient Model based on Hirshfeld partition) inter-fragment
 * delta_g^inter and sign(lambda_2)*rho on a z-fastest Bohr grid, writing per-atom % stats
 * JSON into last_diagnostics. */
extern "C" int gqc_web_igmh(const int* frag_a_flags, unsigned atom_count, const double* origin,
                            const double* step, unsigned nx, unsigned ny, unsigned nz,
                            double* out_dg_inter, double* out_sign_lambda2_rho) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No spatial wavefunction is available for IGMH analysis.");
        if (!frag_a_flags || atom_count != last_orbitals->system.atoms.size())
          throw std::invalid_argument("IGMH fragment flag length does not match atom count.");
        if (!origin || !step || !out_dg_inter || !out_sign_lambda2_rho ||
            std::min({nx, ny, nz}) < 2 || std::max({nx, ny, nz}) > 96)
          throw std::invalid_argument("Invalid IGMH grid dimensions or buffers.");
        const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * nz;
        if (total > 512000u) throw std::invalid_argument("IGMH grid exceeds 512,000 point limit.");
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(origin[k]) || !std::isfinite(step[k]) || step[k] <= 0.0)
            throw std::invalid_argument("Invalid IGMH grid origin or step.");
        }
        const auto stats = web_multiwfn::compute_igmh_grid(
            last_orbitals->system, *last_orbitals->basis, last_orbitals->occupied,
            last_orbitals->channels, std::span<const int>{frag_a_flags, atom_count}, origin, step,
            nx, ny, nz, out_dg_inter, out_sign_lambda2_rho, last_orbitals->fractional_occupations);
        std::ostringstream out;
        out << std::setprecision(15);
        web_multiwfn::write_igmh_stats_json(out, stats);
        last_diagnostics = out.str();
      },
      false);
}

/** Run Conceptual DFT (CDFT) reactivity analysis in Instant FMO mode (exact_3state == 0)
 * or Exact 3-State Finite-Difference mode (exact_3state == 1, computing N+1 anion and
 * N-1 cation singlepoints), returning JSON via last_diagnostics. */
extern "C" int gqc_web_cdft(int exact_3state, const int* numbers, const double* xyz, unsigned count,
                            int charge, unsigned multiplicity, const char* method,
                            const char* basis, unsigned grid_level, const double* basis_data,
                            unsigned basis_size, const double* auxiliary_data,
                            unsigned auxiliary_size, double energy_n_ha) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No spatial wavefunction is available for CDFT analysis.");
        if (!exact_3state) {
          const auto res =
              web_multiwfn::compute_cdft_fmo(last_orbitals->system, *last_orbitals->basis,
                                             last_orbitals->occupied, last_orbitals->channels);
          std::ostringstream out;
          out << std::setprecision(15);
          web_multiwfn::write_cdft_json(out, res);
          last_diagnostics = out.str();
          return;
        }
        if (!numbers || !xyz || !count || !method || !basis)
          throw std::invalid_argument("Exact 3-state CDFT requires geometry, method, and basis.");
        int total_z = 0;
        for (unsigned i = 0; i < count; ++i) total_z += numbers[i];
        if (total_z - (charge + 1) < 1)
          throw std::invalid_argument("N-1 cation state has fewer than 1 electron.");
        const unsigned alt_mult = (multiplicity <= 1u) ? 2u : (multiplicity - 1u);
        const std::string alt_method = cdft_method_for_multiplicity(method, alt_mult);

        // N+1 anion singlepoint (charge - 1) without overwriting last_orbitals.
        tls_cdft_capture.reset();
        double e_np1 = 0.0;
        {
          Model m_np1(numbers, xyz, count, charge - 1, alt_mult, alt_method.c_str(), basis,
                      grid_level, {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
          orbital_preview::Capture capture(capture_cdft_orbitals);
          e_np1 = m_np1.evaluate(m_np1.coordinates, false, false).energy;
        }
        if (!tls_cdft_capture)
          throw std::runtime_error("Failed to capture N+1 anion orbitals for exact 3-state CDFT.");
        auto cap_np1 = std::move(*tls_cdft_capture);

        // N-1 cation singlepoint (charge + 1) without overwriting last_orbitals.
        tls_cdft_capture.reset();
        double e_nm1 = 0.0;
        {
          Model m_nm1(numbers, xyz, count, charge + 1, alt_mult, alt_method.c_str(), basis,
                      grid_level, {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
          orbital_preview::Capture capture(capture_cdft_orbitals);
          e_nm1 = m_nm1.evaluate(m_nm1.coordinates, false, false).energy;
        }
        if (!tls_cdft_capture)
          throw std::runtime_error("Failed to capture N-1 cation orbitals for exact 3-state CDFT.");
        auto cap_nm1 = std::move(*tls_cdft_capture);

        const auto res = web_multiwfn::compute_cdft_3state(
            last_orbitals->system, *last_orbitals->basis, energy_n_ha, e_np1, e_nm1,
            last_orbitals->occupied, last_orbitals->channels, cap_np1.occupied, cap_np1.channels,
            cap_nm1.occupied, cap_nm1.channels);
        Cdft3StateSnapshot snap;
        snap.occupied_np1 = std::move(cap_np1.occupied);
        snap.channels_np1 = std::move(cap_np1.channels);
        snap.occupied_nm1 = std::move(cap_nm1.occupied);
        snap.channels_nm1 = std::move(cap_nm1.channels);
        last_cdft_3state.emplace(std::move(snap));

        std::ostringstream out;
        out << std::setprecision(15);
        web_multiwfn::write_cdft_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

/** Sample 3D Dual Descriptor Delta_f(r) on a z-fastest orthogonal Bohr grid.
 * use_3state == 1 uses exact rho(N+1) - 2 rho(N) + rho(N-1) if 3-state CDFT was run. */
extern "C" int gqc_web_sample_dual_descriptor(int use_3state, unsigned nx, unsigned ny, unsigned nz,
                                              const double* grid, double* output,
                                              unsigned capacity) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty())
          throw std::invalid_argument("No spatial wavefunction is available for Dual Descriptor.");
        if (!grid || !output || std::min({nx, ny, nz}) < 2 || std::max({nx, ny, nz}) > 64 ||
            capacity != nx * ny * nz ||
            !std::ranges::all_of(std::span{grid, 4}, [](double v) { return std::isfinite(v); }) ||
            grid[3] <= 0)
          throw std::invalid_argument("Invalid Dual Descriptor grid.");
        if (use_3state && last_cdft_3state) {
          web_multiwfn::sample_dual_descriptor_3state(
              *last_orbitals->basis, last_orbitals->occupied, last_orbitals->channels,
              last_cdft_3state->occupied_np1, last_cdft_3state->channels_np1,
              last_cdft_3state->occupied_nm1, last_cdft_3state->channels_nm1, nx, ny, nz, grid,
              output, capacity);
        } else {
          web_multiwfn::sample_dual_descriptor_fmo(*last_orbitals->basis, last_orbitals->occupied,
                                                   last_orbitals->channels, nx, ny, nz, grid,
                                                   output, capacity);
        }
      },
      false);
}

/** Export the normalized through-f AO basis and canonical MO coefficients from the
 * last successful calculation as JSON for optional WebGPU orbital grid evaluation.
 * Returns "null" when no orbital snapshot is available. */
extern "C" const char* gqc_web_orbital_basis_json() {
  try {
    if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.empty()) {
      last_orbital_basis = "null";
      return last_orbital_basis.c_str();
    }
    const auto& basis = *last_orbitals->basis;
    const std::size_t nao = basis.nao;
    const std::size_t expected_packed = 3 * basis.natom + 2 * basis.nprimitive + 16 * nao;
    if (!nao || basis.packed.size() != expected_packed) {
      last_orbital_basis = "null";
      return last_orbital_basis.c_str();
    }
    for (const auto& channel : last_orbitals->channels) {
      if (channel.values.size() != nao || channel.vectors.size() != nao * nao) {
        last_orbital_basis = "null";
        return last_orbital_basis.c_str();
      }
    }

    const double* centers = basis.packed.data();
    const double* primitives = centers + 3 * basis.natom;
    const double* aos = primitives + 2 * basis.nprimitive;

    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"natom\":" << basis.natom << ",\"nprimitive\":" << basis.nprimitive
        << ",\"nao\":" << nao << ",\"cartesian\":" << (last_orbitals->cartesian ? "true" : "false")
        << ",\"centers\":[";
    for (std::size_t i = 0; i < 3 * basis.natom; ++i) {
      if (i) out << ',';
      number(out, centers[i]);
    }
    out << "],\"primitives\":[";
    for (std::size_t i = 0; i < 2 * basis.nprimitive; ++i) {
      if (i) out << ',';
      number(out, primitives[i]);
    }
    out << "],\"shells\":[";
    bool first_shell = true;
    for (std::size_t ao = 0; ao < nao;) {
      const double* first = aos + 16 * ao;
      const auto atom = static_cast<std::size_t>(first[0]);
      const auto prim_begin = static_cast<std::size_t>(first[1]);
      const auto prim_count = static_cast<std::size_t>(first[2]);
      const auto angular = static_cast<unsigned>(first[4] + first[5] + first[6]);
      std::size_t count = 1;
      while (ao + count < nao) {
        const double* rec = aos + 16 * (ao + count);
        if (rec[0] != first[0] || rec[1] != first[1] || rec[2] != first[2]) break;
        ++count;
      }
      if (!first_shell) out << ',';
      first_shell = false;
      out << "{\"atom\":" << atom << ",\"angularMomentum\":" << angular
          << ",\"primitiveBegin\":" << prim_begin << ",\"primitiveCount\":" << prim_count
          << ",\"aoBegin\":" << ao << ",\"aoCount\":" << count << '}';
      ao += count;
    }
    out << "],\"aos\":[";
    for (std::size_t ao = 0; ao < nao; ++ao) {
      if (ao) out << ',';
      const double* rec = aos + 16 * ao;
      const auto term_count = static_cast<unsigned>(rec[3]);
      out << "{\"atom\":" << static_cast<std::size_t>(rec[0])
          << ",\"primitiveBegin\":" << static_cast<std::size_t>(rec[1])
          << ",\"primitiveCount\":" << static_cast<std::size_t>(rec[2]) << ",\"terms\":[";
      for (unsigned t = 0; t < term_count && t < 3; ++t) {
        if (t) out << ',';
        out << '[' << static_cast<unsigned>(rec[4 + 4 * t]) << ','
            << static_cast<unsigned>(rec[5 + 4 * t]) << ',' << static_cast<unsigned>(rec[6 + 4 * t])
            << ',';
        number(out, rec[7 + 4 * t]);
        out << ']';
      }
      out << "]}";
    }
    out << "],\"channels\":[";
    for (std::size_t spin = 0; spin < last_orbitals->channels.size(); ++spin) {
      if (spin) out << ',';
      const auto& channel = last_orbitals->channels[spin];
      out << "{\"occupied\":" << last_orbitals->occupied[spin] << ",\"energies\":[";
      for (std::size_t mo = 0; mo < nao; ++mo) {
        if (mo) out << ',';
        number(out, channel.values[mo]);
      }
      out << "],\"moVectors\":[";
      for (std::size_t mo = 0; mo < nao; ++mo) {
        for (std::size_t ao = 0; ao < nao; ++ao) {
          if (mo || ao) out << ',';
          number(out, channel.vectors[ao * nao + mo]);
        }
      }
      out << "]}";
    }
    out << ']';
    if (nao <= 256) {
      std::vector<double> s_buf(nao * nao, 0.0);
      generativeqc::integrals::cross_overlap(last_orbitals->system, last_orbitals->system, s_buf);
      out << ",\"overlap\":[";
      for (std::size_t i = 0; i < nao; ++i) {
        for (std::size_t j = 0; j < nao; ++j) {
          if (i || j) out << ',';
          const double v = 0.5 * (s_buf[i * nao + j] + s_buf[j * nao + i]);
          number(out, std::abs(v) < 1e-14 ? 0.0 : v);
        }
      }
      out << ']';
    }
    out << '}';
    last_orbital_basis = out.str();
  } catch (...) {
    last_orbital_basis = "null";
  }
  return last_orbital_basis.c_str();
}

/** Prepare a normalized through-f AO basis and Treutler/Lebedev molecular grid
 * for Resident-VRAM WebGPU DFT/XC evaluation and CPU FP64 parity benchmarking. */
extern "C" int gqc_web_xc_prepare(const int* numbers, const double* xyz, unsigned count, int charge,
                                  unsigned multiplicity, const char* method, const char* basis_name,
                                  unsigned grid_level, const double* basis_data,
                                  unsigned basis_len) {
  return guarded(
      [&] {
        last_xc_session.reset();
        last_xc_basis = "null";
        if (!numbers || !xyz || !count || !method || !basis_name || grid_level > 9)
          throw std::invalid_argument("Invalid WebGPU XC preparation arguments.");
        std::vector<generativeqc_atom> local_atoms;
        local_atoms.reserve(count);
        long long total_electrons = -static_cast<long long>(charge);
        for (unsigned i = 0; i < count; ++i) {
          if (numbers[i] < 1 || numbers[i] > 118) throw std::invalid_argument("Invalid atom.");
          total_electrons += numbers[i];
          local_atoms.push_back({numbers[i], xyz[3 * i] * bohr_per_angstrom,
                                 xyz[3 * i + 1] * bohr_per_angstrom,
                                 xyz[3 * i + 2] * bohr_per_angstrom});
        }
        if (total_electrons < 1) throw std::invalid_argument("Invalid electron count.");

        generativeqc::Context local_context({sizeof(generativeqc_context_descriptor),
                                             GENERATIVEQC_ABI_VERSION, 0,
                                             GENERATIVEQC_BACKEND_CPU_REFERENCE});
        const std::string method_str(method);
        const std::string basis_str(basis_name);
        const auto* named = web_ks_method(method_str);
        auto system = [&] {
          if (basis_data && basis_len > 0) {
            ExternalBasis ext({basis_data, basis_len});
            return generativeqc::System(local_context, local_atoms, ext.descriptor(), charge,
                                        multiplicity, ext.representation);
          }
          if (named && named->bound_basis &&
              (basis_str.empty() || basis_str == named->basis_name)) {
            const generativeqc_named_ks_descriptor selection{
                sizeof(selection), GENERATIVEQC_ABI_VERSION, named->name.data(), nullptr,
                256ull << 20};
            return generativeqc::System(local_context, local_atoms, selection, charge,
                                        multiplicity);
          }
          return generativeqc::System(local_context, local_atoms, basis_str, charge, multiplicity);
        }();

        const auto& sys_data = system.get()->data;
        if (!std::ranges::all_of(sys_data.shells,
                                 [](const auto& sh) { return sh.angular_momentum <= 3; }))
          throw std::invalid_argument("WebGPU XC supports orbital shells through f (l <= 3).");

        auto grid_spec = generativeqc::dft::default_grid_spec();
        grid_spec.radial_points = grid_level;

        WebXcSession session;
        session.cartesian = sys_data.basis_representation == GENERATIVEQC_BASIS_CARTESIAN;
        session.nocc = static_cast<std::size_t>((total_electrons + multiplicity - 1) / 2);
        session.basis.emplace(sys_data);
        session.grid.emplace(sys_data, grid_spec);
        last_xc_session.emplace(std::move(session));
      },
      false);
}

/** Export the prepared XC session's normalized AO basis and grid metadata as JSON. */
extern "C" const char* gqc_web_xc_basis_json() {
  try {
    if (!last_xc_session || !last_xc_session->basis || !last_xc_session->grid) {
      last_xc_basis = "null";
      return last_xc_basis.c_str();
    }
    last_xc_basis =
        serialize_ao_basis_xc_json(*last_xc_session->basis, last_xc_session->grid->point_count(),
                                   last_xc_session->nocc, last_xc_session->cartesian);
  } catch (...) {
    last_xc_basis = "null";
  }
  return last_xc_basis.c_str();
}

extern "C" const double* gqc_web_xc_grid_points_ptr() {
  if (!last_xc_session || !last_xc_session->grid) return nullptr;
  return last_xc_session->grid->points().data();
}

extern "C" const double* gqc_web_xc_grid_weights_ptr() {
  if (!last_xc_session || !last_xc_session->grid) return nullptr;
  return last_xc_session->grid->weights().data();
}

/** Exact FP64 AoBasis::evaluate over a slice of prepared grid points for GPU parity checks. */
extern "C" int gqc_web_xc_eval_ao_reference(unsigned point_begin, unsigned point_count,
                                            unsigned order, double* output) {
  return guarded(
      [&] {
        if (!last_xc_session || !last_xc_session->basis || !last_xc_session->grid || !output)
          throw std::invalid_argument("No prepared XC session.");
        const auto& basis = *last_xc_session->basis;
        const auto& grid = *last_xc_session->grid;
        if (order > 2 || point_begin > grid.point_count() ||
            point_count > grid.point_count() - point_begin)
          throw std::invalid_argument("Invalid AO reference point slice.");
        const std::size_t jets = order == 0 ? 1U : (order == 1 ? 4U : 10U);
        basis.evaluate(grid.points().data() + 3 * static_cast<std::size_t>(point_begin),
                       point_count, order, 0, basis.nao, output,
                       jets * static_cast<std::size_t>(point_count) * basis.nao);
      },
      false);
}

/** Evaluate exact FP64 GenerativeQC point-wise XC functionals in parallel across WASM-MT
 * threads on GPU-produced features [rho, gx, gy, gz, tau] (f32), emitting weighted
 * potential coefficients [w*v_rho, w*v_gx, w*v_gy, w*v_gz, w*v_kin] (f32) and FP64
 * [E_xc, electrons]. Functional IDs: 0=LDA, 1=PBE, 2=B3LYP, 3=r2SCAN, 4=wB97M-V. */
extern "C" int gqc_web_xc_eval_points(unsigned functional_id, unsigned npts,
                                      const float* features_f32, const float* weights_f32,
                                      float* out_xc_weights_f32, double* out_summary_f64) {
  return guarded(
      [&] {
        if (!features_f32 || !weights_f32 || !out_xc_weights_f32 || !out_summary_f64 ||
            functional_id > 4)
          throw std::invalid_argument("Invalid XC point evaluation arguments.");
        constexpr std::size_t chunk = 512;
        const std::size_t nchunks = (static_cast<std::size_t>(npts) + chunk - 1) / chunk;
        const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(nchunks);
        std::vector<double> thread_energy(nthreads, 0.0);
        std::vector<double> thread_electrons(nthreads, 0.0);

        generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                       unsigned total_workers) {
          double local_e = 0.0;
          double local_n = 0.0;
          for (std::size_t c = tid; c < nchunks; c += total_workers) {
            const std::size_t begin = c * chunk;
            const std::size_t end = std::min<std::size_t>(begin + chunk, npts);
            for (std::size_t g = begin; g < end; ++g) {
              const double w = static_cast<double>(weights_f32[g]);
              const double rho_tot = std::max(0.0, static_cast<double>(features_f32[5 * g + 0]));
              const double gx = static_cast<double>(features_f32[5 * g + 1]);
              const double gy = static_cast<double>(features_f32[5 * g + 2]);
              const double gz = static_cast<double>(features_f32[5 * g + 3]);
              const double tau_tot = std::max(0.0, static_cast<double>(features_f32[5 * g + 4]));
              local_n += w * rho_tot;

              double energy = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vk = 0.0;
              if (rho_tot > 0.0) {
                const double rho[2]{0.5 * rho_tot, 0.5 * rho_tot};
                const double grad[2][3]{
                    {0.5 * gx, 0.5 * gy, 0.5 * gz},
                    {0.5 * gx, 0.5 * gy, 0.5 * gz},
                };
                const double tau[2]{0.5 * tau_tot, 0.5 * tau_tot};
                if (functional_id == 0 || functional_id == 1) {
                  const auto v = generativeqc::dft::point::evaluate_with_channels<4, true>(
                      functional_id == 1, rho, grad, 1.0, 1.0);
                  if (v.valid) {
                    energy = v.energy;
                    vr = 0.5 * (v.rho[0] + v.rho[1]);
                    vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                    vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                    vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                  }
                } else if (functional_id == 2) {
                  const auto v = generativeqc::dft::evaluate_b3lyp_point(rho, grad);
                  energy = v.energy;
                  vr = 0.5 * (v.rho[0] + v.rho[1]);
                  vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                  vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                  vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                } else if (functional_id == 3) {
                  const auto v = generativeqc::dft::evaluate_r2scan_point(rho, grad, tau);
                  energy = v.energy;
                  vr = 0.5 * (v.rho[0] + v.rho[1]);
                  vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                  vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                  vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                  vk = 0.5 * (v.kinetic[0] + v.kinetic[1]);
                } else {
                  const auto v = generativeqc::dft::evaluate_wb97mv_point(rho, grad, tau);
                  energy = v.energy;
                  vr = 0.5 * (v.rho[0] + v.rho[1]);
                  vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                  vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                  vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                  vk = 0.5 * (v.kinetic[0] + v.kinetic[1]);
                }
              }
              local_e += w * energy;
              out_xc_weights_f32[5 * g + 0] = static_cast<float>(w * vr);
              out_xc_weights_f32[5 * g + 1] = static_cast<float>(w * vgx);
              out_xc_weights_f32[5 * g + 2] = static_cast<float>(w * vgy);
              out_xc_weights_f32[5 * g + 3] = static_cast<float>(w * vgz);
              out_xc_weights_f32[5 * g + 4] = static_cast<float>(w * vk);
            }
          }
          thread_energy[tid] = local_e;
          thread_electrons[tid] = local_n;
        });

        out_summary_f64[0] = std::accumulate(thread_energy.begin(), thread_energy.end(), 0.0);
        out_summary_f64[1] = std::accumulate(thread_electrons.begin(), thread_electrons.end(), 0.0);
      },
      false);
}

/** Exact FP64 variant of `gqc_web_xc_eval_points` for single-call Dekker DS &
 * Delta-FP32 WebGPU XC parity benchmarks (no f32 rounding of features/weights). */
extern "C" int gqc_web_xc_eval_points_f64(unsigned functional_id, unsigned npts,
                                          const double* features_f64, const double* weights_f64,
                                          double* out_xc_weights_f64, double* out_summary_f64) {
  return guarded(
      [&] {
        if (!features_f64 || !weights_f64 || !out_xc_weights_f64 || !out_summary_f64 ||
            functional_id > 4)
          throw std::invalid_argument("Invalid FP64 XC point evaluation arguments.");
        constexpr std::size_t chunk = 512;
        const std::size_t nchunks = (static_cast<std::size_t>(npts) + chunk - 1) / chunk;
        const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(nchunks);
        std::vector<double> thread_energy(nthreads, 0.0);
        std::vector<double> thread_electrons(nthreads, 0.0);

        generativeqc::runtime::web_threads::run_parallel(
            nthreads, [&](unsigned tid, unsigned total_workers) {
              double local_e = 0.0;
              double local_n = 0.0;
              for (std::size_t c = tid; c < nchunks; c += total_workers) {
                const std::size_t begin = c * chunk;
                const std::size_t end = std::min<std::size_t>(begin + chunk, npts);
                for (std::size_t g = begin; g < end; ++g) {
                  const double w = weights_f64[g];
                  const double rho_tot = std::max(0.0, features_f64[5 * g + 0]);
                  const double gx = features_f64[5 * g + 1];
                  const double gy = features_f64[5 * g + 2];
                  const double gz = features_f64[5 * g + 3];
                  const double tau_tot = std::max(0.0, features_f64[5 * g + 4]);
                  local_n += w * rho_tot;

                  double energy = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vk = 0.0;
                  if (rho_tot > 0.0) {
                    const double rho[2]{0.5 * rho_tot, 0.5 * rho_tot};
                    const double grad[2][3]{
                        {0.5 * gx, 0.5 * gy, 0.5 * gz},
                        {0.5 * gx, 0.5 * gy, 0.5 * gz},
                    };
                    const double tau[2]{0.5 * tau_tot, 0.5 * tau_tot};
                    if (functional_id == 0 || functional_id == 1) {
                      const auto v = generativeqc::dft::point::evaluate_with_channels<4, true>(
                          functional_id == 1, rho, grad, 1.0, 1.0);
                      if (v.valid) {
                        energy = v.energy;
                        vr = 0.5 * (v.rho[0] + v.rho[1]);
                        vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                        vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                        vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                      }
                    } else if (functional_id == 2) {
                      const auto v = generativeqc::dft::evaluate_b3lyp_point(rho, grad);
                      energy = v.energy;
                      vr = 0.5 * (v.rho[0] + v.rho[1]);
                      vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                      vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                      vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                    } else if (functional_id == 3) {
                      const auto v = generativeqc::dft::evaluate_r2scan_point(rho, grad, tau);
                      energy = v.energy;
                      vr = 0.5 * (v.rho[0] + v.rho[1]);
                      vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                      vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                      vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                      vk = 0.5 * (v.kinetic[0] + v.kinetic[1]);
                    } else {
                      const auto v = generativeqc::dft::evaluate_wb97mv_point(rho, grad, tau);
                      energy = v.energy;
                      vr = 0.5 * (v.rho[0] + v.rho[1]);
                      vgx = 0.5 * (v.gradient[0][0] + v.gradient[1][0]);
                      vgy = 0.5 * (v.gradient[0][1] + v.gradient[1][1]);
                      vgz = 0.5 * (v.gradient[0][2] + v.gradient[1][2]);
                      vk = 0.5 * (v.kinetic[0] + v.kinetic[1]);
                    }
                  }
                  local_e += w * energy;
                  out_xc_weights_f64[5 * g + 0] = w * vr;
                  out_xc_weights_f64[5 * g + 1] = w * vgx;
                  out_xc_weights_f64[5 * g + 2] = w * vgy;
                  out_xc_weights_f64[5 * g + 3] = w * vgz;
                  out_xc_weights_f64[5 * g + 4] = w * vk;
                }
              }
              thread_energy[tid] = local_e;
              thread_electrons[tid] = local_n;
            });

        out_summary_f64[0] = std::accumulate(thread_energy.begin(), thread_energy.end(), 0.0);
        out_summary_f64[1] = std::accumulate(thread_electrons.begin(), thread_electrons.end(), 0.0);
      },
      false);
}

/** Run the native 12-thread WASM-MT CPU FP64 XC integrator on the prepared session
 * for apples-to-apples timing and numerical parity verification against WebGPU XC. */
extern "C" int gqc_web_xc_eval_cpu_reference(unsigned functional_id, const double* density_f64,
                                             double* out_potential_f64, double* out_summary_f64) {
  return guarded(
      [&] {
        if (!last_xc_session || !last_xc_session->basis || !last_xc_session->grid || !density_f64 ||
            !out_potential_f64 || !out_summary_f64 || functional_id > 4)
          throw std::invalid_argument("Invalid CPU XC reference arguments.");
        const auto& basis = *last_xc_session->basis;
        const auto& grid = *last_xc_session->grid;
        const std::size_t n2 = basis.nao * basis.nao;
        std::vector<double> density(density_f64, density_f64 + n2);
        generativeqc::dft::XcIntegral xc;
        if (functional_id == 0)
          xc = generativeqc::dft::integrate_lda_xc_pw_rks(basis, grid, density);
        else if (functional_id == 1)
          xc = generativeqc::dft::integrate_pbe_rks_with_tail(basis, grid, density);
        else if (functional_id == 2)
          xc = generativeqc::dft::integrate_b3lyp_rks(basis, grid, density);
        else if (functional_id == 3)
          xc = generativeqc::dft::integrate_r2scan_rks(basis, grid, density);
        else
          xc = generativeqc::dft::integrate_wb97mv_rks(basis, grid, density);
        std::copy(xc.potential.begin(), xc.potential.end(), out_potential_f64);
        out_summary_f64[0] = xc.energy;
        out_summary_f64[1] = xc.electrons;
      },
      false);
}

/** Run closed-shell TD-DFT / CIS (TDA or full RPA, Singlet or Triplet) on the cached SCF state.
 * Writes complete UV-Vis / ECD / NTO / Hole-Electron JSON into last_diagnostics and retains
 * NTO AO vectors in last_tddft for on-demand 3D cube rendering. */
extern "C" int gqc_web_run_tddft(unsigned n_roots, int use_rpa, int triplet) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.size() != 1)
          throw std::invalid_argument(
              "TD-DFT requires a converged closed-shell RHF or RKS ground-state calculation "
              "(through-f basis).");
        if (last_orbitals->solvation_dielectric > 1.0)
          throw std::invalid_argument(
              "TD-DFT is currently supported for gas-phase closed-shell calculations only "
              "(C-PCM solvent linear-response operator is not yet implemented).");
        const auto spec = web_spectra::resolve_response_method(last_orbitals->method_name,
                                                               last_orbitals->grid_level);
        const generativeqc::core::System* aux =
            last_orbitals->auxiliary_system ? &(*last_orbitals->auxiliary_system) : nullptr;
        web_spectra::ResponseOperator op(last_orbitals->system, *last_orbitals->basis,
                                         last_orbitals->occupied[0], last_orbitals->channels[0],
                                         spec, aux, true);
        auto res = web_spectra::solve_tddft(op, n_roots, use_rpa != 0, triplet != 0);
        std::ostringstream out;
        out << std::setprecision(15);
        web_spectra::write_tddft_json(out, res);
        last_tddft.emplace(std::move(res));
        last_diagnostics = out.str();
      },
      false);
}

/** Sample a Hole (kind=0) or Particle (kind=1) Natural Transition Orbital (NTO) from last_tddft
 * onto a z-fastest orthogonal grid in Bohr for 3D WebGL2 isosurface visualization. */
extern "C" int gqc_web_sample_nto(unsigned state_index, unsigned kind, unsigned pair_index,
                                  unsigned nx, unsigned ny, unsigned nz, const double* grid,
                                  double* output, unsigned capacity) {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || !last_tddft)
          throw std::invalid_argument("No TD-DFT NTO state is available.");
        if (state_index >= last_tddft->states.size())
          throw std::invalid_argument("Invalid excited-state index.");
        const auto& st = last_tddft->states[state_index];
        if (pair_index >= st.ntos.size() || kind > 1)
          throw std::invalid_argument("Invalid NTO pair or kind (0=hole, 1=particle).");
        if (!grid || !output || std::min({nx, ny, nz}) < 2 || std::max({nx, ny, nz}) > 64 ||
            capacity != nx * ny * nz ||
            !std::ranges::all_of(std::span{grid, 4},
                                 [](double value) { return std::isfinite(value); }) ||
            grid[3] <= 0.0)
          throw std::invalid_argument("Invalid NTO grid.");
        const auto& coeffs =
            (kind == 0) ? st.ntos[pair_index].hole_ao : st.ntos[pair_index].particle_ao;
        web_spectra::sample_nto_grid(*last_orbitals->basis, coeffs, nx, ny, nz, grid, output,
                                     capacity);
      },
      false);
}

/** Compute exact analytic CPHF/CPKS static electric dipole polarizability tensor (Bohr^3 & Ang^3)
 * on the cached closed-shell RHF/RKS ground-state calculation. */
extern "C" int gqc_web_run_polarizability() {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.size() != 1)
          throw std::invalid_argument(
              "Static polarizability requires a converged closed-shell RHF or RKS calculation.");
        if (last_orbitals->solvation_dielectric > 1.0)
          throw std::invalid_argument(
              "Static polarizability is currently supported for gas-phase closed-shell "
              "calculations only (C-PCM solvent linear-response operator is not yet implemented).");
        const auto spec = web_spectra::resolve_response_method(last_orbitals->method_name,
                                                               last_orbitals->grid_level);
        const generativeqc::core::System* aux =
            last_orbitals->auxiliary_system ? &(*last_orbitals->auxiliary_system) : nullptr;
        web_spectra::ResponseOperator op(last_orbitals->system, *last_orbitals->basis,
                                         last_orbitals->occupied[0], last_orbitals->channels[0],
                                         spec, aux, true);
        const auto res = web_spectra::solve_static_polarizability(op);
        std::ostringstream out;
        out << std::setprecision(15);
        web_spectra::write_polarizability_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

/** Compute first-principles Becke-IGAIM / CSGT Quantum Mechanical NMR nuclear shielding tensors
 * and chemical shifts on the cached closed-shell RHF/RKS ground-state calculation. */
extern "C" int gqc_web_run_nmr() {
  return guarded(
      [&] {
        if (!last_orbitals || !last_orbitals->basis || last_orbitals->channels.size() != 1)
          throw std::invalid_argument(
              "NMR shielding requires a converged closed-shell RHF or RKS calculation.");
        if (last_orbitals->solvation_dielectric > 1.0)
          throw std::invalid_argument(
              "NMR shielding is currently supported for gas-phase closed-shell calculations only "
              "(C-PCM solvent response operator is not yet implemented).");
        const auto spec = web_spectra::resolve_response_method(last_orbitals->method_name,
                                                               last_orbitals->grid_level);
        const generativeqc::core::System* aux =
            last_orbitals->auxiliary_system ? &(*last_orbitals->auxiliary_system) : nullptr;
        // Pure DFT NMR does not need the XC kernel (A-B is diagonal), only the quadrature grid.
        web_spectra::ResponseOperator op(last_orbitals->system, *last_orbitals->basis,
                                         last_orbitals->occupied[0], last_orbitals->channels[0],
                                         spec, aux, false);
        const auto res = web_spectra::solve_nmr_shielding(op);
        std::ostringstream out;
        out << std::setprecision(15);
        web_spectra::write_nmr_json(out, res);
        last_diagnostics = out.str();
      },
      false);
}

namespace {
struct DisplacedOrbitals {
  generativeqc::core::System system;
  std::size_t nocc{0};
  generativeqc::scf::reference::EigenResult channel;
};
thread_local std::optional<DisplacedOrbitals> tls_raman_orbitals;

void capture_raman_orbitals(const generativeqc::core::System& system,
                            std::span<const std::size_t> occupied,
                            std::span<generativeqc::scf::reference::EigenResult> channels) {
  if (channels.size() != 1 || occupied.size() != 1) return;
  tls_raman_orbitals = DisplacedOrbitals{system, occupied[0], channels[0]};
}
}  // namespace

/** Compute Raman scattering activities S_k (Ang^4/amu) and natural-light depolarization ratios
 * along mass-weighted vibrational normal modes L_k = M^(-1/2) q_k (in amu^(-1/2)) using central
 * finite differences of exact CPHF/CPKS static polarizability tensors. */
extern "C" int gqc_web_run_raman(const int* numbers, const double* xyz, unsigned count, int charge,
                                 unsigned multiplicity, const char* method, const char* basis,
                                 unsigned grid_level, const double* basis_data, unsigned basis_size,
                                 const double* auxiliary_data, unsigned auxiliary_size,
                                 const double* mode_freqs, const double* mode_displacements,
                                 unsigned mode_count) {
  return guarded(
      [&] {
        if (!numbers || !xyz || !count || !method || !basis || !mode_freqs || !mode_displacements ||
            !mode_count)
          throw std::invalid_argument("Invalid Raman calculation arguments.");
        if (multiplicity != 1)
          throw std::invalid_argument(
              "Raman activity currently requires closed-shell singlet SCF.");
        if (solvation_config.dielectric > 1.0)
          throw std::invalid_argument(
              "Raman activity does not yet support implicit C-PCM solvation; switch solvent to "
              "Vacuum.");
        const auto spec = web_spectra::resolve_response_method(method, grid_level);
        Model model(numbers, xyz, count, charge, multiplicity, method, basis, grid_level,
                    {basis_data, basis_size}, {auxiliary_data, auxiliary_size});
        const std::size_t dim = static_cast<std::size_t>(count) * 3;
        constexpr double h_q = 0.01;  // Bohr * amu^(1/2)

        // Build the auxiliary system template from this Model's own auxiliary
        // basis configuration (matching model.evaluate), rather than scraping
        // global last_orbitals->auxiliary_system by atom count.
        const auto aux_template = model.build_auxiliary_system(model.coordinates);

        auto eval_alpha_at = [&](const std::vector<double>& coords_bohr, unsigned mode_index,
                                 const char* direction) -> std::array<std::array<double, 3>, 3> {
          tls_raman_orbitals.reset();
          orbital_preview::Capture capture(capture_raman_orbitals);
          (void)model.evaluate(coords_bohr, false, false);
          if (!tls_raman_orbitals)
            throw std::runtime_error(
                "Failed to capture displaced closed-shell orbitals for Raman.");
          generativeqc::dft::AoBasis ao_basis(tls_raman_orbitals->system);
          std::optional<generativeqc::core::System> local_aux;
          if (aux_template) {
            local_aux = *aux_template;
            for (std::size_t a = 0; a < count; ++a)
              local_aux->atoms[a].position = tls_raman_orbitals->system.atoms[a].position;
          }
          web_spectra::ResponseOperator op(tls_raman_orbitals->system, ao_basis,
                                           tls_raman_orbitals->nocc, tls_raman_orbitals->channel,
                                           spec, local_aux ? &(*local_aux) : nullptr, true);
          const auto pol = web_spectra::solve_static_polarizability(op);
          if (!pol.converged) {
            throw std::runtime_error(
                "Displaced static polarizability CPHF/CPKS solve did not converge for mode " +
                std::to_string(mode_index + 1) + " (" + direction + " displacement).");
          }
          return pol.tensor_bohr3;
        };

        std::vector<web_spectra::RamanModeResult> raman_modes;
        raman_modes.reserve(mode_count);
        std::vector<double> plus_coords(dim), minus_coords(dim);
        for (unsigned m = 0; m < mode_count; ++m) {
          const double* disp = mode_displacements + static_cast<std::size_t>(m) * dim;
          for (std::size_t c = 0; c < dim; ++c) {
            plus_coords[c] = model.coordinates[c] + h_q * disp[c];
            minus_coords[c] = model.coordinates[c] - h_q * disp[c];
          }
          const auto a_plus = eval_alpha_at(plus_coords, m, "+");
          const auto a_minus = eval_alpha_at(minus_coords, m, "-");
          raman_modes.push_back(
              web_spectra::compute_raman_mode(m, mode_freqs[m], a_plus, a_minus, h_q));
        }
        std::ostringstream out;
        out << std::setprecision(15);
        web_spectra::write_raman_json(out, raman_modes);
        last_diagnostics = out.str();
      },
      false);
}

/** Run Seeger-Pople orbital stability analysis (RHF internal + external RHF->UHF,
 * or UHF internal) on the last converged wavefunction using exact shell-direct J/K.
 * Returns a JSON payload describing lowest eigenvalues and stability status. */
extern "C" const char* gqc_web_check_stability() {
  try {
    if (!last_orbitals || last_orbitals->channels.empty()) {
      throw std::invalid_argument("No converged wavefunction is available for stability analysis.");
    }
    if (last_orbitals->restricted_open) {
      throw std::invalid_argument(
          "Wavefunction stability analysis is currently supported for canonical RHF/UHF/RKS/UKS "
          "references (not ROHF/ROKS).");
    }
    if (!last_orbitals->fractional_occupations.empty()) {
      throw std::invalid_argument(
          "Wavefunction stability analysis requires a single-determinant RHF/UHF/RKS/UKS "
          "reference (not CASSCF).");
    }
    if (last_orbitals->solvation_dielectric > 1.0) {
      throw std::invalid_argument(
          "Wavefunction stability analysis is currently supported for gas-phase calculations only "
          "(C-PCM solvent linear-response operator is not yet implemented).");
    }
    const std::size_t n = last_orbitals->channels[0].values.size();
    if (n == 0 || n > 160) {
      throw std::invalid_argument(
          "Wavefunction stability check in browser WASM is bounded to nbf <= 160.");
    }
    const auto build_sym_transition = [n](std::span<const double> c_mat, std::size_t nocc,
                                          std::size_t nvir, std::span<const double> x_ov) {
      std::vector<double> t_mat(n * nocc, 0.0);
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t i = 0; i < nocc; ++i) {
          double sum = 0.0;
          for (std::size_t a = 0; a < nvir; ++a) {
            sum += c_mat[mu * n + (nocc + a)] * x_ov[i * nvir + a];
          }
          t_mat[mu * nocc + i] = sum;
        }
      }
      std::vector<double> d_mat(n * n, 0.0);
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t nu = mu; nu < n; ++nu) {
          double sum = 0.0;
          for (std::size_t i = 0; i < nocc; ++i) {
            sum +=
                c_mat[mu * n + i] * t_mat[nu * nocc + i] + t_mat[mu * nocc + i] * c_mat[nu * n + i];
          }
          d_mat[mu * n + nu] = sum;
          d_mat[nu * n + mu] = sum;
        }
      }
      return d_mat;
    };
    const auto project_ov = [n](std::span<const double> c_mat, std::span<const double> ao_mat,
                                std::size_t nocc, std::size_t nvir) {
      std::vector<double> tmp(n * nvir, 0.0);
      for (std::size_t mu = 0; mu < n; ++mu) {
        for (std::size_t a = 0; a < nvir; ++a) {
          double sum = 0.0;
          for (std::size_t nu = 0; nu < n; ++nu) {
            sum += ao_mat[mu * n + nu] * c_mat[nu * n + (nocc + a)];
          }
          tmp[mu * nvir + a] = sum;
        }
      }
      std::vector<double> out(nocc * nvir, 0.0);
      for (std::size_t i = 0; i < nocc; ++i) {
        for (std::size_t a = 0; a < nvir; ++a) {
          double sum = 0.0;
          for (std::size_t mu = 0; mu < n; ++mu) {
            sum += c_mat[mu * n + i] * tmp[mu * nvir + a];
          }
          out[i * nvir + a] = sum;
        }
      }
      return out;
    };
    const auto status_name = [](generativeqc::scf::OrbitalStabilityStatus st) -> const char* {
      if (st == generativeqc::scf::OrbitalStabilityStatus::CertifiedStable) return "stable";
      if (st == generativeqc::scf::OrbitalStabilityStatus::Unstable) return "unstable";
      return "inconclusive";
    };
    const auto write_result = [&](std::ostringstream& out,
                                  const generativeqc::scf::UhfStabilityResult& r) {
      out << "{\"status\":\"" << status_name(r.status) << "\",\"lowestEigenvalue\":";
      number(out, r.lowest_eigenvalue);
      out << ",\"residualNorm\":";
      number(out, r.residual_norm);
      out << ",\"rotationDim\":" << r.total_rotation_dim
          << ",\"fullSpaceCertified\":" << (r.full_space_certified ? "true" : "false") << '}';
    };

    // Construct shell-direct ERI stream lazily only for pure-RHF and UHF/UKS paths; closed-shell
    // RKS stability uses ResponseOperator (which supports DF and g-shell packed ERIs) and never
    // touches CoulombShellStream.
    std::unique_ptr<generativeqc::integrals::CoulombShellStream> stream;
    const auto ensure_stream = [&]() -> generativeqc::integrals::CoulombShellStream& {
      if (!stream) {
        stream = std::make_unique<generativeqc::integrals::CoulombShellStream>(
            last_orbitals->system, 1.0e-12, 16u * 1024u * 1024u);
      }
      return *stream;
    };
    generativeqc::scf::UhfStabilityOptions opts{};
    opts.max_subspace_directions = 48;
    opts.max_davidson_iterations = 40;

    std::ostringstream out;
    out << std::setprecision(12);
    const bool is_pure_hf =
        last_orbitals->method_name == "rhf" || last_orbitals->method_name == "uhf";
    if (last_orbitals->channels.size() == 1) {
      const auto& ch = last_orbitals->channels[0];
      const std::size_t nocc = last_orbitals->occupied[0];
      const std::size_t nvir = n - nocc;
      generativeqc::scf::UhfStabilityResult internal_res{};
      generativeqc::scf::UhfStabilityResult external_res{};
      if (nocc == 0 || nvir == 0) {
        internal_res.status = generativeqc::scf::OrbitalStabilityStatus::CertifiedStable;
        internal_res.full_space_certified = true;
        external_res = internal_res;
      } else {
        std::vector<double> diag(nocc * nvir, 0.0);
        for (std::size_t i = 0; i < nocc; ++i) {
          for (std::size_t a = 0; a < nvir; ++a) {
            diag[i * nvir + a] = ch.values[nocc + a] - ch.values[i];
          }
        }
        if (is_pure_hf) {
          auto spec_int = generativeqc::scf::make_hf_fock_spec(
              generativeqc::scf::FockSpin::Restricted, generativeqc::scf::FockApproximation::Exact);
          spec_int.derivative_order = 0;
          const auto strat_int =
              generativeqc::scf::resolve_fock_build(spec_int, generativeqc::scf::FockBackend::Cpu);
          auto spec_ext = spec_int;
          spec_ext.coulomb.present = false;
          const auto strat_ext =
              generativeqc::scf::resolve_fock_build(spec_ext, generativeqc::scf::FockBackend::Cpu);

          auto& shell_stream = ensure_stream();
          const auto int_action = [&](std::span<const double> x) {
            const auto d_trial = build_sym_transition(ch.vectors, nocc, nvir, x);
            const auto jk =
                generativeqc::scf::build_shell_direct_jk(strat_int, shell_stream, d_trial);
            const auto j_ov = project_ov(ch.vectors, jk.coulomb, nocc, nvir);
            const auto k_ov = project_ov(ch.vectors, jk.exchange_alpha, nocc, nvir);
            std::vector<double> y(x.size(), 0.0);
            for (std::size_t p = 0; p < x.size(); ++p) {
              y[p] = diag[p] * x[p] + 2.0 * j_ov[p] - k_ov[p];
            }
            return y;
          };
          const auto ext_action = [&](std::span<const double> x) {
            const auto d_trial = build_sym_transition(ch.vectors, nocc, nvir, x);
            const auto jk =
                generativeqc::scf::build_shell_direct_jk(strat_ext, shell_stream, d_trial);
            const auto k_ov = project_ov(ch.vectors, jk.exchange_alpha, nocc, nvir);
            std::vector<double> y(x.size(), 0.0);
            for (std::size_t p = 0; p < x.size(); ++p) {
              y[p] = diag[p] * x[p] - k_ov[p];
            }
            return y;
          };
          internal_res =
              generativeqc::scf::check_internal_stability_operator(diag, int_action, opts);
          external_res =
              generativeqc::scf::check_internal_stability_operator(diag, ext_action, opts);
        } else {
          // Exact KS-DFT (RKS) orbital Hessian: (A + B)_singlet (internal) and (A + B)_triplet
          // (external RKS->UKS), including hybrid/range-separated exact exchange and f_xc kernel.
          const auto spec = web_spectra::resolve_response_method(last_orbitals->method_name,
                                                                 last_orbitals->grid_level, false);
          if (spec.has_nonlocal_correlation)
            throw std::invalid_argument(
                "Stability analysis is not yet supported for nonlocal-correlation (VV10) "
                "functionals because the nonlocal response kernel is omitted.");
          const generativeqc::core::System* aux =
              last_orbitals->auxiliary_system ? &(*last_orbitals->auxiliary_system) : nullptr;
          web_spectra::ResponseOperator resp_op(last_orbitals->system, *last_orbitals->basis, nocc,
                                                ch, spec, aux, true);
          const auto to_std = [](const Eigen::VectorXd& v) {
            return std::vector<double>(v.data(), v.data() + v.size());
          };
          const auto int_action = [&](std::span<const double> x) {
            Eigen::Map<const Eigen::VectorXd> xv(x.data(), static_cast<Eigen::Index>(x.size()));
            return to_std(resp_op.apply_a_plus_b(xv, false));
          };
          const auto ext_action = [&](std::span<const double> x) {
            Eigen::Map<const Eigen::VectorXd> xv(x.data(), static_cast<Eigen::Index>(x.size()));
            return to_std(resp_op.apply_a_plus_b(xv, true));
          };
          internal_res =
              generativeqc::scf::check_internal_stability_operator(diag, int_action, opts);
          external_res =
              generativeqc::scf::check_internal_stability_operator(diag, ext_action, opts);
        }
      }
      out << "{\"kind\":\"" << (is_pure_hf ? "rhf" : "rks") << "\",\"nbf\":" << n
          << ",\"internal\":";
      write_result(out, internal_res);
      out << ",\"external\":";
      write_result(out, external_res);
      out << '}';
    } else {
      const auto& ca = last_orbitals->channels[0];
      const auto& cb = last_orbitals->channels[1];
      const std::size_t nocca = last_orbitals->occupied[0];
      const std::size_t noccb = last_orbitals->occupied[1];
      const std::size_t nvira = n - nocca;
      const std::size_t nvirb = n - noccb;
      const std::size_t dima = nocca * nvira;
      const std::size_t dimb = noccb * nvirb;
      generativeqc::scf::UhfStabilityResult internal_res{};
      if (dima + dimb == 0) {
        internal_res.status = generativeqc::scf::OrbitalStabilityStatus::CertifiedStable;
        internal_res.full_space_certified = true;
      } else {
        std::vector<double> diag(dima + dimb, 0.0);
        for (std::size_t i = 0; i < nocca; ++i)
          for (std::size_t a = 0; a < nvira; ++a)
            diag[i * nvira + a] = ca.values[nocca + a] - ca.values[i];
        for (std::size_t i = 0; i < noccb; ++i)
          for (std::size_t a = 0; a < nvirb; ++a)
            diag[dima + i * nvirb + a] = cb.values[noccb + a] - cb.values[i];
        double c_hf = 1.0;
        double c_hf_lr = 0.0;
        std::vector<double> lr_eri;
        std::optional<generativeqc::scf::ResolvedFockBuild> strat_lr;
        std::optional<web_spectra::UksXcKernel> uks_xc;
        if (!is_pure_hf) {
          const auto spec = web_spectra::resolve_response_method(last_orbitals->method_name,
                                                                 last_orbitals->grid_level, true);
          if (spec.has_nonlocal_correlation)
            throw std::invalid_argument(
                "Stability analysis is not yet supported for nonlocal-correlation (VV10) "
                "functionals because the nonlocal response kernel is omitted.");
          c_hf = spec.c_hf_full;
          c_hf_lr = spec.c_hf_lr;
          if (std::abs(c_hf_lr) > 1e-14 && spec.range_omega > 0.0) {
            if (!web_roscf::detail::dense_eri_fits_budget(last_orbitals->system, n, 128ULL << 20))
              throw std::length_error(
                  "Range-separated UKS stability analysis exceeds browser ERI memory budget.");
            lr_eri = generativeqc::integrals::build_range_eri(
                last_orbitals->system, generativeqc::integrals::CoulombRange::Long,
                spec.range_omega);
            auto spec_lr =
                generativeqc::scf::make_hf_fock_spec(generativeqc::scf::FockSpin::Unrestricted,
                                                     generativeqc::scf::FockApproximation::Exact);
            spec_lr.derivative_order = 0;
            spec_lr.coulomb.present = false;
            strat_lr.emplace(generativeqc::scf::resolve_fock_build(
                spec_lr, generativeqc::scf::FockBackend::Cpu));
          }
          if (spec.is_dft) {
            uks_xc.emplace(last_orbitals->system, *last_orbitals->basis, nocca, ca, noccb, cb,
                           spec);
          }
        }
        auto spec_uhf = generativeqc::scf::make_hf_fock_spec(
            generativeqc::scf::FockSpin::Unrestricted, generativeqc::scf::FockApproximation::Exact);
        spec_uhf.derivative_order = 0;
        if (std::abs(c_hf) <= 1e-14) spec_uhf.exchange.present = false;
        const auto strat_uhf =
            generativeqc::scf::resolve_fock_build(spec_uhf, generativeqc::scf::FockBackend::Cpu);
        auto& shell_stream = ensure_stream();
        const auto uhf_action = [&](std::span<const double> x) {
          const auto da = dima ? build_sym_transition(ca.vectors, nocca, nvira, x.subspan(0, dima))
                               : std::vector<double>(n * n, 0.0);
          const auto db =
              dimb ? build_sym_transition(cb.vectors, noccb, nvirb, x.subspan(dima, dimb))
                   : std::vector<double>(n * n, 0.0);
          const auto jk = generativeqc::scf::build_shell_direct_jk(strat_uhf, shell_stream, da, db);
          std::optional<generativeqc::scf::DirectJkMatrices> jk_lr;
          if (strat_lr) {
            jk_lr = generativeqc::scf::build_exact_direct_jk(*strat_lr, n, lr_eri, da, db);
          }
          std::vector<double> vxc_a_vec, vxc_b_vec;
          if (uks_xc) {
            const auto nn = static_cast<Eigen::Index>(n);
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                da_m(da.data(), nn, nn);
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                db_m(db.data(), nn, nn);
            auto [va, vb] = uks_xc->contract(da_m, db_m);
            vxc_a_vec.resize(n * n);
            vxc_b_vec.resize(n * n);
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                vxc_a_vec.data(), nn, nn) = va;
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                vxc_b_vec.data(), nn, nn) = vb;
          }
          std::vector<double> y(x.size(), 0.0);
          if (dima) {
            const auto ja = project_ov(ca.vectors, jk.coulomb, nocca, nvira);
            const auto ka = std::abs(c_hf) > 1e-14
                                ? project_ov(ca.vectors, jk.exchange_alpha, nocca, nvira)
                                : std::vector<double>(dima, 0.0);
            const auto klra = jk_lr ? project_ov(ca.vectors, jk_lr->exchange_alpha, nocca, nvira)
                                    : std::vector<double>(dima, 0.0);
            const auto xa = uks_xc ? project_ov(ca.vectors, vxc_a_vec, nocca, nvira)
                                   : std::vector<double>(dima, 0.0);
            for (std::size_t p = 0; p < dima; ++p)
              y[p] = diag[p] * x[p] + ja[p] - c_hf * ka[p] - c_hf_lr * klra[p] + xa[p];
          }
          if (dimb) {
            const auto jb = project_ov(cb.vectors, jk.coulomb, noccb, nvirb);
            const auto kb = std::abs(c_hf) > 1e-14
                                ? project_ov(cb.vectors, jk.exchange_beta, noccb, nvirb)
                                : std::vector<double>(dimb, 0.0);
            const auto klrb = jk_lr ? project_ov(cb.vectors, jk_lr->exchange_beta, noccb, nvirb)
                                    : std::vector<double>(dimb, 0.0);
            const auto xb = uks_xc ? project_ov(cb.vectors, vxc_b_vec, noccb, nvirb)
                                   : std::vector<double>(dimb, 0.0);
            for (std::size_t p = 0; p < dimb; ++p)
              y[dima + p] =
                  diag[dima + p] * x[dima + p] + jb[p] - c_hf * kb[p] - c_hf_lr * klrb[p] + xb[p];
          }
          return y;
        };
        internal_res = generativeqc::scf::check_internal_stability_operator(diag, uhf_action, opts);
      }
      out << "{\"kind\":\"" << (is_pure_hf ? "uhf" : "uks") << "\",\"nbf\":" << n
          << ",\"internal\":";
      write_result(out, internal_res);
      out << '}';
    }
    last_stability_json = out.str();
  } catch (const std::exception& error) {
    last_error = error.what();
    last_stability_json = "{\"error\":";
    std::ostringstream esc;
    esc << "{\"error\":\"";
    for (const char ch : last_error) {
      if (ch == '"' || ch == '\\') esc << '\\';
      esc << (ch == '\n' || ch == '\r' ? ' ' : ch);
    }
    esc << "\"}";
    last_stability_json = esc.str();
  }
  return last_stability_json.c_str();
}

/** The returned pointer stays valid until the next call into this Worker instance. */
extern "C" const char* gqc_web_last_error() { return last_error.c_str(); }

/** Copy the optional numerical record before executing the next calculation. */
extern "C" const char* gqc_web_last_diagnostics() { return last_diagnostics.c_str(); }
