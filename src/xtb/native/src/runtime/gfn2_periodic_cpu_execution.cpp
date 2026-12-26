// SPDX-License-Identifier: GPL-3.0-or-later
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include "runtime/gfn2_periodic_cpu_execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "core/periodic_cell.hpp"
#include "data/parameters/gfn2.hpp"
#include "dft/dispersion/d4_element_data.hpp"
#include "dft/dispersion/d4_math.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "generated_gfn2_aes2_native.hpp"
#include "generated_gfn2_electronic_native.hpp"
#include "generated_gfn2_h0_native.hpp"
#include "generated_gfn2_pair_native.hpp"
#include "generated_gfn2_scc_free_energy_native.hpp"
#include "model/common/integrals.hpp"
#include "model/gfn2/aes2.hpp"
#include "model/gfn2/basis.hpp"
#include "model/gfn2/coordination.hpp"
#include "model/gfn2/eigensolver.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/es3.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/integrals.hpp"
#include "model/gfn2/mulliken.hpp"
#include "model/gfn2/repulsion.hpp"
#include "model/gfn2/scc_mixer.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "solver/iteration_control.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::xtb::detail {
namespace {

using namespace generativeqc::xtb::detail::gfn2;
namespace d4_shared = ::generativeqc::dft::dispersion;
namespace d4_data = ::generativeqc::dft::dispersion::data;
namespace d4_math = ::generativeqc::dft::dispersion::math;
using generativeqc::core::LatticeTranslation;
using generativeqc::core::PeriodicCell;
using generativeqc::core::ReciprocalVector;
using generativeqc::core::WignerSeitzImage;

constexpr std::size_t kHostAlignment = 64u;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrtPi = 1.772453850905516027298167483341145183;

// Canonical half-sphere reciprocal vector (G and -G contribute identically to
// every even reciprocal Ewald sum, so keeping Miller index > 0 with doubled
// weight halves reciprocal work identically).
struct HalfReciprocal {
  std::array<double, 3> vector;
  double norm_squared;
  double weight;
};

std::vector<HalfReciprocal> build_half_reciprocals(const std::vector<ReciprocalVector>& rtrans,
                                                   double rec_prefactor, double inv_4alpha2) {
  std::vector<HalfReciprocal> half;
  half.reserve(rtrans.size() / 2u + 1u);
  for (const auto& r : rtrans) {
    const auto [h, k, l] = r.index;
    if (h > 0 || (h == 0 && (k > 0 || (k == 0 && l > 0)))) {
      const double g2 = r.norm_squared;
      const double w = 2.0 * rec_prefactor * std::exp(-g2 * inv_4alpha2) / g2;
      half.push_back({r.vector, g2, w});
    }
  }
  return half;
}
constexpr double kCnCutoffBohr = 25.0;
constexpr double kRepulsionCutoffBohr = 25.0;
constexpr double kD4CnCutoffBohr = 30.0;
constexpr double kD4TwoBodyCutoffBohr = 50.0;
constexpr double kD4AtmCutoffBohr = 25.0;
constexpr double kD4CutoffSwitchWidthBohr = 0.05;
constexpr double kMinimumDistanceSquared = 1.0e-12;
constexpr double kEwaldZeroDistanceEps = 1.4901161193847656e-8;  // sqrt(DBL_EPSILON)
constexpr double kEwaldEs2Tolerance = 1.0e-15;
constexpr double kEwaldAes2Tolerance = 1.0e-12;
constexpr double kAes2DampingCutoffBohr = 100.0;

void* host_aligned_allocate(std::size_t alignment, std::size_t size) {
#if defined(_WIN32)
  return _aligned_malloc(size, alignment);
#elif defined(__APPLE__)
  void* ptr = nullptr;
  return ::posix_memalign(&ptr, alignment, size) == 0 ? ptr : nullptr;
#else
  return std::aligned_alloc(alignment, size);
#endif
}

void host_aligned_free(void* ptr) {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

class AlignedBuffer {
 public:
  AlignedBuffer() noexcept = default;
  ~AlignedBuffer() { host_aligned_free(data_); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0u)) {}

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      host_aligned_free(data_);
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0u);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::size_t requested) noexcept {
    if (data_ != nullptr ||
        requested > std::numeric_limits<std::size_t>::max() - (kHostAlignment - 1u)) {
      return false;
    }
    const std::size_t useful = std::max<std::size_t>(requested, 1u);
    size_ = (useful + kHostAlignment - 1u) & ~(kHostAlignment - 1u);
    data_ = host_aligned_allocate(kHostAlignment, size_);
    if (data_ == nullptr) {
      size_ = 0u;
      return false;
    }
    std::memset(data_, 0, size_);
    return true;
  }

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void* data_ = nullptr;
  std::size_t size_ = 0u;
};

generativeqc_xtb_status_t allocate_buffer(AlignedBuffer& buffer, std::size_t bytes,
                                          const char* purpose, std::string& error) {
  if (buffer.allocate(bytes)) {
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
  error = std::string("failed to allocate periodic CPU GFN2 ") + purpose;
  return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
}

bool all_finite(const std::vector<double>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

/// Compact C^2 quintic outer switch equal to 1 for r <= cutoff - width and 0 for r >= cutoff.
double smooth_outer_cutoff(double r, double cutoff, double width) noexcept {
  if (width <= 0.0) {
    return r <= cutoff ? 1.0 : 0.0;
  }
  const double inner = cutoff - width;
  if (r <= inner) return 1.0;
  if (r >= cutoff) return 0.0;
  const double x = (r - inner) / width;
  const double x2 = x * x;
  const double x3 = x2 * x;
  return std::max(0.0, 1.0 - x3 * (10.0 - 15.0 * x + 6.0 * x2));
}

double smooth_outer_cutoff_derivative(double r, double cutoff, double width) noexcept {
  const double inner = cutoff - width;
  if (r <= inner || r >= cutoff || !(width > 0.0)) return 0.0;
  const double x = (r - inner) / width;
  const double omx = 1.0 - x;
  return (-30.0 * x * x * omx * omx) / width;
}

// ---------------------------------------------------------------------------
// Ewald parameter and cutoff selection (following tblite's ewald.f90).
// ---------------------------------------------------------------------------

double ewald_dir_term(double dist, double alpha, bool multipole) noexcept {
  const double arg = alpha * dist;
  if (!multipole) {
    return std::erfc(arg) / dist;
  }
  const double inv_r3 = 1.0 / (dist * dist * dist);
  return (2.0 / kSqrtPi * arg * std::exp(-arg * arg) + std::erfc(arg)) * inv_r3;
}

double ewald_rec_term(double dist, double alpha, double volume, bool multipole) noexcept {
  const double g2 = dist * dist;
  const double exp_factor = std::exp(-0.25 * g2 / (alpha * alpha));
  if (!multipole) {
    return 4.0 * kPi * exp_factor / (volume * g2);
  }
  return 4.0 * kPi * exp_factor / volume;
}

double ewald_rec_dir_diff(double alpha, double rlen, double dlen, double volume,
                          bool multipole) noexcept {
  const double rec_diff = ewald_rec_term(4.0 * rlen, alpha, volume, multipole) -
                          ewald_rec_term(5.0 * rlen, alpha, volume, multipole);
  const double dir_diff =
      ewald_dir_term(2.0 * dlen, alpha, multipole) - ewald_dir_term(3.0 * dlen, alpha, multipole);
  return rec_diff - dir_diff;
}

double select_ewald_alpha(const PeriodicCell& cell, bool multipole) noexcept {
  const auto& dnorms = cell.direct_norms();
  const auto& rnorms = cell.reciprocal_norms();
  const double dlen = std::min({dnorms[0], dnorms[1], dnorms[2]});
  const double rlen = std::min({rnorms[0], rnorms[1], rnorms[2]});
  const double vol = cell.volume();
  constexpr double kTol = kEwaldZeroDistanceEps;

  double alpha = kTol;
  double diff = ewald_rec_dir_diff(alpha, rlen, dlen, vol, multipole);
  while (diff < -kTol && alpha < 1.0e6) {
    alpha *= 2.0;
    diff = ewald_rec_dir_diff(alpha, rlen, dlen, vol, multipole);
  }
  if (alpha >= 1.0e6) {
    return 0.25;
  }

  double alpl = 0.5 * alpha;
  double alpr = alpha;
  for (int iter = 0; iter < 40; ++iter) {
    alpha = 0.5 * (alpl + alpr);
    diff = ewald_rec_dir_diff(alpha, rlen, dlen, vol, multipole);
    if (std::abs(diff) <= kTol) {
      break;
    }
    if (diff < 0.0) {
      alpl = alpha;
    } else {
      alpr = alpha;
    }
  }
  return std::clamp(alpha, 1.0e-3, 5.0);
}

template <typename TermFn>
double search_ewald_cutoff(TermFn&& term, double conv) noexcept {
  double x = kEwaldZeroDistanceEps;
  double y = term(x);
  while (y > conv && x < 1.0e5) {
    x *= 2.0;
    y = term(x);
  }
  double xl = 0.5 * x;
  double yl = term(xl);
  double xr = x;
  double yr = y;
  for (int iter = 0; iter < 40; ++iter) {
    if (yl - yr <= conv) {
      break;
    }
    x = 0.5 * (xl + xr);
    y = term(x);
    if (y >= conv) {
      xl = x;
      yl = y;
    } else {
      xr = x;
      yr = y;
    }
  }
  return xr;
}

// ---------------------------------------------------------------------------
// Per-system periodic topology key and warm-checkpoint owner.
// ---------------------------------------------------------------------------

struct PeriodicSystemKey {
  std::vector<std::int32_t> atomic_numbers;
  int charge = 0;
  std::int32_t unpaired_electrons = 0;
  std::int32_t maximum_iterations = 250;
  double charge_tolerance = 1.0e-6;
  double energy_tolerance = 1.0e-8;
  double electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  std::int32_t scc_mixer_history = 8;
  double scc_mixer_damping = 0.4;

  friend bool operator==(const PeriodicSystemKey& lhs, const PeriodicSystemKey& rhs) = default;
};

struct PeriodicWarmCheckpoint {
  bool valid = false;
  bool cleared = false;
  bool prior_failed = false;
  bool invalidated = false;
  std::array<double, 9> lattice{};
  std::vector<double> qsh;
  std::vector<double> qat;
  std::vector<double> dipole;
  std::vector<double> quadrupole;
};

/** Persistent single-system periodic GFN2 CPU execution state. */
struct PeriodicSystemExecution {
  PeriodicSystemKey key;
  MullikenKernelTable mulliken_kernels;
  common::IntegralKernelTable integral_kernels;

  std::array<std::int64_t, 2> atom_offsets{0, 0};
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;

  BasisPlan basis;
  IntegralPlan integrals;
  CoordinationPlan coordination;
  RepulsionPlan repulsion;
  H0Plan h0;
  WavefunctionLayout wavefunction_layout;
  ES2Plan es2;
  ES3Plan es3;
  AES2Plan aes2;
  MullikenPlan mulliken;
  EigensolverPlan eigensolver;
  SccMixerPlan mixer;

  // Persistent aligned workspaces for reused GFN2 primitives.
  AlignedBuffer integral_workspace;
  AlignedBuffer wavefunction_storage;
  AlignedBuffer overlap_cache_storage;
  AlignedBuffer eigensolver_workspace_storage;
  AlignedBuffer mixer_state_storage;
  AlignedBuffer mixer_workspace_storage;
  AlignedBuffer staged_mixer_state_storage;

  WavefunctionView wavefunction;
  EigensolverOverlapCache overlap_cache;
  EigensolverWorkspace eigensolver_workspace;
  SccMixerState mixer_state;
  SccMixerState staged_mixer_state;
  SccMixerWorkspace mixer_workspace;

  // Geometry-refreshed periodic matrices & caches (rebuilt per geometry/cell).
  std::uint64_t geometry_generation = 0u;
  PeriodicCell cell;
  std::vector<double> positions;
  std::vector<double> coordination_numbers;
  std::vector<double> overlap;
  std::vector<double> dipole_integrals;
  std::vector<double> quadrupole_integrals;
  std::vector<double> core_hamiltonian;
  std::vector<double> es2_matrix;

  // Dense periodic AES2 interaction tensors:
  //   amat_sd[i*N + j][3] : charge-dipole vector M_ij^sd (antisymmetric in i,j)
  //   amat_dd[i*N + j][9] : dipole-dipole 3x3 matrix M_ij^dd (symmetric)
  //   amat_sq[i*N + j][6] : packed charge-quadrupole [xx,2xy,yy,2xz,2yz,zz] (symmetric)
  std::vector<double> amat_sd;
  std::vector<double> amat_dd;
  std::vector<double> amat_sq;

  // Periodic D4 geometry caches (CN_d4, pre-summed pair damping D_pbc[i, j], and ATM energy).
  std::vector<double> d4_cn;
  std::vector<double> d4_pair_damping;
  std::vector<double> d4_weights;
  std::vector<double> d4_weight_cn_derivs;
  std::vector<double> d4_weight_q_derivs;
  double repulsion_energy = 0.0;
  double d4_atm_energy = 0.0;
  std::uint64_t d4_atm_deriv_generation = 0u;
  bool d4_atm_deriv_has_forces = false;
  bool d4_atm_deriv_has_stress = false;
  std::vector<double> d4_atm_grad;
  std::array<double, 9> d4_atm_virial{};
  std::vector<double> d4_atm_dE_dd4cn;
  double ewald_alpha_es2 = 0.0;
  double ewald_alpha_aes2 = 0.0;

  // SCC scratch buffers.
  std::vector<double> hamiltonian;
  std::vector<double> mulliken_scratch;
  std::vector<double> vat_scratch;
  std::vector<double> vsh_scratch;
  std::vector<double> es3_vsh_scratch;
  std::vector<double> dipole_potential_scratch;
  std::vector<double> quadrupole_potential_scratch;
  std::vector<double> raw_qsh;
  std::vector<double> raw_qat;
  std::vector<double> raw_dipole;
  std::vector<double> raw_quadrupole;

  // Thermodynamics single-system views (2 spin channels for chemical potentials).
  generativeqc_xtb_status_t thermo_status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  std::array<double, 2> thermo_mu{0.0, 0.0};
  double thermo_entropy = 0.0;
  double thermo_band = 0.0;
  double thermo_free = 0.0;

  PeriodicWarmCheckpoint warm_checkpoint;

  PeriodicSystemExecution(const PeriodicSystemKey& system_key, const MullikenKernelTable& kernels,
                          const common::IntegralKernelTable& int_kernels)
      : key(system_key), mulliken_kernels(kernels), integral_kernels(int_kernels) {}

  void clear_warm_checkpoint() noexcept {
    warm_checkpoint.valid = false;
    warm_checkpoint.cleared = true;
    warm_checkpoint.prior_failed = false;
    warm_checkpoint.invalidated = false;
    warm_checkpoint.qsh.clear();
    warm_checkpoint.qat.clear();
    warm_checkpoint.dipole.clear();
    warm_checkpoint.quadrupole.clear();
  }

  void invalidate_warm_checkpoint_after_failure() noexcept {
    warm_checkpoint.valid = false;
    warm_checkpoint.cleared = false;
    warm_checkpoint.prior_failed = true;
    warm_checkpoint.invalidated = false;
    warm_checkpoint.qsh.clear();
    warm_checkpoint.qat.clear();
    warm_checkpoint.dipole.clear();
    warm_checkpoint.quadrupole.clear();
  }

  [[nodiscard]] bool warm_checkpoint_matches(const std::array<double, 9>& lattice) const noexcept {
    return warm_checkpoint.valid && warm_checkpoint.lattice == lattice &&
           warm_checkpoint.qsh.size() ==
               static_cast<std::size_t>(wavefunction_layout.qsh.element_count) &&
           warm_checkpoint.qat.size() ==
               static_cast<std::size_t>(wavefunction_layout.qat.element_count) &&
           warm_checkpoint.dipole.size() ==
               static_cast<std::size_t>(wavefunction_layout.dipole.element_count) &&
           warm_checkpoint.quadrupole.size() ==
               static_cast<std::size_t>(wavefunction_layout.quadrupole.element_count) &&
           all_finite(warm_checkpoint.qsh) && all_finite(warm_checkpoint.qat) &&
           all_finite(warm_checkpoint.dipole) && all_finite(warm_checkpoint.quadrupole);
  }

  void save_warm_checkpoint(const std::array<double, 9>& lattice) {
    warm_checkpoint.lattice = lattice;
    warm_checkpoint.qsh.assign(wavefunction.qsh,
                               wavefunction.qsh + wavefunction_layout.qsh.element_count);
    warm_checkpoint.qat.assign(wavefunction.qat,
                               wavefunction.qat + wavefunction_layout.qat.element_count);
    warm_checkpoint.dipole.assign(wavefunction.dipole,
                                  wavefunction.dipole + wavefunction_layout.dipole.element_count);
    warm_checkpoint.quadrupole.assign(
        wavefunction.quadrupole,
        wavefunction.quadrupole + wavefunction_layout.quadrupole.element_count);
    warm_checkpoint.valid = true;
    warm_checkpoint.cleared = false;
    warm_checkpoint.prior_failed = false;
    warm_checkpoint.invalidated = false;
    if (!warm_checkpoint_matches(lattice)) {
      warm_checkpoint.valid = false;
      warm_checkpoint.qsh.clear();
      warm_checkpoint.qat.clear();
      warm_checkpoint.dipole.clear();
      warm_checkpoint.quadrupole.clear();
    }
  }

  generativeqc_xtb_status_t build(std::string& error);
  generativeqc_xtb_status_t refresh_periodic_geometry(const CpuLinearAlgebraBackend& backend,
                                                      double alpha_es2_override,
                                                      double alpha_aes2_override, bool use_warm_scc,
                                                      bool need_forces, bool need_stress,
                                                      std::string& error);
  generativeqc_xtb_status_t reset_fresh_scc_state(std::string& error);
  generativeqc_xtb_status_t run_scc(const CpuLinearAlgebraBackend& backend,
                                    Gfn2PeriodicSystemResult& output, std::string& error);
  generativeqc_xtb_status_t infer(const CpuLinearAlgebraBackend& backend,
                                  const Gfn2PeriodicSystemRequest& sys_req,
                                  const Gfn2PeriodicBatchRequest& batch_req, bool workspace_reused,
                                  bool had_prior_topology, Gfn2PeriodicSystemResult& output,
                                  std::string& error);

 private:
  generativeqc_xtb_status_t evaluate_periodic_cn_and_repulsion(std::string& error);
  generativeqc_xtb_status_t evaluate_periodic_one_electron(std::string& error);
  generativeqc_xtb_status_t evaluate_periodic_es2_matrix(double alpha_override, std::string& error);
  generativeqc_xtb_status_t evaluate_periodic_aes2_matrices(double alpha_override,
                                                            std::string& error);
  generativeqc_xtb_status_t evaluate_periodic_d4_geometry_and_atm(bool need_forces,
                                                                  bool need_stress,
                                                                  std::string& error);
  generativeqc_xtb_status_t evaluate_d4_two_body_scc(const double* atomic_charges, double& energy,
                                                     double* atomic_potentials, std::string& error);
  generativeqc_xtb_status_t evaluate_stationary_potentials(std::string& error);
  generativeqc_xtb_status_t evaluate_periodic_derivatives(bool need_forces, bool need_stress,
                                                          std::vector<double>& forces,
                                                          std::array<double, 9>& stress,
                                                          std::string& error);
};

generativeqc_xtb_status_t PeriodicSystemExecution::build(std::string& error) {
  const std::int64_t atoms = static_cast<std::int64_t>(key.atomic_numbers.size());
  if (atoms <= 0) {
    error = "periodic CPU GFN2 system has no atoms";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  atom_offsets[1] = atoms;
  molecular_charges = {static_cast<double>(key.charge)};
  unpaired_electrons = {key.unpaired_electrons};
  spin_channels = {1};

  generativeqc_xtb_status_t status =
      make_basis_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), basis, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_integral_plan(basis, integrals, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_coordination_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(),
                                  coordination, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_repulsion_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), repulsion,
                               error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_h0_plan(basis, integrals, key.atomic_numbers.data(), h0, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_wavefunction_layout(basis, key.atomic_numbers.data(), molecular_charges.data(),
                                    unpaired_electrons.data(), spin_channels.data(),
                                    wavefunction_layout, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_es3_plan(basis, key.atomic_numbers.data(), es3, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_aes2_plan(basis, key.atomic_numbers.data(), aes2, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status =
      make_mulliken_plan(basis, integrals, wavefunction_layout, mulliken_kernels, mulliken, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_eigensolver_plan(wavefunction_layout, eigensolver, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_scc_mixer_plan(wavefunction_layout, key.scc_mixer_history, key.scc_mixer_damping,
                               key.charge_tolerance, key.charge_tolerance, mixer, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  const auto atom_count = static_cast<std::size_t>(atoms);
  const auto shells = static_cast<std::size_t>(basis.total_shells);
  const auto matrix = static_cast<std::size_t>(integrals.total_matrix_elements);

  positions.resize(3u * atom_count);
  coordination_numbers.resize(atom_count);
  overlap.resize(matrix);
  dipole_integrals.resize(3u * matrix);
  quadrupole_integrals.resize(6u * matrix);
  core_hamiltonian.resize(matrix);
  es2_matrix.resize(static_cast<std::size_t>(es2.total_matrix_elements()));

  amat_sd.resize(atom_count * atom_count * 3u);
  amat_dd.resize(atom_count * atom_count * 9u);
  amat_sq.resize(atom_count * atom_count * 6u);

  d4_cn.resize(atom_count);
  d4_pair_damping.resize(atom_count * atom_count);
  d4_weights.resize(atom_count * static_cast<std::size_t>(d4_shared::kD4MaximumReferences));
  d4_weight_cn_derivs.resize(d4_weights.size());
  d4_weight_q_derivs.resize(d4_weights.size());

  hamiltonian.resize(matrix);
  const std::size_t mulliken_scratch_elems = static_cast<std::size_t>(
      std::max(mulliken.population_scratch_elements(), mulliken.hamiltonian_scratch_elements()));
  mulliken_scratch.resize(mulliken_scratch_elems);
  vat_scratch.resize(atom_count);
  vsh_scratch.resize(shells);
  es3_vsh_scratch.resize(shells);
  dipole_potential_scratch.resize(3u * atom_count);
  quadrupole_potential_scratch.resize(6u * atom_count);
  raw_qsh.resize(shells);
  raw_qat.resize(atom_count);
  raw_dipole.resize(3u * atom_count);
  raw_quadrupole.resize(6u * atom_count);

  status = allocate_buffer(integral_workspace, integrals.workspace_size_bytes, "integral workspace",
                           error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(wavefunction_storage, wavefunction_layout.workspace_size_bytes,
                           "wavefunction state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(overlap_cache_storage, eigensolver.overlap_cache_size_bytes(),
                           "overlap cache", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(eigensolver_workspace_storage, eigensolver.workspace_size_bytes(),
                           "eigensolver workspace", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(mixer_state_storage, mixer.state_size_bytes(), "SCC mixer state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(staged_mixer_state_storage, mixer.state_size_bytes(),
                           "staged SCC mixer state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate_buffer(mixer_workspace_storage, mixer.workspace_size_bytes(),
                           "SCC mixer workspace", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = bind_wavefunction_view(wavefunction_layout, wavefunction_storage.data(),
                                  wavefunction_storage.size(), wavefunction, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_eigensolver_overlap_cache(eigensolver, overlap_cache_storage.data(),
                                          overlap_cache_storage.size(), overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_eigensolver_workspace(eigensolver, eigensolver_workspace_storage.data(),
                                      eigensolver_workspace_storage.size(), eigensolver_workspace,
                                      error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_mixer_state(mixer, mixer_state_storage.data(), mixer_state_storage.size(),
                                mixer_state, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_mixer_state(mixer, staged_mixer_state_storage.data(),
                                staged_mixer_state_storage.size(), staged_mixer_state, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_mixer_workspace(mixer, mixer_workspace_storage.data(),
                                    mixer_workspace_storage.size(), mixer_workspace, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  error.clear();
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_cn_and_repulsion(
    std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  std::fill(coordination_numbers.begin(), coordination_numbers.end(), 0.0);
  repulsion_energy = 0.0;

  const double max_cutoff = std::max(kCnCutoffBohr, kRepulsionCutoffBohr);
  std::array<std::int32_t, 3> bounds{};
  if (!cell.direct_search_bounds(max_cutoff, 0.5, bounds, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  constexpr double cn_cut_sq = kCnCutoffBohr * kCnCutoffBohr;
  constexpr double rep_cut_sq = kRepulsionCutoffBohr * kRepulsionCutoffBohr;

  for (std::size_t i = 0; i < nat; ++i) {
    const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                   positions[3u * i + 2u]};
    for (std::size_t j = 0; j <= i; ++j) {
      const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                     positions[3u * j + 2u]};
      const bool same_atom = (i == j);
      const std::array<double, 3> base_frac =
          same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                    : cell.minimum_image_fractional_difference(ri, rj);
      const std::array<double, 3> base_vec = cell.fractional_to_cartesian(base_frac);
      const double cn_radius = coordination.covalent_radius[i] + coordination.covalent_radius[j];
      const bool light_pair =
          (repulsion.light_element[i] != 0u && repulsion.light_element[j] != 0u);
      const double pair_alpha = repulsion.sqrt_alpha[i] * repulsion.sqrt_alpha[j];
      const double pair_charge = repulsion.effective_charge[i] * repulsion.effective_charge[j];

      for (std::int32_t nx = -bounds[0]; nx <= bounds[0]; ++nx) {
        for (std::int32_t ny = -bounds[1]; ny <= bounds[1]; ++ny) {
          for (std::int32_t nz = -bounds[2]; nz <= bounds[2]; ++nz) {
            if (same_atom && nx == 0 && ny == 0 && nz == 0) {
              continue;
            }
            const std::array<double, 3> shift_vec = cell.fractional_to_cartesian(
                {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
            const double dx = base_vec[0] + shift_vec[0];
            const double dy = base_vec[1] + shift_vec[1];
            const double dz = base_vec[2] + shift_vec[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < kMinimumDistanceSquared) {
              error = "periodic GFN2 geometry contains coincident or near-coincident atomic images";
              return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
            }
            if (r2 > cn_cut_sq && r2 > rep_cut_sq) {
              continue;
            }
            const double dist = std::sqrt(r2);
            if (r2 <= cn_cut_sq) {
              generated::Gfn2CoordinationPairResult cn_pair{};
              if (!generated::evaluate_gfn2_coordination_pair(dist, cn_radius, cn_pair)) {
                error = "periodic GFN2 coordination pair evaluation failed";
                return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
              }
              if (same_atom) {
                coordination_numbers[i] += cn_pair.value;
              } else {
                coordination_numbers[i] += cn_pair.value;
                coordination_numbers[j] += cn_pair.value;
              }
            }
            if (r2 <= rep_cut_sq) {
              generated::Gfn2RepulsionPairResult rep_pair{};
              if (!generated::evaluate_gfn2_repulsion_pair(dist, pair_alpha, pair_charge,
                                                           light_pair, rep_pair)) {
                error = "periodic GFN2 repulsion pair evaluation failed";
                return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
              }
              // Same-atom images appear in both +T and -T, so weight by 0.5.
              const double weight = same_atom ? 0.5 : 1.0;
              repulsion_energy += weight * rep_pair.energy;
            }
          }
        }
      }
    }
  }
  if (!std::isfinite(repulsion_energy) || !all_finite(coordination_numbers)) {
    error = "periodic GFN2 coordination or repulsion evaluation overflowed";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_one_electron(
    std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const std::size_t norb = static_cast<std::size_t>(basis.total_orbitals);
  const std::size_t nsh = static_cast<std::size_t>(basis.total_shells);
  const std::size_t mat_elems = static_cast<std::size_t>(integrals.total_matrix_elements);

  std::fill(overlap.begin(), overlap.end(), 0.0);
  std::fill(dipole_integrals.begin(), dipole_integrals.end(), 0.0);
  std::fill(quadrupole_integrals.begin(), quadrupole_integrals.end(), 0.0);
  std::fill(core_hamiltonian.begin(), core_hamiltonian.end(), 0.0);

  // Derive exact maximum shell-pair distance from minimum primitive exponent:
  // primitive pairs with ai*aj*R^2/(ai+aj) > cutoff are skipped identically in
  // compute_shell_pair, and ai*aj/(ai+aj) >= alpha_min / 2.
  double min_alpha = std::numeric_limits<double>::infinity();
  for (double alpha : basis.primitive_exponents) {
    if (alpha < min_alpha) min_alpha = alpha;
  }
  if (!(min_alpha > 0.0) || !std::isfinite(min_alpha)) {
    error = "periodic GFN2 basis has invalid primitive exponents";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  const double max_int_cutoff = std::sqrt(2.0 * integrals.integral_cutoff / min_alpha);
  const double max_int_cut_sq = max_int_cutoff * max_int_cutoff;
  std::array<std::int32_t, 3> bounds{};
  if (!cell.direct_search_bounds(max_int_cutoff, 0.5, bounds, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  auto& scratch = *static_cast<common::IntegralWorkspace*>(integral_workspace.data());

  for (std::size_t bra_atom = 0; bra_atom < nat; ++bra_atom) {
    const std::array<double, 3> r_bra{positions[3u * bra_atom], positions[3u * bra_atom + 1u],
                                      positions[3u * bra_atom + 2u]};
    const std::int64_t bra_shell_begin = basis.atom_shell_offsets[bra_atom];
    const std::int64_t bra_shell_end = basis.atom_shell_offsets[bra_atom + 1u];

    for (std::size_t ket_atom = 0; ket_atom < nat; ++ket_atom) {
      const std::array<double, 3> r_ket{positions[3u * ket_atom], positions[3u * ket_atom + 1u],
                                        positions[3u * ket_atom + 2u]};
      const std::int64_t ket_shell_begin = basis.atom_shell_offsets[ket_atom];
      const std::int64_t ket_shell_end = basis.atom_shell_offsets[ket_atom + 1u];
      const bool same_atom = (bra_atom == ket_atom);
      // compute_shell_pair expects vector = R_ket_image - R_bra (ket-origin convention).
      const std::array<double, 3> base_frac =
          same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                    : cell.minimum_image_fractional_difference(r_ket, r_bra);
      const std::array<double, 3> base_vec = cell.fractional_to_cartesian(base_frac);

      for (std::int32_t nx = -bounds[0]; nx <= bounds[0]; ++nx) {
        for (std::int32_t ny = -bounds[1]; ny <= bounds[1]; ++ny) {
          for (std::int32_t nz = -bounds[2]; nz <= bounds[2]; ++nz) {
            const bool is_onsite = same_atom && nx == 0 && ny == 0 && nz == 0;
            const std::array<double, 3> shift_vec = cell.fractional_to_cartesian(
                {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
            const double vec[3]{base_vec[0] + shift_vec[0], base_vec[1] + shift_vec[1],
                                base_vec[2] + shift_vec[2]};
            const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if (!is_onsite && r2 < kMinimumDistanceSquared) {
              error = "periodic GFN2 one-electron geometry contains coincident images";
              return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
            }
            if (r2 > max_int_cut_sq) {
              continue;
            }
            const double distance = is_onsite ? 0.0 : std::sqrt(r2);

            for (std::int64_t bra_shell = bra_shell_begin; bra_shell < bra_shell_end; ++bra_shell) {
              const std::size_t bs = static_cast<std::size_t>(bra_shell);
              const std::size_t bra_count =
                  2u * static_cast<std::size_t>(basis.angular_momenta[bs]) + 1u;
              const std::size_t bra_orb = static_cast<std::size_t>(basis.shell_orbital_offsets[bs]);

              for (std::int64_t ket_shell = ket_shell_begin; ket_shell < ket_shell_end;
                   ++ket_shell) {
                const std::size_t ks = static_cast<std::size_t>(ket_shell);
                const std::size_t ket_count =
                    2u * static_cast<std::size_t>(basis.angular_momenta[ks]) + 1u;
                const std::size_t ket_orb =
                    static_cast<std::size_t>(basis.shell_orbital_offsets[ks]);
                const std::size_t block_size = bra_count * ket_count;

                common::evaluate_shell_pair_sdq_cpu(basis, bs, ks, vec, integrals.integral_cutoff,
                                                    scratch);

                // Evaluate per-image H0 scaling factor (depends on image distance!).
                generated::Gfn2H0PairInput h0_in{};
                h0_in.first_shell_level = h0.shell_levels[bs];
                h0_in.second_shell_level = h0.shell_levels[ks];
                h0_in.first_cn_scale = h0.shell_coordination_scale[bs];
                h0_in.second_cn_scale = h0.shell_coordination_scale[ks];
                h0_in.first_cn = coordination_numbers[bra_atom];
                h0_in.second_cn = coordination_numbers[ket_atom];
                double h0_factor = 0.0;
                bool h0_ok = false;
                if (is_onsite) {
                  h0_ok = generated::evaluate_gfn2_h0_onsite_factor(h0_in, h0_factor);
                } else {
                  h0_in.first_radius = h0.atomic_radii[bra_atom];
                  h0_in.second_radius = h0.atomic_radii[ket_atom];
                  h0_in.first_polynomial = h0.shell_polynomial[bs];
                  h0_in.second_polynomial = h0.shell_polynomial[ks];
                  h0_in.pair_scale = h0.shell_pair_scale[bs * nsh + ks];
                  h0_in.distance = distance;
                  h0_ok = generated::evaluate_gfn2_h0_offsite_factor(h0_in, h0_factor);
                }
                if (!h0_ok || !std::isfinite(h0_factor)) {
                  error = "periodic GFN2 H0 factor arithmetic failed";
                  return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
                }

                for (std::size_t ba = 0; ba < bra_count; ++ba) {
                  for (std::size_t ka = 0; ka < ket_count; ++ka) {
                    const std::size_t block_idx = ba * ket_count + ka;
                    const std::size_t mat_idx = (bra_orb + ba) * norb + (ket_orb + ka);
                    const double s_val = scratch.spherical[block_idx];
                    overlap[mat_idx] += s_val;
                    core_hamiltonian[mat_idx] += s_val * h0_factor;
                    for (std::size_t c = 0; c < 3u; ++c) {
                      dipole_integrals[c * mat_elems + mat_idx] +=
                          scratch.spherical_multipole[c * block_size + block_idx];
                    }
                    for (std::size_t c = 0; c < 6u; ++c) {
                      quadrupole_integrals[c * mat_elems + mat_idx] +=
                          scratch.spherical_multipole[(c + 3u) * block_size + block_idx];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Enforce exact floating-point symmetry of S and H0 (eliminate 1-ULP order drift).
  for (std::size_t r = 0; r < norb; ++r) {
    for (std::size_t c = r + 1u; c < norb; ++c) {
      const std::size_t ij = r * norb + c;
      const std::size_t ji = c * norb + r;
      const double s_sym = 0.5 * (overlap[ij] + overlap[ji]);
      const double h_sym = 0.5 * (core_hamiltonian[ij] + core_hamiltonian[ji]);
      overlap[ij] = s_sym;
      overlap[ji] = s_sym;
      core_hamiltonian[ij] = h_sym;
      core_hamiltonian[ji] = h_sym;
    }
  }

  if (!all_finite(overlap) || !all_finite(core_hamiltonian) || !all_finite(dipole_integrals) ||
      !all_finite(quadrupole_integrals)) {
    error = "periodic GFN2 one-electron matrices contain NaN or infinity";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_es2_matrix(
    double alpha_override, std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const std::size_t nsh = static_cast<std::size_t>(basis.total_shells);
  std::fill(es2_matrix.begin(), es2_matrix.end(), 0.0);

  const double alpha = (alpha_override > 0.0 && std::isfinite(alpha_override))
                           ? alpha_override
                           : select_ewald_alpha(cell, /*multipole=*/false);
  ewald_alpha_es2 = alpha;

  const double vol = cell.volume();
  const auto& dnorms = cell.direct_norms();
  const double cell_half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const double dir_cut = search_ewald_cutoff(
      [alpha](double d) { return ewald_dir_term(d, alpha, false); }, kEwaldEs2Tolerance);
  const double rec_cut = search_ewald_cutoff(
      [alpha, vol](double g) { return ewald_rec_term(g, alpha, vol, false); }, kEwaldEs2Tolerance);

  std::vector<LatticeTranslation> dtrans;
  std::vector<ReciprocalVector> rtrans;
  if (!cell.enumerate_lattice_translations(dir_cut + cell_half_diag, core::kDefaultMaxLatticeImages,
                                           /*include_zero=*/true, dtrans, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (!cell.enumerate_reciprocal_vectors(rec_cut, core::kDefaultMaxLatticeImages, rtrans, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  // Precompute half-sphere reciprocal weights and factor cos(G.(ri - rj)) =
  // cos(G.ri)cos(G.rj) + sin(G.ri)sin(G.rj) into O(nat * ng) trig tables +
  // one BLAS3 GEMM instead of O(nat^2 * ng) pairwise scalar cosines.
  const double rec_prefactor = 4.0 * kPi / vol;
  const double inv_4alpha2 = 0.25 / (alpha * alpha);
  const std::vector<HalfReciprocal> half_g =
      build_half_reciprocals(rtrans, rec_prefactor, inv_4alpha2);
  const std::size_t ng = half_g.size();
  std::vector<double> rec_matrix(nat * nat, 0.0);
  if (nat > 0u && ng > 0u) {
    const std::size_t cols = 2u * ng;
    std::vector<double> cs(nat * cols);
    std::vector<double> sqrt_w(ng);
    for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
      sqrt_w[g_idx] = std::sqrt(half_g[g_idx].weight);
    }
    for (std::size_t i = 0; i < nat; ++i) {
      const double rx = positions[3u * i];
      const double ry = positions[3u * i + 1u];
      const double rz = positions[3u * i + 2u];
      double* row = cs.data() + i * cols;
      for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
        const auto& g = half_g[g_idx].vector;
        const double gr = g[0] * rx + g[1] * ry + g[2] * rz;
        const double sw = sqrt_w[g_idx];
        row[2u * g_idx + 0u] = sw * std::cos(gr);
        row[2u * g_idx + 1u] = sw * std::sin(gr);
      }
    }
    tensor::cpu_gemm('N', 'T', nat, nat, cols, cs.data(), cs.data(), rec_matrix.data(), 1.0, 0.0);
  }

  // Same-atom direct-space Ewald sum (ewald_vec = 0) is identical for all atoms.
  double dtmp_self = 0.0;
  for (const auto& t : dtrans) {
    const double r = std::sqrt(t.norm_squared);
    if (r < kEwaldZeroDistanceEps || r > dir_cut) {
      continue;
    }
    dtmp_self += std::erfc(alpha * r) / r;
  }

  const double self_ewald = -2.0 * alpha / kSqrtPi;
  const double bg_ewald = -kPi / (vol * alpha * alpha);

  std::vector<WignerSeitzImage> ws_images;
  for (std::size_t i = 0; i < nat; ++i) {
    const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                   positions[3u * i + 2u]};
    const std::int64_t sh_i_begin = basis.atom_shell_offsets[i];
    const std::int64_t sh_i_end = basis.atom_shell_offsets[i + 1u];

    for (std::size_t j = 0; j <= i; ++j) {
      const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                     positions[3u * j + 2u]};
      const std::int64_t sh_j_begin = basis.atom_shell_offsets[j];
      const std::int64_t sh_j_end = basis.atom_shell_offsets[j + 1u];
      const bool same_atom = (i == j);

      // For same-atom pairs (i == j), T = 0 is the unique Wigner-Seitz image
      // (contributing the onsite Klopman-Ohno limit +gam with no short-range
      // correction from images outside the Wigner-Seitz cell).
      std::array<double, 3> ewald_vec{0.0, 0.0, 0.0};
      double dtmp = dtmp_self;
      if (!same_atom) {
        if (!cell.wigner_seitz_images(ri, rj, /*exclude_zero=*/false,
                                      core::kDefaultWignerSeitzToleranceBohr2, ws_images, error)) {
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        ewald_vec = ws_images.front().vector;
        dtmp = 0.0;
        for (const auto& t : dtrans) {
          const double vx = ewald_vec[0] + t.vector[0];
          const double vy = ewald_vec[1] + t.vector[1];
          const double vz = ewald_vec[2] + t.vector[2];
          const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
          if (r < kEwaldZeroDistanceEps || r > dir_cut) {
            continue;
          }
          dtmp += std::erfc(alpha * r) / r;
        }
      }

      const double rtmp = (same_atom ? self_ewald : 0.0) + rec_matrix[i * nat + j];
      const double ewald_ij = dtmp + rtmp + bg_ewald;

      for (std::int64_t si = sh_i_begin; si < sh_i_end; ++si) {
        const auto si_u = static_cast<std::size_t>(si);
        const double gamma_i = es2.shell_hardness()[si_u];
        for (std::int64_t sj = sh_j_begin; sj < sh_j_end; ++sj) {
          if (same_atom && sj > si) {
            continue;
          }
          const auto sj_u = static_cast<std::size_t>(sj);
          const double gamma_j = es2.shell_hardness()[sj_u];
          const double gam = 0.5 * (gamma_i + gamma_j);
          const double inv_gam2 = 1.0 / (gam * gam);

          // Wigner-Seitz averaged short-range Klopman-Ohno correction for distinct atoms:
          //   stmp(r) = 1 / sqrt(r^2 + gam^-2) - 1 / r
          // Same-atom pairs (i == j) have T = 0 as their unique Wigner-Seitz image,
          // contributing +gam directly.
          double stmp = 0.0;
          if (!same_atom) {
            for (const auto& img : ws_images) {
              const double r = std::sqrt(img.norm_squared);
              if (r >= kEwaldZeroDistanceEps) {
                const double ko = 1.0 / std::sqrt(img.norm_squared + inv_gam2);
                stmp += img.weight * (ko - 1.0 / r);
              }
            }
          }
          const double val = ewald_ij + stmp + (same_atom ? gam : 0.0);
          es2_matrix[si_u * nsh + sj_u] = val;
          es2_matrix[sj_u * nsh + si_u] = val;
        }
      }
    }
  }

  if (!all_finite(es2_matrix)) {
    error = "periodic GFN2 ES2 Ewald matrix contains NaN or infinity";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_aes2_matrices(
    double alpha_override, std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  std::fill(amat_sd.begin(), amat_sd.end(), 0.0);
  std::fill(amat_dd.begin(), amat_dd.end(), 0.0);
  std::fill(amat_sq.begin(), amat_sq.end(), 0.0);

  // CN-dependent multipole damping radii (matching aes2.cpp).
  std::vector<double> mrad(nat, 0.0);
  for (std::size_t i = 0; i < nat; ++i) {
    const double arg = parameters::gfn2::kGlobal.multipole_kexp *
                       (coordination_numbers[i] - aes2.multipole_valence_cn()[i] -
                        parameters::gfn2::kGlobal.multipole_shift);
    const double logistic =
        arg >= 0.0 ? 1.0 / (1.0 + std::exp(-arg)) : std::exp(arg) / (1.0 + std::exp(arg));
    mrad[i] = aes2.multipole_radius()[i] +
              (parameters::gfn2::kGlobal.multipole_rmax - aes2.multipole_radius()[i]) * logistic;
  }

  const double alpha = (alpha_override > 0.0 && std::isfinite(alpha_override))
                           ? alpha_override
                           : select_ewald_alpha(cell, /*multipole=*/true);
  ewald_alpha_aes2 = alpha;

  const double vol = cell.volume();
  const auto& dnorms = cell.direct_norms();
  const double cell_half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const double ewald_dir_cut = search_ewald_cutoff(
      [alpha](double d) { return ewald_dir_term(d, alpha, true); }, kEwaldAes2Tolerance);
  const double rec_cut = search_ewald_cutoff(
      [alpha, vol](double g) { return ewald_rec_term(g, alpha, vol, true); }, kEwaldAes2Tolerance);
  // Real-space multipole damping correction (fdmp3 - 1)/r^3 decays as O(r^-6).
  // Match tblite's 100 Bohr direct-space cutoff (or larger if Ewald requires).
  const double damp_dir_cut = std::max(ewald_dir_cut, kAes2DampingCutoffBohr);
  const double damp_dir_cut_sq = damp_dir_cut * damp_dir_cut;

  std::vector<LatticeTranslation> dtrans_damp;
  std::vector<ReciprocalVector> rtrans;
  if (!cell.enumerate_lattice_translations(damp_dir_cut + cell_half_diag,
                                           core::kDefaultMaxLatticeImages,
                                           /*include_zero=*/true, dtrans_damp, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (!cell.enumerate_reciprocal_vectors(rec_cut, core::kDefaultMaxLatticeImages, rtrans, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  // Precompute reciprocal AES2 multipole matrices via O(nat * ng) phase tables
  // and BLAS3 GEMMs over the canonical half-sphere. Reciprocal terms are
  // lattice-translation invariant (G.T = 2*pi*m) so they are identical across
  // Wigner-Seitz images (whose weights sum to 1.0).
  const double rec_prefactor = 4.0 * kPi / vol;
  const double inv_4alpha2 = 0.25 / (alpha * alpha);
  const std::vector<HalfReciprocal> half_g =
      build_half_reciprocals(rtrans, rec_prefactor, inv_4alpha2);
  const std::size_t ng = half_g.size();
  const std::size_t nat2 = nat * nat;
  std::array<std::vector<double>, 3> sd_rec_mats;
  std::array<std::vector<double>, 6> dd_rec_mats;
  for (auto& m : sd_rec_mats) m.assign(nat2, 0.0);
  for (auto& m : dd_rec_mats) m.assign(nat2, 0.0);
  if (nat > 0u && ng > 0u) {
    std::vector<double> c_mat(nat * ng);
    std::vector<double> s_mat(nat * ng);
    std::vector<double> cs_mat(nat * 2u * ng);
    for (std::size_t i = 0; i < nat; ++i) {
      const double rx = positions[3u * i];
      const double ry = positions[3u * i + 1u];
      const double rz = positions[3u * i + 2u];
      double* c_row = c_mat.data() + i * ng;
      double* s_row = s_mat.data() + i * ng;
      double* cs_row = cs_mat.data() + i * 2u * ng;
      for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
        const auto& g = half_g[g_idx].vector;
        const double gr = g[0] * rx + g[1] * ry + g[2] * rz;
        const double cv = std::cos(gr);
        const double sv = std::sin(gr);
        c_row[g_idx] = cv;
        s_row[g_idx] = sv;
        cs_row[2u * g_idx + 0u] = cv;
        cs_row[2u * g_idx + 1u] = sv;
      }
    }
    // Charge-dipole: sd[a](i,j) = sum_g (w_g * G_a) * (S[i,g]*C[j,g] - C[i,g]*S[j,g]).
    std::vector<double> weighted_1(nat * ng);
    for (std::size_t a = 0; a < 3u; ++a) {
      for (std::size_t i = 0; i < nat; ++i) {
        const double* s_row = s_mat.data() + i * ng;
        double* w_row = weighted_1.data() + i * ng;
        for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
          w_row[g_idx] = (half_g[g_idx].weight * half_g[g_idx].vector[a]) * s_row[g_idx];
        }
      }
      tensor::cpu_gemm('N', 'T', nat, nat, ng, weighted_1.data(), c_mat.data(),
                       sd_rec_mats[a].data(), 1.0, 0.0);
      for (std::size_t i = 0; i < nat; ++i) {
        const double* c_row = c_mat.data() + i * ng;
        double* w_row = weighted_1.data() + i * ng;
        for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
          w_row[g_idx] = (half_g[g_idx].weight * half_g[g_idx].vector[a]) * c_row[g_idx];
        }
      }
      tensor::cpu_gemm('N', 'T', nat, nat, ng, weighted_1.data(), s_mat.data(),
                       sd_rec_mats[a].data(), -1.0, 1.0);
    }
    // Dipole-dipole (6 unique symmetric components: xx, xy, xz, yy, yz, zz):
    // dd[ab](i,j) = sum_g (w_g * G_a * G_b) * (C[i,g]*C[j,g] + S[i,g]*S[j,g]).
    constexpr std::array<std::pair<std::size_t, std::size_t>, 6> kSymPairs{
        {{0u, 0u}, {0u, 1u}, {0u, 2u}, {1u, 1u}, {1u, 2u}, {2u, 2u}}};
    std::vector<double> weighted_cs(nat * 2u * ng);
    for (std::size_t comp = 0; comp < 6u; ++comp) {
      const auto [ca, cb] = kSymPairs[comp];
      for (std::size_t i = 0; i < nat; ++i) {
        const double* cs_row = cs_mat.data() + i * 2u * ng;
        double* w_row = weighted_cs.data() + i * 2u * ng;
        for (std::size_t g_idx = 0; g_idx < ng; ++g_idx) {
          const double fg =
              half_g[g_idx].weight * half_g[g_idx].vector[ca] * half_g[g_idx].vector[cb];
          w_row[2u * g_idx + 0u] = fg * cs_row[2u * g_idx + 0u];
          w_row[2u * g_idx + 1u] = fg * cs_row[2u * g_idx + 1u];
        }
      }
      tensor::cpu_gemm('N', 'T', nat, nat, 2u * ng, weighted_cs.data(), cs_mat.data(),
                       dd_rec_mats[comp].data(), 1.0, 0.0);
    }
  }

  const double alpha2 = alpha * alpha;
  const double alpha3 = alpha2 * alpha;
  const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;
  const double ewald_dir_cut_sq = (ewald_dir_cut + 2.0) * (ewald_dir_cut + 2.0);
  const double dd_self_diag = -4.0 / 3.0 * alpha3 / kSqrtPi;
  const double sq_self_diag = 4.0 / 9.0 * alpha3 / kSqrtPi;

  std::vector<WignerSeitzImage> ws_images;
  for (std::size_t i = 0; i < nat; ++i) {
    const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                   positions[3u * i + 2u]};
    for (std::size_t j = 0; j <= i; ++j) {
      const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                     positions[3u * j + 2u]};
      const bool same_atom = (i == j);
      const double rho = 0.5 * (mrad[i] + mrad[j]);

      // For distinct atoms, use Wigner-Seitz smooth averaging over minimum-image
      // representatives so the finite real-space sphere is centered symmetrically
      // around each pair. For same-atom pairs, base is strictly 0.
      if (!same_atom) {
        if (!cell.wigner_seitz_images(ri, rj, /*exclude_zero=*/false,
                                      core::kDefaultWignerSeitzToleranceBohr2, ws_images, error)) {
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
      }

      const std::size_t rec_ij = i * nat + j;
      const double dd_xx = dd_rec_mats[0][rec_ij];
      const double dd_xy = dd_rec_mats[1][rec_ij];
      const double dd_xz = dd_rec_mats[2][rec_ij];
      const double dd_yy = dd_rec_mats[3][rec_ij];
      const double dd_yz = dd_rec_mats[4][rec_ij];
      const double dd_zz = dd_rec_mats[5][rec_ij];

      std::array<double, 3> m_sd =
          same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                    : std::array<double, 3>{sd_rec_mats[0][rec_ij], sd_rec_mats[1][rec_ij],
                                            sd_rec_mats[2][rec_ij]};
      std::array<double, 9> m_dd{dd_xx, dd_xy, dd_xz, dd_xy, dd_yy, dd_yz, dd_xz, dd_yz, dd_zz};
      std::array<double, 6> m_sq{-(1.0 / 3.0) * dd_xx, -(2.0 / 3.0) * dd_xy, -(1.0 / 3.0) * dd_yy,
                                 -(2.0 / 3.0) * dd_xz, -(2.0 / 3.0) * dd_yz, -(1.0 / 3.0) * dd_zz};

      // For same-atom pairs (i == j), the displacement relative to the lattice is
      // strictly 0, so evaluate once with weight 1 (m_sd vanishes by inversion).
      const std::size_t n_ws = same_atom ? 1u : ws_images.size();
      for (std::size_t img_idx = 0; img_idx < n_ws; ++img_idx) {
        const double w = same_atom ? 1.0 : ws_images[img_idx].weight;
        const std::array<double, 3> base =
            same_atom ? std::array<double, 3>{0.0, 0.0, 0.0} : ws_images[img_idx].vector;

        std::array<double, 3> sd_loc{};
        std::array<double, 9> dd_loc{};
        std::array<double, 6> sq_loc{};

        // Direct-space multipole Ewald + cancellation-free damping sum.
        // Algebraically identical to tblite's (fdmp * g3 + e1) and (fdmp * g5 + e2),
        // rewritten as ((fdmp - 1) * g3 + ewald_erfc_3) to avoid large-r cancellation.
        for (const auto& t : dtrans_damp) {
          const double vx = base[0] + t.vector[0];
          const double vy = base[1] + t.vector[1];
          const double vz = base[2] + t.vector[2];
          const double r2 = vx * vx + vy * vy + vz * vz;
          if (r2 < kEwaldZeroDistanceEps * kEwaldZeroDistanceEps || r2 > damp_dir_cut_sq) {
            continue;
          }
          const double r = std::sqrt(r2);
          const double g1 = 1.0 / r;
          const double g2 = g1 * g1;
          const double g3 = g2 * g1;
          const double g5 = g3 * g2;

          const double rr = rho * g1;
          const double rr2 = rr * rr;
          const double rr3 = rr2 * rr;
          const double rr4 = rr2 * rr2;
          const double dm3 = -6.0 * rr3 / (1.0 + 6.0 * rr3);  // fdmp3 - 1
          const double dm5 = -6.0 * rr4 / (1.0 + 6.0 * rr4);  // fdmp5 - 1

          double ew3 = 0.0;
          double ew5 = 0.0;
          if (r2 <= ewald_dir_cut_sq) {
            const double arg = alpha * r;
            const double arg2 = arg * arg;
            const double erfc_val = std::erfc(arg);
            const double exp_term = two_alpha_over_sqrtpi * r * std::exp(-arg2);
            ew3 = (erfc_val + exp_term) * g3;
            ew5 = (erfc_val + exp_term * (1.0 + (2.0 / 3.0) * arg2)) * g5;
          }

          const double k3_tot = dm3 * g3 + ew3;
          const double k3_dd = dm5 * g3 + ew3;
          const double k5_tot = dm5 * g5 + ew5;

          if (!same_atom) {
            sd_loc[0] += vx * k3_tot;
            sd_loc[1] += vy * k3_tot;
            sd_loc[2] += vz * k3_tot;
          }

          const double vxx = vx * vx;
          const double vxy = vx * vy;
          const double vyy = vy * vy;
          const double vxz = vx * vz;
          const double vyz = vy * vz;
          const double vzz = vz * vz;

          const double three_k5 = 3.0 * k5_tot;
          dd_loc[0] += k3_dd - three_k5 * vxx;
          dd_loc[1] -= three_k5 * vxy;
          dd_loc[2] -= three_k5 * vxz;
          dd_loc[4] += k3_dd - three_k5 * vyy;
          dd_loc[5] -= three_k5 * vyz;
          dd_loc[8] += k3_dd - three_k5 * vzz;

          const double third_k3 = k3_dd / 3.0;
          sq_loc[0] += vxx * k5_tot - third_k3;
          sq_loc[1] += 2.0 * vxy * k5_tot;
          sq_loc[2] += vyy * k5_tot - third_k3;
          sq_loc[3] += 2.0 * vxz * k5_tot;
          sq_loc[4] += 2.0 * vyz * k5_tot;
          sq_loc[5] += vzz * k5_tot - third_k3;
        }
        dd_loc[3] = dd_loc[1];
        dd_loc[6] = dd_loc[2];
        dd_loc[7] = dd_loc[5];

        for (std::size_t c = 0; c < 3u; ++c) m_sd[c] += w * sd_loc[c];
        for (std::size_t c = 0; c < 9u; ++c) m_dd[c] += w * dd_loc[c];
        for (std::size_t c = 0; c < 6u; ++c) m_sq[c] += w * sq_loc[c];
      }

      if (same_atom) {
        m_dd[0] += dd_self_diag;
        m_dd[4] += dd_self_diag;
        m_dd[8] += dd_self_diag;
        m_sq[0] += sq_self_diag;
        m_sq[2] += sq_self_diag;
        m_sq[5] += sq_self_diag;
      }

      const std::size_t ij = i * nat + j;
      const std::size_t ji = j * nat + i;
      for (std::size_t c = 0; c < 3u; ++c) {
        amat_sd[ij * 3u + c] = m_sd[c];
        amat_sd[ji * 3u + c] = same_atom ? 0.0 : -m_sd[c];
      }
      for (std::size_t c = 0; c < 9u; ++c) {
        amat_dd[ij * 9u + c] = m_dd[c];
        amat_dd[ji * 9u + c] = m_dd[c];
      }
      for (std::size_t c = 0; c < 6u; ++c) {
        amat_sq[ij * 6u + c] = m_sq[c];
        amat_sq[ji * 6u + c] = m_sq[c];
      }
    }
  }

  if (!all_finite(amat_sd) || !all_finite(amat_dd) || !all_finite(amat_sq)) {
    error = "periodic GFN2 AES2 Ewald matrices contain NaN or infinity";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_d4_geometry_and_atm(
    bool need_forces, bool need_stress, std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  std::fill(d4_cn.begin(), d4_cn.end(), 0.0);
  std::fill(d4_pair_damping.begin(), d4_pair_damping.end(), 0.0);
  d4_atm_energy = 0.0;
  d4_atm_deriv_generation = 0u;
  d4_atm_deriv_has_forces = false;
  d4_atm_deriv_has_stress = false;

  const auto d4_params = d4_shared::gfn2_d4_parameters();
  const auto d4_tables = d4_shared::gfn2_d4_host_tables();

  std::array<std::int32_t, 3> bounds{};
  if (!cell.direct_search_bounds(kD4TwoBodyCutoffBohr, 0.5, bounds, error)) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  constexpr double cn_cut_sq = kD4CnCutoffBohr * kD4CnCutoffBohr;
  constexpr double two_body_cut_sq = kD4TwoBodyCutoffBohr * kD4TwoBodyCutoffBohr;

  // 1. Periodic D4 CN and pre-summed BJ two-body damping matrix D_pbc[i, j].
  for (std::size_t i = 0; i < nat; ++i) {
    const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                   positions[3u * i + 2u]};
    const auto& elem_i = d4_tables.elements[key.atomic_numbers[i] - 1];
    for (std::size_t j = 0; j <= i; ++j) {
      const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                     positions[3u * j + 2u]};
      const auto& elem_j = d4_tables.elements[key.atomic_numbers[j] - 1];
      const bool same_atom = (i == j);
      const auto cn_param = d4_math::coordination_parameters(elem_i, elem_j);
      const double rrij = d4_math::pair_rr(elem_i, elem_j);
      const double damp_r0 = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);

      const std::array<double, 3> base_frac =
          same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                    : cell.minimum_image_fractional_difference(ri, rj);
      const std::array<double, 3> base_vec = cell.fractional_to_cartesian(base_frac);

      double pair_damp_sum = 0.0;
      for (std::int32_t nx = -bounds[0]; nx <= bounds[0]; ++nx) {
        for (std::int32_t ny = -bounds[1]; ny <= bounds[1]; ++ny) {
          for (std::int32_t nz = -bounds[2]; nz <= bounds[2]; ++nz) {
            if (same_atom && nx == 0 && ny == 0 && nz == 0) {
              continue;
            }
            const std::array<double, 3> shift_vec = cell.fractional_to_cartesian(
                {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
            const double dx = base_vec[0] + shift_vec[0];
            const double dy = base_vec[1] + shift_vec[1];
            const double dz = base_vec[2] + shift_vec[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < kMinimumDistanceSquared) {
              error = "periodic D4 geometry contains coincident images";
              return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
            }
            if (r2 > two_body_cut_sq) {
              continue;
            }
            const double dist = std::sqrt(r2);
            if (r2 <= cn_cut_sq) {
              const auto cn_val = d4_math::coordination_pair(cn_param, dist);
              if (same_atom) {
                d4_cn[i] += cn_val.value;
              } else {
                d4_cn[i] += cn_val.value;
                d4_cn[j] += cn_val.value;
              }
            }
            const double w_cut =
                smooth_outer_cutoff(dist, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
            if (w_cut > 0.0) {
              const auto damp =
                  d4_math::pair_damping(r2, rrij, damp_r0, d4_params.s6, d4_params.s8);
              pair_damp_sum += w_cut * damp.value;
            }
          }
        }
      }
      d4_pair_damping[i * nat + j] = pair_damp_sum;
      d4_pair_damping[j * nat + i] = pair_damp_sum;
    }
  }

  // 2. Non-self-consistent q = 0 periodic ATM three-body energy (and, when
  // forces or stress are requested, its geometric gradient, virial, and CN
  // adjoints in a single pass so evaluate_periodic_derivatives does not repeat
  // the O(nat * M^2) triplet loop).
  const bool need_atm_deriv = need_forces || need_stress;
  if (need_atm_deriv) {
    d4_atm_grad.assign(need_forces ? 3u * nat : 0u, 0.0);
    d4_atm_virial.fill(0.0);
    d4_atm_dE_dd4cn.assign(nat, 0.0);
  }
  if (d4_params.s9 > 0.0) {
    // Prepare q=0 reference weights and C6(i, j) matrix (with CN derivatives when needed).
    d4_shared::prepare_d4_cached_weights(static_cast<int>(nat), key.atomic_numbers.data(),
                                         d4_cn.data(), /*charges=*/nullptr, d4_params, d4_tables,
                                         d4_weights.data(), d4_weight_cn_derivs.data(),
                                         d4_weight_q_derivs.data());

    std::vector<d4_shared::D4CachedPairCoefficient> c6_zero_mat(nat * nat);
    std::vector<double> r0_mat(nat * nat, 0.0);
    for (std::size_t i = 0; i < nat; ++i) {
      const auto& elem_i = d4_tables.elements[key.atomic_numbers[i] - 1];
      for (std::size_t j = 0; j < nat; ++j) {
        const auto& elem_j = d4_tables.elements[key.atomic_numbers[j] - 1];
        const auto coeff = d4_shared::d4_cached_pair_coefficient(
            static_cast<int>(i), static_cast<int>(j), key.atomic_numbers.data(), d4_tables,
            d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());
        if (!(coeff.c6 > 0.0) || !std::isfinite(coeff.c6)) {
          error = "periodic D4 ATM q=0 C6 coefficient is invalid";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        c6_zero_mat[i * nat + j] = coeff;
        r0_mat[i * nat + j] = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);
      }
    }

    std::array<std::int32_t, 3> atm_bounds{};
    if (!cell.direct_search_bounds(kD4AtmCutoffBohr, 0.5, atm_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    constexpr double atm_cut_sq = kD4AtmCutoffBohr * kD4AtmCutoffBohr;
    constexpr double atm_inner_cut = kD4AtmCutoffBohr - kD4CutoffSwitchWidthBohr;
    constexpr double atm_inner_cut_sq = atm_inner_cut * atm_inner_cut;
    constexpr double kThird = 1.0 / 3.0;

    auto add_atm_virial_radial = [&](double dx, double dy, double dz, double scale) {
      d4_atm_virial[0] += scale * dx * dx;
      d4_atm_virial[1] += scale * dx * dy;
      d4_atm_virial[2] += scale * dx * dz;
      d4_atm_virial[3] += scale * dy * dx;
      d4_atm_virial[4] += scale * dy * dy;
      d4_atm_virial[5] += scale * dy * dz;
      d4_atm_virial[6] += scale * dz * dx;
      d4_atm_virial[7] += scale * dz * dy;
      d4_atm_virial[8] += scale * dz * dz;
    };

    struct Neighbor {
      std::size_t atom;
      double dx;
      double dy;
      double dz;
      double r2;
      double w_cut;
      double dw_over_r;
    };
    std::vector<Neighbor> neighbors;
    double atm_sum = 0.0;

    for (std::size_t i = 0; i < nat; ++i) {
      neighbors.clear();
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      for (std::size_t j = 0; j < nat; ++j) {
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const bool same_atom = (i == j);
        const std::array<double, 3> base_frac =
            same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                      : cell.minimum_image_fractional_difference(rj, ri);
        const std::array<double, 3> base_vec = cell.fractional_to_cartesian(base_frac);
        for (std::int32_t nx = -atm_bounds[0]; nx <= atm_bounds[0]; ++nx) {
          for (std::int32_t ny = -atm_bounds[1]; ny <= atm_bounds[1]; ++ny) {
            for (std::int32_t nz = -atm_bounds[2]; nz <= atm_bounds[2]; ++nz) {
              if (same_atom && nx == 0 && ny == 0 && nz == 0) {
                continue;
              }
              const std::array<double, 3> shift_vec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double dx = base_vec[0] + shift_vec[0];
              const double dy = base_vec[1] + shift_vec[1];
              const double dz = base_vec[2] + shift_vec[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              if (r2 <= atm_cut_sq && r2 >= kMinimumDistanceSquared) {
                if (r2 <= atm_inner_cut_sq) {
                  neighbors.push_back({j, dx, dy, dz, r2, 1.0, 0.0});
                } else {
                  const double r = std::sqrt(r2);
                  const double w =
                      smooth_outer_cutoff(r, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
                  if (w > 0.0) {
                    const double dw_over_r =
                        need_atm_deriv ? smooth_outer_cutoff_derivative(r, kD4AtmCutoffBohr,
                                                                        kD4CutoffSwitchWidthBohr) /
                                             r
                                       : 0.0;
                    neighbors.push_back({j, dx, dy, dz, r2, w, dw_over_r});
                  }
                }
              }
            }
          }
        }
      }

      // Every periodic triangle has 3 translationally equivalent representatives
      // with one vertex in the home cell, so unordered pairs (p < q) around i
      // carry weight 1/3.
      const auto* c6_i = c6_zero_mat.data() + i * nat;
      const double* r0_i = r0_mat.data() + i * nat;
      const std::size_t n_nbr = neighbors.size();
      if (!need_atm_deriv) {
        for (std::size_t p = 0; p < n_nbr; ++p) {
          const auto& np = neighbors[p];
          const double c6_ip = c6_i[np.atom].c6;
          const double r0_ip = r0_i[np.atom];
          const auto* c6_p = c6_zero_mat.data() + np.atom * nat;
          const double* r0_p = r0_mat.data() + np.atom * nat;
          for (std::size_t q = p + 1u; q < n_nbr; ++q) {
            const auto& nq = neighbors[q];
            const double djk_x = nq.dx - np.dx;
            const double djk_y = nq.dy - np.dy;
            const double djk_z = nq.dz - np.dz;
            const double rjk2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
            if (rjk2 < kMinimumDistanceSquared || rjk2 > atm_cut_sq) {
              continue;
            }
            double w_jk = 1.0;
            if (rjk2 > atm_inner_cut_sq) {
              w_jk =
                  smooth_outer_cutoff(std::sqrt(rjk2), kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
              if (w_jk <= 0.0) {
                continue;
              }
            }
            const auto atm = d4_math::atm_response<false, false>(
                np.r2, nq.r2, rjk2, r0_ip, r0_i[nq.atom], r0_p[nq.atom], c6_ip, c6_i[nq.atom].c6,
                c6_p[nq.atom].c6, d4_params.s9);
            atm_sum += (np.w_cut * nq.w_cut * w_jk) * atm.energy;
          }
        }
      } else {
        for (std::size_t p = 0; p < n_nbr; ++p) {
          const auto& np = neighbors[p];
          const auto& cip = c6_i[np.atom];
          const double r0_ip = r0_i[np.atom];
          const auto* c6_p = c6_zero_mat.data() + np.atom * nat;
          const double* r0_p = r0_mat.data() + np.atom * nat;
          for (std::size_t q = p + 1u; q < n_nbr; ++q) {
            const auto& nq = neighbors[q];
            const double djk_x = nq.dx - np.dx;
            const double djk_y = nq.dy - np.dy;
            const double djk_z = nq.dz - np.dz;
            const double rjk2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
            if (rjk2 < kMinimumDistanceSquared || rjk2 > atm_cut_sq) {
              continue;
            }
            double w_jk = 1.0;
            double dw_jk_over_r = 0.0;
            if (rjk2 > atm_inner_cut_sq) {
              const double rjk = std::sqrt(rjk2);
              w_jk = smooth_outer_cutoff(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
              if (w_jk <= 0.0) {
                continue;
              }
              dw_jk_over_r =
                  smooth_outer_cutoff_derivative(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr) /
                  rjk;
            }
            const auto& ciq = c6_i[nq.atom];
            const auto& cpq = c6_p[nq.atom];
            const auto atm = d4_math::atm_response<false, true>(
                np.r2, nq.r2, rjk2, r0_ip, r0_i[nq.atom], r0_p[nq.atom], cip.c6, ciq.c6, cpq.c6,
                d4_params.s9);

            const double w_tri = np.w_cut * nq.w_cut * w_jk;
            atm_sum += w_tri * atm.energy;

            const double s_ip =
                kThird * (w_tri * atm.radial[0] + (np.dw_over_r * nq.w_cut * w_jk) * atm.energy);
            const double s_iq =
                kThird * (w_tri * atm.radial[1] + (np.w_cut * nq.dw_over_r * w_jk) * atm.energy);
            const double s_pq = kThird * (w_tri * atm.radial[2] +
                                          (np.w_cut * nq.w_cut * dw_jk_over_r) * atm.energy);

            if (need_forces) {
              d4_atm_grad[3u * i] += s_ip * (-np.dx) + s_iq * (-nq.dx);
              d4_atm_grad[3u * i + 1u] += s_ip * (-np.dy) + s_iq * (-nq.dy);
              d4_atm_grad[3u * i + 2u] += s_ip * (-np.dz) + s_iq * (-nq.dz);

              d4_atm_grad[3u * np.atom] += s_ip * np.dx + s_pq * (-djk_x);
              d4_atm_grad[3u * np.atom + 1u] += s_ip * np.dy + s_pq * (-djk_y);
              d4_atm_grad[3u * np.atom + 2u] += s_ip * np.dz + s_pq * (-djk_z);

              d4_atm_grad[3u * nq.atom] += s_iq * nq.dx + s_pq * djk_x;
              d4_atm_grad[3u * nq.atom + 1u] += s_iq * nq.dy + s_pq * djk_y;
              d4_atm_grad[3u * nq.atom + 2u] += s_iq * nq.dz + s_pq * djk_z;
            }
            if (need_stress) {
              add_atm_virial_radial(np.dx, np.dy, np.dz, s_ip);
              add_atm_virial_radial(nq.dx, nq.dy, nq.dz, s_iq);
              add_atm_virial_radial(djk_x, djk_y, djk_z, s_pq);
            }

            const double c_scale = kThird * w_tri;
            d4_atm_dE_dd4cn[i] +=
                c_scale * (atm.coefficient[0] * cip.first_cn + atm.coefficient[1] * ciq.first_cn);
            d4_atm_dE_dd4cn[np.atom] +=
                c_scale * (atm.coefficient[0] * cip.second_cn + atm.coefficient[2] * cpq.first_cn);
            d4_atm_dE_dd4cn[nq.atom] +=
                c_scale * (atm.coefficient[1] * ciq.second_cn + atm.coefficient[2] * cpq.second_cn);
          }
        }
      }
    }
    d4_atm_energy = atm_sum * kThird;
  }
  if (need_atm_deriv) {
    d4_atm_deriv_generation = geometry_generation;
    d4_atm_deriv_has_forces = need_forces;
    d4_atm_deriv_has_stress = need_stress;
  }

  if (!std::isfinite(d4_atm_energy) || !all_finite(d4_cn) || !all_finite(d4_pair_damping)) {
    error = "periodic GFN2 D4 geometry or ATM evaluation overflowed";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_d4_two_body_scc(
    const double* atomic_charges, double& energy, double* atomic_potentials, std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const auto d4_params = d4_shared::gfn2_d4_parameters();
  const auto d4_tables = d4_shared::gfn2_d4_host_tables();

  d4_shared::prepare_d4_cached_weights(
      static_cast<int>(nat), key.atomic_numbers.data(), d4_cn.data(), atomic_charges, d4_params,
      d4_tables, d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());
  if (atomic_potentials != nullptr) {
    std::fill_n(atomic_potentials, nat, 0.0);
  }
  double total = 0.0;
  for (std::size_t i = 0; i < nat; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      const double damping = d4_pair_damping[i * nat + j];
      if (damping == 0.0) {
        continue;
      }
      const auto coeff = d4_shared::d4_cached_pair_coefficient(
          static_cast<int>(i), static_cast<int>(j), key.atomic_numbers.data(), d4_tables,
          d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());
      if (i == j) {
        // Self-image interaction: E = -0.5 * C6(i, i) * D_ii;
        // dE/dq_i = -0.5 * (dC6/dq1 + dC6/dq2) * D_ii = -(dC6/dq1) * D_ii.
        total -= 0.5 * coeff.c6 * damping;
        if (atomic_potentials != nullptr) {
          atomic_potentials[i] -= coeff.first_charge * damping;
        }
      } else {
        total -= coeff.c6 * damping;
        if (atomic_potentials != nullptr) {
          atomic_potentials[i] -= coeff.first_charge * damping;
          atomic_potentials[j] -= coeff.second_charge * damping;
        }
      }
    }
  }
  if (!std::isfinite(total)) {
    error = "periodic GFN2 D4 two-body energy overflowed";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  if (atomic_potentials != nullptr) {
    for (std::size_t i = 0; i < nat; ++i) {
      if (!std::isfinite(atomic_potentials[i])) {
        error = "periodic GFN2 D4 two-body potential overflowed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
    }
  }
  energy = total;
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::reset_fresh_scc_state(std::string& error) {
  generativeqc_xtb_status_t status =
      initialize_sad_multipole_state(wavefunction_layout, wavefunction, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  return initialize_scc_mixer_state_cpu(mixer, wavefunction, mixer_state, error);
}

generativeqc_xtb_status_t PeriodicSystemExecution::refresh_periodic_geometry(
    const CpuLinearAlgebraBackend& backend, double alpha_es2_override, double alpha_aes2_override,
    bool use_warm_scc, bool need_forces, bool need_stress, std::string& error) {
  ++geometry_generation;
  if (geometry_generation == 0u) {
    geometry_generation = 1u;
  }

  generativeqc_xtb_status_t status = evaluate_periodic_cn_and_repulsion(error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_periodic_one_electron(error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_periodic_es2_matrix(alpha_es2_override, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_periodic_aes2_matrices(alpha_aes2_override, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_periodic_d4_geometry_and_atm(need_forces, need_stress, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = factor_overlap_cpu(eigensolver, overlap.data(), geometry_generation, backend,
                              eigensolver_workspace, overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  if (overlap_cache.system_statuses[0] != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    error = "periodic GFN2 overlap matrix is not positive definite or is ill-conditioned";
    return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
  }

  if (use_warm_scc) {
    std::copy(warm_checkpoint.qsh.begin(), warm_checkpoint.qsh.end(), wavefunction.qsh);
    std::copy(warm_checkpoint.qat.begin(), warm_checkpoint.qat.end(), wavefunction.qat);
    std::copy(warm_checkpoint.dipole.begin(), warm_checkpoint.dipole.end(), wavefunction.dipole);
    std::copy(warm_checkpoint.quadrupole.begin(), warm_checkpoint.quadrupole.end(),
              wavefunction.quadrupole);
    status = initialize_scc_mixer_state_cpu(mixer, wavefunction, mixer_state, error);
  } else {
    status = reset_fresh_scc_state(error);
  }
  return status;
}

generativeqc_xtb_status_t PeriodicSystemExecution::run_scc(const CpuLinearAlgebraBackend& backend,
                                                           Gfn2PeriodicSystemResult& output,
                                                           std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const std::size_t nsh = static_cast<std::size_t>(basis.total_shells);
  const std::size_t mat_elems = static_cast<std::size_t>(integrals.total_matrix_elements);

  const MullikenIntegralView integral_view{overlap.data(), dipole_integrals.data(),
                                           quadrupole_integrals.data(),
                                           integrals.total_matrix_elements, mulliken.identity()};
  const MullikenWorkspace mulliken_ws{mulliken_scratch.data(),
                                      static_cast<std::int64_t>(mulliken_scratch.size())};
  const EigensolverThermodynamicsView thermo_view{&thermo_status,  1u, thermo_mu.data(), 2u,
                                                  &thermo_entropy, 1u, &thermo_band,     1u,
                                                  &thermo_free,    1u};
  const ES3View es3_view = make_es3_view(es3);

  bool converged = false;
  std::int32_t iterations_completed = 0;
  double previous_free_energy = 0.0;
  generativeqc_xtb_status_t terminal_status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  Gfn2PeriodicEnergyDiagnostics last_diag{};

  const unsigned iteration_budget =
      static_cast<unsigned>(std::max<std::int32_t>(1, key.maximum_iterations));

  generativeqc::solver::run_bounded_iterations(iteration_budget, [&](unsigned iter_index) {
    if (converged || terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return false;
    }

    // 1. Evaluate SCC potentials at current mixed multipoles.
    std::fill(vat_scratch.begin(), vat_scratch.end(), 0.0);
    std::fill(vsh_scratch.begin(), vsh_scratch.end(), 0.0);
    std::fill(dipole_potential_scratch.begin(), dipole_potential_scratch.end(), 0.0);
    std::fill(quadrupole_potential_scratch.begin(), quadrupole_potential_scratch.end(), 0.0);

    // ES2 shell potential: v_sh = A_es2 * q_sh.
    for (std::size_t s = 0; s < nsh; ++s) {
      double acc = 0.0;
      const double* row = es2_matrix.data() + s * nsh;
      for (std::size_t t = 0; t < nsh; ++t) {
        acc += row[t] * wavefunction.qsh[t];
      }
      vsh_scratch[s] = acc;
    }

    // ES3 onsite cubic shell potential.
    terminal_status = evaluate_es3_potential_system_cpu(es3_view, 0, wavefunction.qsh,
                                                        es3_vsh_scratch.data(), error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;
    for (std::size_t s = 0; s < nsh; ++s) {
      vsh_scratch[s] += es3_vsh_scratch[s];
    }

    // Periodic AES2 potentials (charge-dipole, dipole-dipole, charge-quadrupole + onsite).
    for (std::size_t i = 0; i < nat; ++i) {
      double vq_i = 0.0;
      double vd_i[3] = {0.0, 0.0, 0.0};
      double vQ_i[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

      for (std::size_t j = 0; j < nat; ++j) {
        const std::size_t ij = i * nat + j;
        const double qj = wavefunction.qat[j];
        const double* dj = wavefunction.dipole + j * 3u;
        const double* Qj = wavefunction.quadrupole + j * 6u;

        const double* m_sd = amat_sd.data() + ij * 3u;
        const double* m_dd = amat_dd.data() + ij * 9u;
        const double* m_sq = amat_sq.data() + ij * 6u;

        // Matches gfn2_aes2.py sign: E_sd = sum_{i,j} q_i * (M_ij^sd . d_j), M_ji = -M_ij.
        vq_i += m_sd[0] * dj[0] + m_sd[1] * dj[1] + m_sd[2] * dj[2];
        vd_i[0] -= m_sd[0] * qj;
        vd_i[1] -= m_sd[1] * qj;
        vd_i[2] -= m_sd[2] * qj;

        // Dipole-dipole: vd_i += M_ij^dd * d_j.
        vd_i[0] += m_dd[0] * dj[0] + m_dd[1] * dj[1] + m_dd[2] * dj[2];
        vd_i[1] += m_dd[3] * dj[0] + m_dd[4] * dj[1] + m_dd[5] * dj[2];
        vd_i[2] += m_dd[6] * dj[0] + m_dd[7] * dj[1] + m_dd[8] * dj[2];

        // Charge-quadrupole: vq_i += M_ij^sq : Q_j, vQ_i += q_j * M_ij^sq.
        for (std::size_t c = 0; c < 6u; ++c) {
          vq_i += m_sq[c] * Qj[c];
          vQ_i[c] += qj * m_sq[c];
        }
      }

      // Onsite dipole/quadrupole exchange-correlation potentials.
      generated::Gfn2AES2OnsitePotentialResult onsite_pot{};
      if (!generated::evaluate_gfn2_aes2_onsite_potential(
              aes2.dipole_kernel()[i], aes2.quadrupole_kernel()[i], wavefunction.dipole + i * 3u,
              wavefunction.quadrupole + i * 6u, onsite_pot)) {
        error = "periodic GFN2 AES2 onsite potential failed";
        terminal_status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        return false;
      }
      vat_scratch[i] += vq_i;
      for (std::size_t c = 0; c < 3u; ++c) {
        dipole_potential_scratch[i * 3u + c] = vd_i[c] + onsite_pot.dipole[c];
      }
      for (std::size_t c = 0; c < 6u; ++c) {
        quadrupole_potential_scratch[i * 6u + c] = vQ_i[c] + onsite_pot.quadrupole[c];
      }
    }

    // Periodic D4 two-body atomic potential.
    double ignored_d4_e = 0.0;
    std::vector<double> d4_vat(nat, 0.0);
    terminal_status =
        evaluate_d4_two_body_scc(wavefunction.qat, ignored_d4_e, d4_vat.data(), error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;
    for (std::size_t i = 0; i < nat; ++i) {
      vat_scratch[i] += d4_vat[i];
    }

    // 2. Build total Hamiltonian H = H0 + Mulliken shift.
    std::copy(core_hamiltonian.begin(), core_hamiltonian.end(), hamiltonian.begin());
    const MullikenPotentialView pot_view{
        vat_scratch.data(),
        static_cast<std::int64_t>(vat_scratch.size()),
        vsh_scratch.data(),
        static_cast<std::int64_t>(vsh_scratch.size()),
        dipole_potential_scratch.data(),
        static_cast<std::int64_t>(dipole_potential_scratch.size()),
        quadrupole_potential_scratch.data(),
        static_cast<std::int64_t>(quadrupole_potential_scratch.size()),
        mulliken.identity()};
    const MullikenHamiltonianView ham_view{
        hamiltonian.data(), static_cast<std::int64_t>(hamiltonian.size()), mulliken.identity()};
    terminal_status = add_mulliken_hamiltonian_system_cpu(mulliken, integral_view, pot_view,
                                                          ham_view, 0, mulliken_ws, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    // 3. Solve generalized eigenproblem H C = S C E and update density/occupations.
    thermo_status = GENERATIVEQC_XTB_STATUS_SUCCESS;
    terminal_status =
        solve_eigensystem_cpu(eigensolver, 0, overlap_cache, geometry_generation,
                              hamiltonian.data(), key.electronic_temperature, backend,
                              eigensolver_workspace, wavefunction, thermo_view, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;
    if (thermo_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      error = "periodic GFN2 generalized eigensolver failed";
      terminal_status = GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
      return false;
    }

    // 4. Evaluate raw Mulliken populations from new density.
    const MullikenDensityView dens_view{
        wavefunction.density, wavefunction_layout.density.element_count, mulliken.identity()};
    const MullikenPopulationView pop_view{
        raw_qsh.data(),        static_cast<std::int64_t>(raw_qsh.size()),
        raw_qat.data(),        static_cast<std::int64_t>(raw_qat.size()),
        raw_dipole.data(),     static_cast<std::int64_t>(raw_dipole.size()),
        raw_quadrupole.data(), static_cast<std::int64_t>(raw_quadrupole.size()),
        mulliken.identity()};
    terminal_status = evaluate_mulliken_population_system_cpu(mulliken, integral_view, dens_view,
                                                              pop_view, 0, mulliken_ws, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    // 5. Evaluate variational SCC energy from new density and raw multipoles.
    double core_energy = 0.0;
    for (std::size_t idx = 0; idx < mat_elems; ++idx) {
      core_energy += wavefunction.density[idx] * core_hamiltonian[idx];
    }

    double es2_energy = 0.0;
    for (std::size_t s = 0; s < nsh; ++s) {
      double row_dot = 0.0;
      const double* row = es2_matrix.data() + s * nsh;
      for (std::size_t t = 0; t < nsh; ++t) {
        row_dot += row[t] * raw_qsh[t];
      }
      es2_energy += 0.5 * raw_qsh[s] * row_dot;
    }

    double es3_energy = 0.0;
    terminal_status = add_es3_energy_system_cpu(es3_view, 0, raw_qsh.data(), es3_energy, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    double aes2_energy = 0.0;
    for (std::size_t i = 0; i < nat; ++i) {
      const double qi = raw_qat[i];
      const double* di = raw_dipole.data() + i * 3u;
      const double* Qi = raw_quadrupole.data() + i * 6u;
      double onsite_e = 0.0;
      if (!generated::evaluate_gfn2_aes2_onsite_energy(
              aes2.dipole_kernel()[i], aes2.quadrupole_kernel()[i], di, Qi, onsite_e)) {
        error = "periodic GFN2 AES2 onsite energy failed";
        terminal_status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        return false;
      }
      aes2_energy += onsite_e;

      for (std::size_t j = 0; j < nat; ++j) {
        const std::size_t ij = i * nat + j;
        const double* dj = raw_dipole.data() + j * 3u;
        const double* Qj = raw_quadrupole.data() + j * 6u;
        const double* m_sd = amat_sd.data() + ij * 3u;
        const double* m_dd = amat_dd.data() + ij * 9u;
        const double* m_sq = amat_sq.data() + ij * 6u;

        // Charge-dipole: sum_{i,j} q_i * (M_ij^sd . d_j).
        aes2_energy += qi * (m_sd[0] * dj[0] + m_sd[1] * dj[1] + m_sd[2] * dj[2]);

        // Dipole-dipole: 0.5 * sum_{i,j} d_i^T * M_ij^dd * d_j.
        const double dd_term = di[0] * (m_dd[0] * dj[0] + m_dd[1] * dj[1] + m_dd[2] * dj[2]) +
                               di[1] * (m_dd[3] * dj[0] + m_dd[4] * dj[1] + m_dd[5] * dj[2]) +
                               di[2] * (m_dd[6] * dj[0] + m_dd[7] * dj[1] + m_dd[8] * dj[2]);
        aes2_energy += 0.5 * dd_term;

        // Charge-quadrupole: sum_{i,j} q_i * (M_ij^sq : Q_j).
        double sq_dot = 0.0;
        for (std::size_t c = 0; c < 6u; ++c) {
          sq_dot += m_sq[c] * Qj[c];
        }
        aes2_energy += qi * sq_dot;
      }
    }

    double d4_two_body_energy = 0.0;
    terminal_status = evaluate_d4_two_body_scc(raw_qat.data(), d4_two_body_energy, nullptr, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    double internal_energy = 0.0;
    if (!generated::compose_gfn2_scc_internal_energy(
            core_energy, es2_energy, es3_energy, aes2_energy, /*spin=*/0.0, d4_two_body_energy,
            /*explicit_pc=*/0.0, /*field=*/0.0, /*periodic_embedding=*/0.0, internal_energy)) {
      error = "periodic GFN2 internal energy overflowed";
      terminal_status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      return false;
    }

    double free_energy = 0.0;
    if (!generated::compose_gfn2_scc_free_energy(key.electronic_temperature, thermo_entropy,
                                                 internal_energy, free_energy)) {
      error = "periodic GFN2 free energy overflowed";
      terminal_status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      return false;
    }

    // 6. Run Broyden mixer and test convergence.
    terminal_status =
        prepare_scc_mixer_system_transaction_cpu(mixer, 0, mixer_state, staged_mixer_state, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    std::copy(raw_qsh.begin(), raw_qsh.end(), wavefunction.qsh);
    std::copy(raw_qat.begin(), raw_qat.end(), wavefunction.qat);
    std::copy(raw_dipole.begin(), raw_dipole.end(), wavefunction.dipole);
    std::copy(raw_quadrupole.begin(), raw_quadrupole.end(), wavefunction.quadrupole);

    terminal_status = mix_scc_broyden_system_cpu(mixer, 0, wavefunction, staged_mixer_state,
                                                 mixer_workspace, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    const double energy_change =
        iter_index == 0u ? free_energy : (free_energy - previous_free_energy);
    const bool residual_converged = staged_mixer_state.residual_rms[0] < mixer.rms_tolerance();
    const bool energy_converged = iter_index > 0u && std::abs(energy_change) < key.energy_tolerance;
    converged = residual_converged && energy_converged;
    staged_mixer_state.converged[0] = converged ? 1u : 0u;

    if (converged) {
      // Publish density-derived raw multipoles on convergence (matching scc_driver.cpp).
      std::copy(raw_qsh.begin(), raw_qsh.end(), wavefunction.qsh);
      std::copy(raw_qat.begin(), raw_qat.end(), wavefunction.qat);
      std::copy(raw_dipole.begin(), raw_dipole.end(), wavefunction.dipole);
      std::copy(raw_quadrupole.begin(), raw_quadrupole.end(), wavefunction.quadrupole);
    } else {
      // Rebuild mixed atomic charges from mixed shell charges.
      for (std::size_t i = 0; i < nat; ++i) {
        double q_atom = 0.0;
        for (std::int64_t s = basis.atom_shell_offsets[i]; s < basis.atom_shell_offsets[i + 1u];
             ++s) {
          q_atom += wavefunction.qsh[static_cast<std::size_t>(s)];
        }
        wavefunction.qat[i] = q_atom;
      }
    }

    terminal_status =
        commit_scc_mixer_system_transaction_cpu(mixer, 0, staged_mixer_state, mixer_state, error);
    if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return false;

    previous_free_energy = free_energy;
    ++iterations_completed;

    last_diag.available = true;
    last_diag.core_energy = core_energy;
    last_diag.es2_energy = es2_energy;
    last_diag.es3_energy = es3_energy;
    last_diag.aes2_energy = aes2_energy;
    last_diag.spin_energy = 0.0;
    last_diag.d4_two_body_energy = d4_two_body_energy;
    last_diag.d4_atm_energy = d4_atm_energy;
    last_diag.repulsion_energy = repulsion_energy;
    last_diag.entropy_energy = free_energy - internal_energy;
    last_diag.internal_energy = internal_energy + repulsion_energy + d4_atm_energy;
    last_diag.total_energy = free_energy + repulsion_energy + d4_atm_energy;
    last_diag.ewald_alpha_es2 = ewald_alpha_es2;
    last_diag.ewald_alpha_aes2 = ewald_alpha_aes2;

    return !converged;
  });

  output.iterations = iterations_completed;
  if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    output.status = terminal_status;
    output.converged = false;
    return terminal_status;
  }
  if (!converged) {
    error = "periodic GFN2 SCC did not converge within maximum iterations";
    output.status = GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
    output.converged = false;
    return GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
  }
  if (!std::isfinite(last_diag.total_energy)) {
    error = "periodic GFN2 total energy is not finite";
    output.status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    output.converged = false;
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }

  output.status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  output.converged = true;
  output.energy = last_diag.total_energy;
  output.diagnostics = last_diag;
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_stationary_potentials(
    std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const std::size_t nsh = static_cast<std::size_t>(basis.total_shells);
  const ES3View es3_view = make_es3_view(es3);

  std::fill(vat_scratch.begin(), vat_scratch.end(), 0.0);
  std::fill(vsh_scratch.begin(), vsh_scratch.end(), 0.0);
  std::fill(dipole_potential_scratch.begin(), dipole_potential_scratch.end(), 0.0);
  std::fill(quadrupole_potential_scratch.begin(), quadrupole_potential_scratch.end(), 0.0);

  for (std::size_t s = 0; s < nsh; ++s) {
    double acc = 0.0;
    const double* row = es2_matrix.data() + s * nsh;
    for (std::size_t t = 0; t < nsh; ++t) {
      acc += row[t] * wavefunction.qsh[t];
    }
    vsh_scratch[s] = acc;
  }

  auto status = evaluate_es3_potential_system_cpu(es3_view, 0, wavefunction.qsh,
                                                  es3_vsh_scratch.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  for (std::size_t s = 0; s < nsh; ++s) {
    vsh_scratch[s] += es3_vsh_scratch[s];
  }

  for (std::size_t i = 0; i < nat; ++i) {
    double vq_i = 0.0;
    double vd_i[3] = {0.0, 0.0, 0.0};
    double vQ_i[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t j = 0; j < nat; ++j) {
      const std::size_t ij = i * nat + j;
      const double qj = wavefunction.qat[j];
      const double* dj = wavefunction.dipole + j * 3u;
      const double* Qj = wavefunction.quadrupole + j * 6u;
      const double* m_sd = amat_sd.data() + ij * 3u;
      const double* m_dd = amat_dd.data() + ij * 9u;
      const double* m_sq = amat_sq.data() + ij * 6u;

      vq_i += m_sd[0] * dj[0] + m_sd[1] * dj[1] + m_sd[2] * dj[2];
      vd_i[0] -= m_sd[0] * qj;
      vd_i[1] -= m_sd[1] * qj;
      vd_i[2] -= m_sd[2] * qj;

      vd_i[0] += m_dd[0] * dj[0] + m_dd[1] * dj[1] + m_dd[2] * dj[2];
      vd_i[1] += m_dd[3] * dj[0] + m_dd[4] * dj[1] + m_dd[5] * dj[2];
      vd_i[2] += m_dd[6] * dj[0] + m_dd[7] * dj[1] + m_dd[8] * dj[2];

      for (std::size_t c = 0; c < 6u; ++c) {
        vq_i += m_sq[c] * Qj[c];
        vQ_i[c] += qj * m_sq[c];
      }
    }
    generated::Gfn2AES2OnsitePotentialResult onsite_pot{};
    if (!generated::evaluate_gfn2_aes2_onsite_potential(
            aes2.dipole_kernel()[i], aes2.quadrupole_kernel()[i], wavefunction.dipole + i * 3u,
            wavefunction.quadrupole + i * 6u, onsite_pot)) {
      error = "periodic GFN2 AES2 stationary onsite potential failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    vat_scratch[i] += vq_i;
    for (std::size_t c = 0; c < 3u; ++c) {
      dipole_potential_scratch[i * 3u + c] = vd_i[c] + onsite_pot.dipole[c];
    }
    for (std::size_t c = 0; c < 6u; ++c) {
      quadrupole_potential_scratch[i * 6u + c] = vQ_i[c] + onsite_pot.quadrupole[c];
    }
  }

  double ignored_d4_e = 0.0;
  std::vector<double> d4_vat(nat, 0.0);
  status = evaluate_d4_two_body_scc(wavefunction.qat, ignored_d4_e, d4_vat.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  for (std::size_t i = 0; i < nat; ++i) {
    vat_scratch[i] += d4_vat[i];
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::evaluate_periodic_derivatives(
    bool need_forces, bool need_stress, std::vector<double>& forces, std::array<double, 9>& stress,
    std::string& error) {
  const std::size_t nat = static_cast<std::size_t>(basis.total_atoms);
  const std::size_t nsh = static_cast<std::size_t>(basis.total_shells);
  const std::size_t norb = static_cast<std::size_t>(basis.total_orbitals);

  auto status = evaluate_stationary_potentials(error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  std::vector<double> grad(need_forces ? 3u * nat : 0u, 0.0);
  std::array<double, 9> virial{};
  std::vector<double> dE_dcn(nat, 0.0);

  auto add_virial_outer = [&virial](const double g[3], const double v[3], double scale) {
    for (int a = 0; a < 3; ++a) {
      const double ga = scale * g[a];
      virial[static_cast<std::size_t>(3 * a + 0)] += ga * v[0];
      virial[static_cast<std::size_t>(3 * a + 1)] += ga * v[1];
      virial[static_cast<std::size_t>(3 * a + 2)] += ga * v[2];
    }
  };
  auto add_virial_radial = [&virial](double dx, double dy, double dz, double scale) {
    const double v[3]{dx, dy, dz};
    for (int a = 0; a < 3; ++a) {
      const double sa = scale * v[a];
      virial[static_cast<std::size_t>(3 * a + 0)] += sa * v[0];
      virial[static_cast<std::size_t>(3 * a + 1)] += sa * v[1];
      virial[static_cast<std::size_t>(3 * a + 2)] += sa * v[2];
    }
  };

  // Total scalar potential per shell: v_tot[s] = v_sh[s] + v_at[atom(s)].
  std::vector<double> v_tot_sh(nsh, 0.0);
  for (std::size_t s = 0; s < nsh; ++s) {
    const auto atom = static_cast<std::size_t>(basis.shell_to_atom[s]);
    v_tot_sh[s] = vsh_scratch[s] + vat_scratch[atom];
  }

  // -------------------------------------------------------------------------
  // 1. Periodic screened repulsion gradient and virial (j <= i).
  // -------------------------------------------------------------------------
  {
    std::array<std::int32_t, 3> rep_bounds{};
    if (!cell.direct_search_bounds(kRepulsionCutoffBohr, 0.5, rep_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    constexpr double rep_cut_sq = kRepulsionCutoffBohr * kRepulsionCutoffBohr;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const std::int32_t zi = key.atomic_numbers[i];
      const std::size_t j_end = need_stress ? (i + 1u) : i;
      for (std::size_t j = 0; j < j_end; ++j) {
        const bool same_atom = (i == j);
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const std::int32_t zj = key.atomic_numbers[j];
        const bool light_pair = (zi <= 2 && zj <= 2);
        const double pair_alpha = repulsion.sqrt_alpha[i] * repulsion.sqrt_alpha[j];
        const double pair_charge = repulsion.effective_charge[i] * repulsion.effective_charge[j];
        const double pair_weight = same_atom ? 0.5 : 1.0;
        const std::array<double, 3> base_vec =
            same_atom
                ? std::array<double, 3>{0.0, 0.0, 0.0}
                : cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(ri, rj));

        for (std::int32_t nx = -rep_bounds[0]; nx <= rep_bounds[0]; ++nx) {
          for (std::int32_t ny = -rep_bounds[1]; ny <= rep_bounds[1]; ++ny) {
            for (std::int32_t nz = -rep_bounds[2]; nz <= rep_bounds[2]; ++nz) {
              if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
              const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double dx = base_vec[0] + tvec[0];
              const double dy = base_vec[1] + tvec[1];
              const double dz = base_vec[2] + tvec[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              if (r2 > rep_cut_sq || r2 < kMinimumDistanceSquared) continue;
              const double r = std::sqrt(r2);
              generated::Gfn2RepulsionPairResult pair{};
              if (!generated::evaluate_gfn2_repulsion_pair(r, pair_alpha, pair_charge, light_pair,
                                                           pair)) {
                error = "periodic GFN2 repulsion gradient evaluation failed";
                return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
              }
              const double scale = pair.distance_derivative / r;
              if (need_forces && !same_atom) {
                grad[3u * i] += scale * dx;
                grad[3u * i + 1u] += scale * dy;
                grad[3u * i + 2u] += scale * dz;
                grad[3u * j] -= scale * dx;
                grad[3u * j + 1u] -= scale * dy;
                grad[3u * j + 2u] -= scale * dz;
              }
              if (need_stress) {
                add_virial_radial(dx, dy, dz, pair_weight * scale);
              }
            }
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Periodic electronic gradient and virial (H0 + Pulay -W dS + Mulliken dS/dD/dQ).
  // -------------------------------------------------------------------------
  {
    double min_exponent = std::numeric_limits<double>::infinity();
    for (double exp_val : basis.primitive_exponents) {
      if (exp_val > 0.0 && exp_val < min_exponent) min_exponent = exp_val;
    }
    const double max_int_cut = std::sqrt(2.0 * integrals.integral_cutoff / min_exponent);
    const double max_int_cut_sq = max_int_cut * max_int_cut;

    std::array<std::int32_t, 3> bounds{};
    if (!cell.direct_search_bounds(max_int_cut, 0.5, bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    auto& scratch = *static_cast<common::IntegralWorkspace*>(integral_workspace.data());

    for (std::size_t bra_atom = 0; bra_atom < nat; ++bra_atom) {
      const std::array<double, 3> r_bra{positions[3u * bra_atom], positions[3u * bra_atom + 1u],
                                        positions[3u * bra_atom + 2u]};
      const std::int64_t bra_shell_begin = basis.atom_shell_offsets[bra_atom];
      const std::int64_t bra_shell_end = basis.atom_shell_offsets[bra_atom + 1u];

      for (std::size_t ket_atom = 0; ket_atom < nat; ++ket_atom) {
        const std::array<double, 3> r_ket{positions[3u * ket_atom], positions[3u * ket_atom + 1u],
                                          positions[3u * ket_atom + 2u]};
        const std::int64_t ket_shell_begin = basis.atom_shell_offsets[ket_atom];
        const std::int64_t ket_shell_end = basis.atom_shell_offsets[ket_atom + 1u];
        const bool same_atom = (bra_atom == ket_atom);
        const std::array<double, 3> base_vec =
            same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                      : cell.fractional_to_cartesian(
                            cell.minimum_image_fractional_difference(r_ket, r_bra));

        for (std::int32_t nx = -bounds[0]; nx <= bounds[0]; ++nx) {
          for (std::int32_t ny = -bounds[1]; ny <= bounds[1]; ++ny) {
            for (std::int32_t nz = -bounds[2]; nz <= bounds[2]; ++nz) {
              const bool is_onsite = same_atom && nx == 0 && ny == 0 && nz == 0;
              const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double vec[3]{base_vec[0] + tvec[0], base_vec[1] + tvec[1],
                                  base_vec[2] + tvec[2]};
              const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
              if (r2 > max_int_cut_sq) continue;
              const double distance = is_onsite ? 0.0 : std::sqrt(r2);
              const bool need_pair_grad =
                  !is_onsite && ((need_forces && !same_atom) || need_stress);

              for (std::int64_t bra_shell = bra_shell_begin; bra_shell < bra_shell_end;
                   ++bra_shell) {
                const std::size_t bs = static_cast<std::size_t>(bra_shell);
                const std::size_t bra_count =
                    2u * static_cast<std::size_t>(basis.angular_momenta[bs]) + 1u;
                const std::size_t bra_orb =
                    static_cast<std::size_t>(basis.shell_orbital_offsets[bs]);

                for (std::int64_t ket_shell = ket_shell_begin; ket_shell < ket_shell_end;
                     ++ket_shell) {
                  const std::size_t ks = static_cast<std::size_t>(ket_shell);
                  const std::size_t ket_count =
                      2u * static_cast<std::size_t>(basis.angular_momenta[ks]) + 1u;
                  const std::size_t ket_orb =
                      static_cast<std::size_t>(basis.shell_orbital_offsets[ks]);
                  const std::size_t block_size = bra_count * ket_count;

                  if (need_pair_grad) {
                    integral_kernels.multipole_gradient_shell_pair(
                        basis, bs, ks, vec, integrals.integral_cutoff, &scratch);
                  } else {
                    common::evaluate_shell_pair_sdq_cpu(basis, bs, ks, vec,
                                                        integrals.integral_cutoff, scratch);
                  }

                  generated::Gfn2H0PairInput h0_in{};
                  h0_in.first_shell_level = h0.shell_levels[bs];
                  h0_in.second_shell_level = h0.shell_levels[ks];
                  h0_in.first_cn_scale = h0.shell_coordination_scale[bs];
                  h0_in.second_cn_scale = h0.shell_coordination_scale[ks];
                  h0_in.first_cn = coordination_numbers[bra_atom];
                  h0_in.second_cn = coordination_numbers[ket_atom];
                  double h0_factor = 0.0;
                  bool h0_ok = false;
                  if (is_onsite) {
                    h0_ok = generated::evaluate_gfn2_h0_onsite_factor(h0_in, h0_factor);
                  } else {
                    h0_in.first_radius = h0.atomic_radii[bra_atom];
                    h0_in.second_radius = h0.atomic_radii[ket_atom];
                    h0_in.first_polynomial = h0.shell_polynomial[bs];
                    h0_in.second_polynomial = h0.shell_polynomial[ks];
                    h0_in.pair_scale = h0.shell_pair_scale[bs * nsh + ks];
                    h0_in.distance = distance;
                    h0_ok = generated::evaluate_gfn2_h0_offsite_factor(h0_in, h0_factor);
                  }
                  if (!h0_ok || !std::isfinite(h0_factor)) {
                    error = "periodic GFN2 H0 gradient factor arithmetic failed";
                    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
                  }

                  double block_weight = 0.0;
                  for (std::size_t ba = 0; ba < bra_count; ++ba) {
                    for (std::size_t ka = 0; ka < ket_count; ++ka) {
                      const std::size_t block_idx = ba * ket_count + ka;
                      const std::size_t mat_idx = (bra_orb + ba) * norb + (ket_orb + ka);
                      block_weight += wavefunction.density[mat_idx] * scratch.spherical[block_idx];
                    }
                  }

                  generated::Gfn2H0PairAdjoint h0_adj{};
                  const bool adj_ok =
                      is_onsite
                          ? generated::evaluate_gfn2_h0_onsite_vjp(block_weight, h0_in, h0_adj)
                          : generated::evaluate_gfn2_h0_offsite_vjp(block_weight, h0_in, h0_adj);
                  if (!adj_ok) {
                    error = "periodic GFN2 H0 VJP arithmetic failed";
                    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
                  }
                  dE_dcn[bra_atom] += h0_adj.first_cn;
                  dE_dcn[ket_atom] += h0_adj.second_cn;

                  if (need_pair_grad) {
                    const double h0_r_scale = h0_adj.distance / distance;
                    double pair_grad[3]{h0_r_scale * vec[0], h0_r_scale * vec[1],
                                        h0_r_scale * vec[2]};
                    const double v_avg = 0.5 * (v_tot_sh[bs] + v_tot_sh[ks]);
                    const double* vd_ket = dipole_potential_scratch.data() + ket_atom * 3u;
                    const double* vQ_ket = quadrupole_potential_scratch.data() + ket_atom * 6u;

                    for (std::size_t ba = 0; ba < bra_count; ++ba) {
                      for (std::size_t ka = 0; ka < ket_count; ++ka) {
                        const std::size_t block_idx = ba * ket_count + ka;
                        const std::size_t mat_idx = (bra_orb + ba) * norb + (ket_orb + ka);
                        const double p_ij = wavefunction.density[mat_idx];
                        const double w_ij = wavefunction.energy_weighted_density[mat_idx];
                        const double s_adj = -w_ij + p_ij * (h0_factor - v_avg);

                        for (std::size_t coord = 0; coord < 3u; ++coord) {
                          double dg =
                              s_adj * scratch.spherical_gradient[coord * block_size + block_idx];
                          const double* mp_grad =
                              scratch.spherical_multipole_gradient.data() +
                              coord * common::kIntegralMultipoleComponents * block_size;
                          for (std::size_t c = 0; c < 3u; ++c) {
                            dg -= p_ij * vd_ket[c] * mp_grad[c * block_size + block_idx];
                          }
                          for (std::size_t c = 0; c < 6u; ++c) {
                            dg -= p_ij * vQ_ket[c] * mp_grad[(c + 3u) * block_size + block_idx];
                          }
                          pair_grad[coord] += dg;
                        }
                      }
                    }

                    if (need_forces && !same_atom) {
                      for (std::size_t coord = 0; coord < 3u; ++coord) {
                        grad[3u * ket_atom + coord] += pair_grad[coord];
                        grad[3u * bra_atom + coord] -= pair_grad[coord];
                      }
                    }
                    if (need_stress) {
                      add_virial_outer(pair_grad, vec, 1.0);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. Periodic ES2 Ewald + smooth Wigner-Seitz short-range Klopman-Ohno.
  // -------------------------------------------------------------------------
  {
    const double alpha = ewald_alpha_es2;
    const double vol = cell.volume();
    const auto& dnorms = cell.direct_norms();
    const double cell_half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
    const double dir_cut = search_ewald_cutoff(
        [alpha](double d) { return ewald_dir_term(d, alpha, false); }, kEwaldEs2Tolerance);
    const double rec_cut =
        search_ewald_cutoff([alpha, vol](double g) { return ewald_rec_term(g, alpha, vol, false); },
                            kEwaldEs2Tolerance);

    std::vector<LatticeTranslation> dtrans;
    std::vector<ReciprocalVector> rtrans;
    if (!cell.enumerate_lattice_translations(dir_cut + cell_half_diag,
                                             core::kDefaultMaxLatticeImages, true, dtrans, error) ||
        !cell.enumerate_reciprocal_vectors(rec_cut, core::kDefaultMaxLatticeImages, rtrans,
                                           error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    const double rec_prefactor = 4.0 * kPi / vol;
    const double inv_4alpha2 = 0.25 / (alpha * alpha);
    const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;
    const double bg_ewald_deriv = kPi / (vol * alpha * alpha);
    const std::vector<HalfReciprocal> half_g =
        build_half_reciprocals(rtrans, rec_prefactor, inv_4alpha2);

    // O(nat * ng) structure-factor reciprocal ES2 forces and virial (algebraically
    // identical to the O(nat^2 * ng) pairwise reciprocal Ewald sum).
    if (!half_g.empty() && (need_forces || need_stress)) {
      std::vector<double> cos_buf(nat);
      std::vector<double> sin_buf(nat);
      for (const auto& hg : half_g) {
        const auto& g = hg.vector;
        const double g2 = hg.norm_squared;
        const double wg = hg.weight;
        double cq = 0.0;
        double sq = 0.0;
        for (std::size_t i = 0; i < nat; ++i) {
          const double gr = g[0] * positions[3u * i] + g[1] * positions[3u * i + 1u] +
                            g[2] * positions[3u * i + 2u];
          const double cv = std::cos(gr);
          const double sv = std::sin(gr);
          cos_buf[i] = cv;
          sin_buf[i] = sv;
          const double qi = wavefunction.qat[i];
          cq += qi * cv;
          sq += qi * sv;
        }
        if (need_forces) {
          for (std::size_t i = 0; i < nat; ++i) {
            const double fac = -wg * wavefunction.qat[i] * (sin_buf[i] * cq - cos_buf[i] * sq);
            grad[3u * i + 0u] += fac * g[0];
            grad[3u * i + 1u] += fac * g[1];
            grad[3u * i + 2u] += fac * g[2];
          }
        }
        if (need_stress) {
          const double rec_scalar = 0.5 * wg * (cq * cq + sq * sq);
          const double g_factor = 2.0 * (1.0 / g2 + inv_4alpha2);
          virial[0] += rec_scalar * (-1.0 + g_factor * g[0] * g[0]);
          virial[1] += rec_scalar * (g_factor * g[0] * g[1]);
          virial[2] += rec_scalar * (g_factor * g[0] * g[2]);
          virial[3] += rec_scalar * (g_factor * g[1] * g[0]);
          virial[4] += rec_scalar * (-1.0 + g_factor * g[1] * g[1]);
          virial[5] += rec_scalar * (g_factor * g[1] * g[2]);
          virial[6] += rec_scalar * (g_factor * g[2] * g[0]);
          virial[7] += rec_scalar * (g_factor * g[2] * g[1]);
          virial[8] += rec_scalar * (-1.0 + g_factor * g[2] * g[2]);
        }
      }
    }

    std::vector<WignerSeitzImage> ws_images;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const std::int64_t sh_i_begin = basis.atom_shell_offsets[i];
      const std::int64_t sh_i_end = basis.atom_shell_offsets[i + 1u];
      const double qi = wavefunction.qat[i];

      const std::size_t j_end = need_stress ? (i + 1u) : i;
      for (std::size_t j = 0; j < j_end; ++j) {
        const bool same_atom = (i == j);
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const std::int64_t sh_j_begin = basis.atom_shell_offsets[j];
        const std::int64_t sh_j_end = basis.atom_shell_offsets[j + 1u];
        const double qj = wavefunction.qat[j];
        const double pair_weight = same_atom ? 0.5 : 1.0;
        const double qiqj_w = pair_weight * qi * qj;

        std::array<double, 3> ewald_vec{0.0, 0.0, 0.0};
        if (!same_atom) {
          if (!cell.wigner_seitz_images(ri, rj, /*exclude_zero=*/false,
                                        core::kDefaultWignerSeitzToleranceBohr2, ws_images,
                                        error)) {
            return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          }
          ewald_vec = ws_images.front().vector;
        }

        std::array<double, 3> ewald_grad{0.0, 0.0, 0.0};
        for (const auto& t : dtrans) {
          const double vx = ewald_vec[0] + t.vector[0];
          const double vy = ewald_vec[1] + t.vector[1];
          const double vz = ewald_vec[2] + t.vector[2];
          const double r2 = vx * vx + vy * vy + vz * vz;
          const double r = std::sqrt(r2);
          if (r < kEwaldZeroDistanceEps || r > dir_cut) continue;
          const double arg = alpha * r;
          const double fac =
              -(std::erfc(arg) + two_alpha_over_sqrtpi * r * std::exp(-arg * arg)) / (r2 * r);
          if (need_forces && !same_atom) {
            ewald_grad[0] += fac * vx;
            ewald_grad[1] += fac * vy;
            ewald_grad[2] += fac * vz;
          }
          if (need_stress) {
            add_virial_radial(vx, vy, vz, qiqj_w * fac);
          }
        }
        if (need_stress) {
          const double bg_term = qiqj_w * bg_ewald_deriv;
          virial[0] += bg_term;
          virial[4] += bg_term;
          virial[8] += bg_term;
        }

        if (!same_atom) {
          std::array<double, 3> pair_grad{qi * qj * ewald_grad[0], qi * qj * ewald_grad[1],
                                          qi * qj * ewald_grad[2]};

          for (std::int64_t si = sh_i_begin; si < sh_i_end; ++si) {
            const auto si_u = static_cast<std::size_t>(si);
            const double qsi = wavefunction.qsh[si_u];
            const double gamma_i = es2.shell_hardness()[si_u];
            for (std::int64_t sj = sh_j_begin; sj < sh_j_end; ++sj) {
              const auto sj_u = static_cast<std::size_t>(sj);
              const double qsj = wavefunction.qsh[sj_u];
              const double qprod = qsi * qsj;
              const double gamma_j = es2.shell_hardness()[sj_u];
              const double gam = 0.5 * (gamma_i + gamma_j);
              const double inv_gam2 = 1.0 / (gam * gam);

              for (const auto& img : ws_images) {
                const double r2 = img.norm_squared;
                const double r = std::sqrt(r2);
                if (r < kEwaldZeroDistanceEps) continue;
                const double ko_denom = r2 + inv_gam2;
                const double ko = 1.0 / std::sqrt(ko_denom);
                const double f_val = ko - 1.0 / r;
                const double df_dr_over_r = 1.0 / (r2 * r) - ko / ko_denom;
                if (need_forces) {
                  for (int c = 0; c < 3; ++c) {
                    pair_grad[c] += qprod * (img.weight * df_dr_over_r * img.vector[c] +
                                             f_val * img.weight_gradient[c]);
                  }
                }
                if (need_stress) {
                  add_virial_radial(img.vector[0], img.vector[1], img.vector[2],
                                    qprod * img.weight * df_dr_over_r);
                  for (std::size_t k = 0; k < 9u; ++k) {
                    virial[k] += qprod * f_val * img.weight_strain[k];
                  }
                }
              }
            }
          }

          if (need_forces) {
            for (int c = 0; c < 3; ++c) {
              grad[3u * i + c] += pair_grad[c];
              grad[3u * j + c] -= pair_grad[c];
            }
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Periodic AES2 multipole Ewald + damping + CN-radius gradient & virial.
  // -------------------------------------------------------------------------
  {
    std::vector<double> mrad(nat, 0.0);
    std::vector<double> dmrad_dcn(nat, 0.0);
    for (std::size_t i = 0; i < nat; ++i) {
      const double arg = parameters::gfn2::kGlobal.multipole_kexp *
                         (coordination_numbers[i] - aes2.multipole_valence_cn()[i] -
                          parameters::gfn2::kGlobal.multipole_shift);
      const double logistic =
          arg >= 0.0 ? 1.0 / (1.0 + std::exp(-arg)) : std::exp(arg) / (1.0 + std::exp(arg));
      const double span = parameters::gfn2::kGlobal.multipole_rmax - aes2.multipole_radius()[i];
      mrad[i] = aes2.multipole_radius()[i] + span * logistic;
      dmrad_dcn[i] = span * parameters::gfn2::kGlobal.multipole_kexp * logistic * (1.0 - logistic);
    }

    const double alpha = ewald_alpha_aes2;
    const double vol = cell.volume();
    const auto& dnorms = cell.direct_norms();
    const double cell_half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
    const double ewald_dir_cut = search_ewald_cutoff(
        [alpha](double d) { return ewald_dir_term(d, alpha, true); }, kEwaldAes2Tolerance);
    const double rec_cut =
        search_ewald_cutoff([alpha, vol](double g) { return ewald_rec_term(g, alpha, vol, true); },
                            kEwaldAes2Tolerance);
    const double damp_dir_cut = std::max(ewald_dir_cut, kAes2DampingCutoffBohr);
    const double damp_dir_cut_sq = damp_dir_cut * damp_dir_cut;
    const double ewald_dir_cut_sq = (ewald_dir_cut + 2.0) * (ewald_dir_cut + 2.0);

    std::vector<LatticeTranslation> dtrans_damp;
    std::vector<ReciprocalVector> rtrans;
    if (!cell.enumerate_lattice_translations(damp_dir_cut + cell_half_diag,
                                             core::kDefaultMaxLatticeImages, true, dtrans_damp,
                                             error) ||
        !cell.enumerate_reciprocal_vectors(rec_cut, core::kDefaultMaxLatticeImages, rtrans,
                                           error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    const double rec_prefactor = 4.0 * kPi / vol;
    const double inv_4alpha2 = 0.25 / (alpha * alpha);
    const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;
    const std::vector<HalfReciprocal> half_g =
        build_half_reciprocals(rtrans, rec_prefactor, inv_4alpha2);

    // O(nat * ng) structure-factor reciprocal AES2 forces and virial.
    // Reciprocal terms are identical across Wigner-Seitz images (G.T = 2*pi*m),
    // so they cancel identically against sum_img weight_gradient == 0 and
    // sum_img weight_strain == 0 and lift completely out of the (i, j) pair loop.
    if (!half_g.empty() && (need_forces || need_stress)) {
      std::vector<double> cos_buf(nat);
      std::vector<double> sin_buf(nat);
      std::vector<double> gd_buf(nat);
      std::vector<double> gQg_buf(nat);
      for (const auto& hg : half_g) {
        const auto& g = hg.vector;
        const double g2 = hg.norm_squared;
        const double wg = hg.weight;
        double cq = 0.0, sq = 0.0;
        double cd = 0.0, sd = 0.0;
        double cQ = 0.0, sQ = 0.0;
        std::array<double, 3> c_db{0.0, 0.0, 0.0};
        std::array<double, 3> s_db{0.0, 0.0, 0.0};
        std::array<double, 3> c_Qgb{0.0, 0.0, 0.0};
        std::array<double, 3> s_Qgb{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < nat; ++i) {
          const double gr = g[0] * positions[3u * i] + g[1] * positions[3u * i + 1u] +
                            g[2] * positions[3u * i + 2u];
          const double cv = std::cos(gr);
          const double sv = std::sin(gr);
          cos_buf[i] = cv;
          sin_buf[i] = sv;
          const double qi = wavefunction.qat[i];
          const double* di = wavefunction.dipole + i * 3u;
          const double* Qi = wavefunction.quadrupole + i * 6u;
          const double gdi = g[0] * di[0] + g[1] * di[1] + g[2] * di[2];
          const double Qg0 = Qi[0] * g[0] + Qi[1] * g[1] + Qi[3] * g[2];
          const double Qg1 = Qi[1] * g[0] + Qi[2] * g[1] + Qi[4] * g[2];
          const double Qg2 = Qi[3] * g[0] + Qi[4] * g[1] + Qi[5] * g[2];
          const double gQgi = g[0] * Qg0 + g[1] * Qg1 + g[2] * Qg2;
          gd_buf[i] = gdi;
          gQg_buf[i] = gQgi;
          cq += qi * cv;
          sq += qi * sv;
          cd += gdi * cv;
          sd += gdi * sv;
          cQ += gQgi * cv;
          sQ += gQgi * sv;
          if (need_stress) {
            c_db[0] += di[0] * cv;
            c_db[1] += di[1] * cv;
            c_db[2] += di[2] * cv;
            s_db[0] += di[0] * sv;
            s_db[1] += di[1] * sv;
            s_db[2] += di[2] * sv;
            c_Qgb[0] += Qg0 * cv;
            c_Qgb[1] += Qg1 * cv;
            c_Qgb[2] += Qg2 * cv;
            s_Qgb[0] += Qg0 * sv;
            s_Qgb[1] += Qg1 * sv;
            s_Qgb[2] += Qg2 * sv;
          }
        }
        if (need_forces) {
          const double cd_minus_sQ3 = cd - sQ / 3.0;
          const double sd_plus_cQ3 = sd + cQ / 3.0;
          const double sd_minus_cq = sd - cq;
          const double cd_plus_sq = cd + sq;
          for (std::size_t i = 0; i < nat; ++i) {
            const double cv = cos_buf[i];
            const double sv = sin_buf[i];
            const double qi = wavefunction.qat[i];
            const double dE_dphi = qi * (cv * cd_minus_sQ3 + sv * sd_plus_cQ3) +
                                   gd_buf[i] * (cv * sd_minus_cq - sv * cd_plus_sq) +
                                   (gQg_buf[i] / 3.0) * (sv * cq - cv * sq);
            const double fac = wg * dE_dphi;
            grad[3u * i + 0u] += fac * g[0];
            grad[3u * i + 1u] += fac * g[1];
            grad[3u * i + 2u] += fac * g[2];
          }
        }
        if (need_stress) {
          const double e_rec_total =
              wg * ((sq * cd - cq * sd) + 0.5 * (cd * cd + sd * sd) - (cq * cQ + sq * sQ) / 3.0);
          const double g_factor = 2.0 * (1.0 / g2 + inv_4alpha2);
          virial[0] += e_rec_total * (-1.0 + g_factor * g[0] * g[0]);
          virial[1] += e_rec_total * (g_factor * g[0] * g[1]);
          virial[2] += e_rec_total * (g_factor * g[0] * g[2]);
          virial[3] += e_rec_total * (g_factor * g[1] * g[0]);
          virial[4] += e_rec_total * (-1.0 + g_factor * g[1] * g[1]);
          virial[5] += e_rec_total * (g_factor * g[1] * g[2]);
          virial[6] += e_rec_total * (g_factor * g[2] * g[0]);
          virial[7] += e_rec_total * (g_factor * g[2] * g[1]);
          virial[8] += e_rec_total * (-1.0 + g_factor * g[2] * g[2]);

          double dA_dG[3];
          for (int b = 0; b < 3; ++b) {
            dA_dG[b] = wg * ((sq + cd) * c_db[static_cast<std::size_t>(b)] +
                             (sd - cq) * s_db[static_cast<std::size_t>(b)] -
                             (2.0 / 3.0) * (cq * c_Qgb[static_cast<std::size_t>(b)] +
                                            sq * s_Qgb[static_cast<std::size_t>(b)]));
          }
          for (int a = 0; a < 3; ++a) {
            const double neg_ga = -g[static_cast<std::size_t>(a)];
            virial[static_cast<std::size_t>(3 * a + 0)] += neg_ga * dA_dG[0];
            virial[static_cast<std::size_t>(3 * a + 1)] += neg_ga * dA_dG[1];
            virial[static_cast<std::size_t>(3 * a + 2)] += neg_ga * dA_dG[2];
          }
        }
      }
    }

    std::vector<WignerSeitzImage> ws_images;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const double qi = wavefunction.qat[i];
      const double* di = wavefunction.dipole + i * 3u;
      const double* Qi = wavefunction.quadrupole + i * 6u;

      for (std::size_t j = 0; j <= i; ++j) {
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const bool same_atom = (i == j);
        const double qj = wavefunction.qat[j];
        const double* dj = wavefunction.dipole + j * 3u;
        const double* Qj = wavefunction.quadrupole + j * 6u;
        const double rho = 0.5 * (mrad[i] + mrad[j]);

        // Effective multipole combinations for unordered pair (i >= j):
        //   E_sd = p . m_sd,  E_dd = dd_scale * (di^T M_dd dj),  E_sq = Q_eff : m_sq.
        const double dd_scale = same_atom ? 0.5 : 1.0;
        const std::array<double, 3> p_sd =
            same_atom ? std::array<double, 3>{0.0, 0.0, 0.0}
                      : std::array<double, 3>{qi * dj[0] - qj * di[0], qi * dj[1] - qj * di[1],
                                              qi * dj[2] - qj * di[2]};
        const double dd_dot = dd_scale * (di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2]);
        std::array<double, 6> Q_eff{};
        for (std::size_t c = 0; c < 6u; ++c) {
          Q_eff[c] = same_atom ? (qi * Qi[c]) : (qi * Qj[c] + qj * Qi[c]);
        }
        const double tr_Q_eff = Q_eff[0] + Q_eff[2] + Q_eff[5];

        if (!same_atom) {
          if (!cell.wigner_seitz_images(ri, rj, /*exclude_zero=*/false,
                                        core::kDefaultWignerSeitzToleranceBohr2, ws_images,
                                        error)) {
            return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          }
        }

        const std::size_t n_ws = same_atom ? 1u : ws_images.size();
        const bool need_ws_weight_deriv = (!same_atom && n_ws > 1u);
        double dE_drho = 0.0;
        std::array<double, 3> pair_grad{0.0, 0.0, 0.0};

        for (std::size_t img_idx = 0; img_idx < n_ws; ++img_idx) {
          const double w = same_atom ? 1.0 : ws_images[img_idx].weight;
          const std::array<double, 3> base =
              same_atom ? std::array<double, 3>{0.0, 0.0, 0.0} : ws_images[img_idx].vector;
          double e_img = 0.0;
          std::array<double, 3> g_img{0.0, 0.0, 0.0};

          // Direct-space gradient, virial, and rho derivative.
          for (const auto& t : dtrans_damp) {
            const double vx = base[0] + t.vector[0];
            const double vy = base[1] + t.vector[1];
            const double vz = base[2] + t.vector[2];
            const double r2 = vx * vx + vy * vy + vz * vz;
            if (r2 < kEwaldZeroDistanceEps * kEwaldZeroDistanceEps || r2 > damp_dir_cut_sq) {
              continue;
            }
            const double r = std::sqrt(r2);
            const double g1 = 1.0 / r;
            const double g2 = g1 * g1;
            const double g3 = g2 * g1;
            const double g4 = g2 * g2;
            const double g5 = g3 * g2;
            const double g6 = g3 * g3;
            const double g7 = g5 * g2;

            const double rr = rho * g1;
            const double rr2 = rr * rr;
            const double rr3 = rr2 * rr;
            const double rr4 = rr2 * rr2;
            const double denom3 = 1.0 + 6.0 * rr3;
            const double denom5 = 1.0 + 6.0 * rr4;
            const double dm3 = -6.0 * rr3 / denom3;
            const double dm5 = -6.0 * rr4 / denom5;
            const double d_dm3_drho = -18.0 * rr2 * g1 / (denom3 * denom3);
            const double d_dm5_drho = -24.0 * rr3 * g1 / (denom5 * denom5);

            const double v_dot_p = same_atom ? 0.0 : (vx * p_sd[0] + vy * p_sd[1] + vz * p_sd[2]);
            const double v_dot_di = vx * di[0] + vy * di[1] + vz * di[2];
            const double v_dot_dj = vx * dj[0] + vy * dj[1] + vz * dj[2];
            const double Qv_x = Q_eff[0] * vx + Q_eff[1] * vy + Q_eff[3] * vz;
            const double Qv_y = Q_eff[1] * vx + Q_eff[2] * vy + Q_eff[4] * vz;
            const double Qv_z = Q_eff[3] * vx + Q_eff[4] * vy + Q_eff[5] * vz;
            const double vQv = vx * Qv_x + vy * Qv_y + vz * Qv_z;

            // Derivative w.r.t. rho (contributes for BOTH distinct and same-atom pairs).
            const double dd_v_term = -3.0 * dd_scale * v_dot_di * v_dot_dj;
            dE_drho += w * ((same_atom ? 0.0 : d_dm3_drho * g3 * v_dot_p) +
                            d_dm5_drho * (g3 * (dd_dot - tr_Q_eff / 3.0) + g5 * (dd_v_term + vQv)));

            if ((need_forces && !same_atom) || need_stress) {
              double ew3 = 0.0;
              double ew5 = 0.0;
              double ew7 = 0.0;
              if (r2 <= ewald_dir_cut_sq) {
                const double arg = alpha * r;
                const double arg2 = arg * arg;
                const double erfc_val = std::erfc(arg);
                const double exp_term = two_alpha_over_sqrtpi * r * std::exp(-arg2);
                ew3 = (erfc_val + exp_term) * g3;
                ew5 = (erfc_val + exp_term * (1.0 + (2.0 / 3.0) * arg2)) * g5;
                ew7 = (erfc_val +
                       exp_term * (1.0 + (2.0 / 3.0) * arg2 + (4.0 / 15.0) * arg2 * arg2)) *
                      g7;
              }
              const double k3_tot = dm3 * g3 + ew3;
              const double k3_dd = dm5 * g3 + ew3;
              const double k5_tot = dm5 * g5 + ew5;

              const double d_dm3_dr = 18.0 * rr3 * g1 / (denom3 * denom3);
              const double d_dm5_dr = 24.0 * rr4 * g1 / (denom5 * denom5);
              const double dk3_tot_over_r = d_dm3_dr * g4 - 3.0 * dm3 * g5 - 3.0 * ew5;
              const double dk3_dd_over_r = d_dm5_dr * g4 - 3.0 * dm5 * g5 - 3.0 * ew5;
              const double dk5_tot_over_r = d_dm5_dr * g6 - 5.0 * dm5 * g7 - 5.0 * ew7;

              const double rad_coeff = (same_atom ? 0.0 : dk3_tot_over_r * v_dot_p) +
                                       dk3_dd_over_r * (dd_dot - tr_Q_eff / 3.0) +
                                       dk5_tot_over_r * (dd_v_term + vQv);

              const double g_dir[3]{
                  rad_coeff * vx + (same_atom ? 0.0 : k3_tot * p_sd[0]) -
                      3.0 * dd_scale * k5_tot * (v_dot_dj * di[0] + v_dot_di * dj[0]) +
                      2.0 * k5_tot * Qv_x,
                  rad_coeff * vy + (same_atom ? 0.0 : k3_tot * p_sd[1]) -
                      3.0 * dd_scale * k5_tot * (v_dot_dj * di[1] + v_dot_di * dj[1]) +
                      2.0 * k5_tot * Qv_y,
                  rad_coeff * vz + (same_atom ? 0.0 : k3_tot * p_sd[2]) -
                      3.0 * dd_scale * k5_tot * (v_dot_dj * di[2] + v_dot_di * dj[2]) +
                      2.0 * k5_tot * Qv_z};

              if (need_forces && !same_atom) {
                g_img[0] += g_dir[0];
                g_img[1] += g_dir[1];
                g_img[2] += g_dir[2];
              }
              if (need_stress) {
                const double v_dir[3]{vx, vy, vz};
                add_virial_outer(g_dir, v_dir, w);
              }

              if (need_ws_weight_deriv) {
                e_img += k3_tot * v_dot_p + k3_dd * (dd_dot - tr_Q_eff / 3.0) +
                         k5_tot * (dd_v_term + vQv);
              }
            }
          }

          if (!same_atom) {
            if (need_forces) {
              for (int c = 0; c < 3; ++c) {
                pair_grad[c] += w * g_img[c];
                if (need_ws_weight_deriv) {
                  pair_grad[c] += e_img * ws_images[img_idx].weight_gradient[c];
                }
              }
            }
            if (need_stress && need_ws_weight_deriv) {
              for (std::size_t k = 0; k < 9u; ++k) {
                virial[k] += e_img * ws_images[img_idx].weight_strain[k];
              }
            }
          }
        }

        dE_dcn[i] += 0.5 * dE_drho * dmrad_dcn[i];
        dE_dcn[j] += 0.5 * dE_drho * dmrad_dcn[j];

        if (need_forces && !same_atom) {
          for (int c = 0; c < 3; ++c) {
            grad[3u * i + c] += pair_grad[c];
            grad[3u * j + c] -= pair_grad[c];
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 5. Chain-rule GFN2 dE/dCN (from H0 + AES2) through periodic CN (j <= i).
  // -------------------------------------------------------------------------
  {
    std::array<std::int32_t, 3> cn_bounds{};
    if (!cell.direct_search_bounds(kCnCutoffBohr, 0.5, cn_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    constexpr double cn_cut_sq = kCnCutoffBohr * kCnCutoffBohr;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const std::size_t j_end = need_stress ? (i + 1u) : i;
      for (std::size_t j = 0; j < j_end; ++j) {
        const bool same_atom = (i == j);
        const double cn_weight = same_atom ? dE_dcn[i] : (dE_dcn[i] + dE_dcn[j]);
        if (cn_weight == 0.0) continue;
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const double rad_sum = coordination.covalent_radius[i] + coordination.covalent_radius[j];
        const std::array<double, 3> base_vec =
            same_atom
                ? std::array<double, 3>{0.0, 0.0, 0.0}
                : cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(ri, rj));

        for (std::int32_t nx = -cn_bounds[0]; nx <= cn_bounds[0]; ++nx) {
          for (std::int32_t ny = -cn_bounds[1]; ny <= cn_bounds[1]; ++ny) {
            for (std::int32_t nz = -cn_bounds[2]; nz <= cn_bounds[2]; ++nz) {
              if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
              const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double dx = base_vec[0] + tvec[0];
              const double dy = base_vec[1] + tvec[1];
              const double dz = base_vec[2] + tvec[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              if (r2 > cn_cut_sq || r2 < kMinimumDistanceSquared) continue;
              const double r = std::sqrt(r2);
              generated::Gfn2CoordinationPairResult pair{};
              if (!generated::evaluate_gfn2_coordination_pair(r, rad_sum, pair)) {
                error = "periodic GFN2 CN gradient evaluation failed";
                return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
              }
              const double scale = cn_weight * pair.distance_derivative / r;
              if (need_forces && !same_atom) {
                grad[3u * i] += scale * dx;
                grad[3u * i + 1u] += scale * dy;
                grad[3u * i + 2u] += scale * dz;
                grad[3u * j] -= scale * dx;
                grad[3u * j + 1u] -= scale * dy;
                grad[3u * j + 2u] -= scale * dz;
              }
              if (need_stress) {
                add_virial_radial(dx, dy, dz, scale);
              }
            }
          }
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 6. Periodic D4 two-body & non-SCC ATM gradient/virial + D4 CN chain rule.
  // -------------------------------------------------------------------------
  {
    const auto d4_params = d4_shared::gfn2_d4_parameters();
    const auto d4_tables = d4_shared::gfn2_d4_host_tables();
    std::vector<double> dE_dd4cn(nat, 0.0);

    // 6a. Two-body weights at converged qat -> C6(i,j) and dE/d(d4_cn).
    d4_shared::prepare_d4_cached_weights(
        static_cast<int>(nat), key.atomic_numbers.data(), d4_cn.data(), wavefunction.qat, d4_params,
        d4_tables, d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());

    std::vector<double> c6_scc(nat * nat, 0.0);
    for (std::size_t i = 0; i < nat; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const auto coeff = d4_shared::d4_cached_pair_coefficient(
            static_cast<int>(i), static_cast<int>(j), key.atomic_numbers.data(), d4_tables,
            d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());
        c6_scc[i * nat + j] = coeff.c6;
        c6_scc[j * nat + i] = coeff.c6;
        const double damp = d4_pair_damping[i * nat + j];
        if (i == j) {
          dE_dd4cn[i] -= coeff.first_cn * damp;
        } else {
          dE_dd4cn[i] -= coeff.first_cn * damp;
          dE_dd4cn[j] -= coeff.second_cn * damp;
        }
      }
    }

    // Two-body geometric gradient and virial (j <= i).
    std::array<std::int32_t, 3> d4_bounds{};
    if (!cell.direct_search_bounds(kD4TwoBodyCutoffBohr, 0.5, d4_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    constexpr double two_body_cut_sq = kD4TwoBodyCutoffBohr * kD4TwoBodyCutoffBohr;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const auto& elem_i = d4_tables.elements[key.atomic_numbers[i] - 1];
      const std::size_t j_end = need_stress ? (i + 1u) : i;
      for (std::size_t j = 0; j < j_end; ++j) {
        const bool same_atom = (i == j);
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const auto& elem_j = d4_tables.elements[key.atomic_numbers[j] - 1];
        const double rrij = d4_math::pair_rr(elem_i, elem_j);
        const double damp_r0 = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);
        const double c6_ij = c6_scc[i * nat + j];
        const double pair_weight = same_atom ? 0.5 : 1.0;
        const std::array<double, 3> base_vec =
            same_atom
                ? std::array<double, 3>{0.0, 0.0, 0.0}
                : cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(ri, rj));

        for (std::int32_t nx = -d4_bounds[0]; nx <= d4_bounds[0]; ++nx) {
          for (std::int32_t ny = -d4_bounds[1]; ny <= d4_bounds[1]; ++ny) {
            for (std::int32_t nz = -d4_bounds[2]; nz <= d4_bounds[2]; ++nz) {
              if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
              const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double dx = base_vec[0] + tvec[0];
              const double dy = base_vec[1] + tvec[1];
              const double dz = base_vec[2] + tvec[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              if (r2 > two_body_cut_sq || r2 < kMinimumDistanceSquared) continue;
              const double r = std::sqrt(r2);
              const double w_cut =
                  smooth_outer_cutoff(r, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
              if (w_cut <= 0.0) continue;
              const double dw_dr =
                  smooth_outer_cutoff_derivative(r, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
              const auto damp =
                  d4_math::pair_damping(r2, rrij, damp_r0, d4_params.s6, d4_params.s8);
              const double scale = -c6_ij * (w_cut * damp.derivative + (dw_dr / r) * damp.value);
              if (need_forces && !same_atom) {
                grad[3u * i] += scale * dx;
                grad[3u * i + 1u] += scale * dy;
                grad[3u * i + 2u] += scale * dz;
                grad[3u * j] -= scale * dx;
                grad[3u * j + 1u] -= scale * dy;
                grad[3u * j + 2u] -= scale * dz;
              }
              if (need_stress) {
                add_virial_radial(dx, dy, dz, pair_weight * scale);
              }
            }
          }
        }
      }
    }

    // 6b. Non-SCC q = 0 periodic ATM geometric, virial, and CN gradient.
    // Reuse the single-pass ATM derivatives cached during refresh_periodic_geometry
    // when available for the current geometry generation.
    if (d4_params.s9 > 0.0 && d4_atm_deriv_generation == geometry_generation &&
        (!need_forces || d4_atm_deriv_has_forces) && (!need_stress || d4_atm_deriv_has_stress)) {
      if (need_forces) {
        for (std::size_t idx = 0; idx < 3u * nat; ++idx) {
          grad[idx] += d4_atm_grad[idx];
        }
      }
      if (need_stress) {
        for (std::size_t k = 0; k < 9u; ++k) {
          virial[k] += d4_atm_virial[k];
        }
      }
      for (std::size_t i = 0; i < nat; ++i) {
        dE_dd4cn[i] += d4_atm_dE_dd4cn[i];
      }
    } else if (d4_params.s9 > 0.0) {
      d4_shared::prepare_d4_cached_weights(static_cast<int>(nat), key.atomic_numbers.data(),
                                           d4_cn.data(), /*charges=*/nullptr, d4_params, d4_tables,
                                           d4_weights.data(), d4_weight_cn_derivs.data(),
                                           d4_weight_q_derivs.data());
      std::vector<d4_shared::D4CachedPairCoefficient> c6_zero_mat(nat * nat);
      std::vector<double> r0_mat(nat * nat, 0.0);
      for (std::size_t i = 0; i < nat; ++i) {
        const auto& elem_i = d4_tables.elements[key.atomic_numbers[i] - 1];
        for (std::size_t j = 0; j < nat; ++j) {
          const auto& elem_j = d4_tables.elements[key.atomic_numbers[j] - 1];
          c6_zero_mat[i * nat + j] = d4_shared::d4_cached_pair_coefficient(
              static_cast<int>(i), static_cast<int>(j), key.atomic_numbers.data(), d4_tables,
              d4_weights.data(), d4_weight_cn_derivs.data(), d4_weight_q_derivs.data());
          r0_mat[i * nat + j] = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);
        }
      }

      std::array<std::int32_t, 3> atm_bounds{};
      if (!cell.direct_search_bounds(kD4AtmCutoffBohr, 0.5, atm_bounds, error)) {
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
      constexpr double atm_cut_sq = kD4AtmCutoffBohr * kD4AtmCutoffBohr;

      struct AtmNeighbor {
        std::size_t atom;
        double dx;
        double dy;
        double dz;
        double r2;
        double r;
        double w_cut;
        double dw_over_r;
      };
      std::vector<AtmNeighbor> neighbors;

      for (std::size_t i = 0; i < nat; ++i) {
        neighbors.clear();
        const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                       positions[3u * i + 2u]};
        for (std::size_t j = 0; j < nat; ++j) {
          const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                         positions[3u * j + 2u]};
          const bool same_atom = (i == j);
          const std::array<double, 3> base_vec =
              same_atom
                  ? std::array<double, 3>{0.0, 0.0, 0.0}
                  : cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(rj, ri));
          for (std::int32_t nx = -atm_bounds[0]; nx <= atm_bounds[0]; ++nx) {
            for (std::int32_t ny = -atm_bounds[1]; ny <= atm_bounds[1]; ++ny) {
              for (std::int32_t nz = -atm_bounds[2]; nz <= atm_bounds[2]; ++nz) {
                if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
                const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                    {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
                const double dx = base_vec[0] + tvec[0];
                const double dy = base_vec[1] + tvec[1];
                const double dz = base_vec[2] + tvec[2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= atm_cut_sq && r2 >= kMinimumDistanceSquared) {
                  const double r = std::sqrt(r2);
                  const double w =
                      smooth_outer_cutoff(r, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
                  if (w > 0.0) {
                    const double dw = smooth_outer_cutoff_derivative(r, kD4AtmCutoffBohr,
                                                                     kD4CutoffSwitchWidthBohr);
                    neighbors.push_back({j, dx, dy, dz, r2, r, w, dw / r});
                  }
                }
              }
            }
          }
        }

        constexpr double kThird = 1.0 / 3.0;
        for (std::size_t p = 0; p < neighbors.size(); ++p) {
          const auto& np = neighbors[p];
          const auto& cip = c6_zero_mat[i * nat + np.atom];
          const double r0_ip = r0_mat[i * nat + np.atom];
          for (std::size_t q = p + 1u; q < neighbors.size(); ++q) {
            const auto& nq = neighbors[q];
            const double djk_x = nq.dx - np.dx;
            const double djk_y = nq.dy - np.dy;
            const double djk_z = nq.dz - np.dz;
            const double rjk2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
            if (rjk2 < kMinimumDistanceSquared || rjk2 > atm_cut_sq) continue;
            const double rjk = std::sqrt(rjk2);
            const double w_jk =
                smooth_outer_cutoff(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
            if (w_jk <= 0.0) continue;
            const double dw_jk_over_r =
                smooth_outer_cutoff_derivative(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr) /
                rjk;

            const auto& ciq = c6_zero_mat[i * nat + nq.atom];
            const auto& cpq = c6_zero_mat[np.atom * nat + nq.atom];
            const auto atm = d4_math::atm_response<false, true>(
                np.r2, nq.r2, rjk2, r0_ip, r0_mat[i * nat + nq.atom],
                r0_mat[np.atom * nat + nq.atom], cip.c6, ciq.c6, cpq.c6, d4_params.s9);

            const double w_tri = np.w_cut * nq.w_cut * w_jk;
            const double s_ip =
                kThird * (w_tri * atm.radial[0] + (np.dw_over_r * nq.w_cut * w_jk) * atm.energy);
            const double s_iq =
                kThird * (w_tri * atm.radial[1] + (np.w_cut * nq.dw_over_r * w_jk) * atm.energy);
            const double s_pq = kThird * (w_tri * atm.radial[2] +
                                          (np.w_cut * nq.w_cut * dw_jk_over_r) * atm.energy);

            if (need_forces) {
              grad[3u * i] += s_ip * (-np.dx) + s_iq * (-nq.dx);
              grad[3u * i + 1u] += s_ip * (-np.dy) + s_iq * (-nq.dy);
              grad[3u * i + 2u] += s_ip * (-np.dz) + s_iq * (-nq.dz);

              grad[3u * np.atom] += s_ip * np.dx + s_pq * (-djk_x);
              grad[3u * np.atom + 1u] += s_ip * np.dy + s_pq * (-djk_y);
              grad[3u * np.atom + 2u] += s_ip * np.dz + s_pq * (-djk_z);

              grad[3u * nq.atom] += s_iq * nq.dx + s_pq * djk_x;
              grad[3u * nq.atom + 1u] += s_iq * nq.dy + s_pq * djk_y;
              grad[3u * nq.atom + 2u] += s_iq * nq.dz + s_pq * djk_z;
            }
            if (need_stress) {
              add_virial_radial(np.dx, np.dy, np.dz, s_ip);
              add_virial_radial(nq.dx, nq.dy, nq.dz, s_iq);
              add_virial_radial(djk_x, djk_y, djk_z, s_pq);
            }

            const double c_scale = kThird * w_tri;
            dE_dd4cn[i] +=
                c_scale * (atm.coefficient[0] * cip.first_cn + atm.coefficient[1] * ciq.first_cn);
            dE_dd4cn[np.atom] +=
                c_scale * (atm.coefficient[0] * cip.second_cn + atm.coefficient[2] * cpq.first_cn);
            dE_dd4cn[nq.atom] +=
                c_scale * (atm.coefficient[1] * ciq.second_cn + atm.coefficient[2] * cpq.second_cn);
          }
        }
      }
    }

    // 6c. Chain-rule dE/d(d4_cn) through periodic D4 erf CN (30 Bohr, j <= i).
    std::array<std::int32_t, 3> d4_cn_bounds{};
    if (!cell.direct_search_bounds(kD4CnCutoffBohr, 0.5, d4_cn_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    constexpr double d4_cn_cut_sq = kD4CnCutoffBohr * kD4CnCutoffBohr;
    for (std::size_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{positions[3u * i], positions[3u * i + 1u],
                                     positions[3u * i + 2u]};
      const auto& elem_i = d4_tables.elements[key.atomic_numbers[i] - 1];
      const std::size_t j_end = need_stress ? (i + 1u) : i;
      for (std::size_t j = 0; j < j_end; ++j) {
        const bool same_atom = (i == j);
        const double cn_weight = same_atom ? dE_dd4cn[i] : (dE_dd4cn[i] + dE_dd4cn[j]);
        if (cn_weight == 0.0) continue;
        const std::array<double, 3> rj{positions[3u * j], positions[3u * j + 1u],
                                       positions[3u * j + 2u]};
        const auto& elem_j = d4_tables.elements[key.atomic_numbers[j] - 1];
        const auto cn_param = d4_math::coordination_parameters(elem_i, elem_j);
        const std::array<double, 3> base_vec =
            same_atom
                ? std::array<double, 3>{0.0, 0.0, 0.0}
                : cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(ri, rj));

        for (std::int32_t nx = -d4_cn_bounds[0]; nx <= d4_cn_bounds[0]; ++nx) {
          for (std::int32_t ny = -d4_cn_bounds[1]; ny <= d4_cn_bounds[1]; ++ny) {
            for (std::int32_t nz = -d4_cn_bounds[2]; nz <= d4_cn_bounds[2]; ++nz) {
              if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
              const std::array<double, 3> tvec = cell.fractional_to_cartesian(
                  {static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
              const double dx = base_vec[0] + tvec[0];
              const double dy = base_vec[1] + tvec[1];
              const double dz = base_vec[2] + tvec[2];
              const double r2 = dx * dx + dy * dy + dz * dz;
              if (r2 > d4_cn_cut_sq || r2 < kMinimumDistanceSquared) continue;
              const double r = std::sqrt(r2);
              const auto cn_pair = d4_math::coordination_pair(cn_param, r);
              const double scale = cn_weight * cn_pair.derivative / r;
              if (need_forces && !same_atom) {
                grad[3u * i] += scale * dx;
                grad[3u * i + 1u] += scale * dy;
                grad[3u * i + 2u] += scale * dz;
                grad[3u * j] -= scale * dx;
                grad[3u * j + 1u] -= scale * dy;
                grad[3u * j + 2u] -= scale * dz;
              }
              if (need_stress) {
                add_virial_radial(dx, dy, dz, scale);
              }
            }
          }
        }
      }
    }
  }

  if (need_forces) {
    if (!all_finite(grad)) {
      error = "periodic GFN2 analytic gradient contains NaN or infinity";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    forces.resize(3u * nat);
    for (std::size_t k = 0; k < 3u * nat; ++k) {
      forces[k] = -grad[k];
    }
  }

  if (need_stress) {
    const double inv_vol = 1.0 / cell.volume();
    for (std::size_t k = 0; k < 9u; ++k) {
      stress[k] = virial[k] * inv_vol;
      if (!std::isfinite(stress[k])) {
        error = "periodic GFN2 analytic stress contains NaN or infinity";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t PeriodicSystemExecution::infer(
    const CpuLinearAlgebraBackend& backend, const Gfn2PeriodicSystemRequest& sys_req,
    const Gfn2PeriodicBatchRequest& batch_req, bool workspace_reused, bool had_prior_topology,
    Gfn2PeriodicSystemResult& output, std::string& error) {
  std::string cell_error;
  if (!PeriodicCell::create(sys_req.lattice, sys_req.pbc, cell, cell_error)) {
    error = cell_error;
    output.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  std::copy(sys_req.positions.begin(), sys_req.positions.end(), positions.begin());

  // Unconditionally invalidate any cached warm checkpoint when the cell lattice
  // changes (or the checkpoint is corrupted), even on a fresh solve with
  // update_warm_state=false, so a later warm request for the prior lattice
  // cannot silently reuse stale pre-change state.
  if (workspace_reused && warm_checkpoint.valid && !warm_checkpoint_matches(sys_req.lattice)) {
    warm_checkpoint.valid = false;
    warm_checkpoint.cleared = false;
    warm_checkpoint.prior_failed = false;
    warm_checkpoint.invalidated = true;
    warm_checkpoint.qsh.clear();
    warm_checkpoint.qat.clear();
    warm_checkpoint.dipole.clear();
    warm_checkpoint.quadrupole.clear();
  }

  bool warm_used = false;
  bool warm_fallback = false;
  Gfn2SccDisposition disposition = Gfn2SccDisposition::kFreshRequested;
  if (!sys_req.warm_start) {
    disposition = Gfn2SccDisposition::kFreshRequested;
  } else if (!workspace_reused) {
    disposition = had_prior_topology ? Gfn2SccDisposition::kFreshTopologyOrPolicyChanged
                                     : Gfn2SccDisposition::kFreshNoPriorState;
  } else if (warm_checkpoint.valid) {
    warm_used = true;
    disposition = Gfn2SccDisposition::kWarmStateReused;
  } else if (warm_checkpoint.invalidated) {
    disposition = Gfn2SccDisposition::kFreshInvalidatedState;
  } else if (warm_checkpoint.cleared) {
    disposition = Gfn2SccDisposition::kFreshCleared;
  } else if (warm_checkpoint.prior_failed) {
    disposition = Gfn2SccDisposition::kFreshPriorSolveFailed;
  } else {
    disposition = Gfn2SccDisposition::kFreshNoPriorState;
  }

  output.workspace_reused = workspace_reused;
  output.warm_scc_state_used = warm_used;
  output.warm_scc_fallback = false;
  output.scc_disposition = disposition;

  generativeqc_xtb_status_t status = refresh_periodic_geometry(
      backend, batch_req.ewald_alpha_es2_override, batch_req.ewald_alpha_aes2_override, warm_used,
      batch_req.compute_forces, batch_req.compute_stress, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    if (sys_req.update_warm_state) {
      invalidate_warm_checkpoint_after_failure();
    }
    output.status = status;
    return status;
  }

  status = run_scc(backend, output, error);
  if (warm_used && batch_req.allow_warm_fallback &&
      (status == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED ||
       status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED)) {
    warm_fallback = true;
    output.warm_scc_fallback = true;
    output.scc_disposition = Gfn2SccDisposition::kWarmFallbackToFresh;
    error.clear();
    status = reset_fresh_scc_state(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      if (sys_req.update_warm_state) invalidate_warm_checkpoint_after_failure();
      output.status = status;
      return status;
    }
    status = run_scc(backend, output, error);
  }
  (void)warm_fallback;

  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    if (sys_req.update_warm_state) {
      invalidate_warm_checkpoint_after_failure();
    }
    output.status = status;
    return status;
  }

  if (batch_req.compute_forces || batch_req.compute_stress) {
    status = evaluate_periodic_derivatives(batch_req.compute_forces, batch_req.compute_stress,
                                           output.forces, output.stress, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      output.status = status;
      output.forces.clear();
      output.stress_available = false;
      return status;
    }
    output.stress_available = batch_req.compute_stress;
  }
  if (sys_req.update_warm_state) {
    save_warm_checkpoint(sys_req.lattice);
  }
  if (batch_req.compute_atomic_charges) {
    output.atomic_charges.assign(wavefunction.qat,
                                 wavefunction.qat + wavefunction_layout.total_atoms);
  }
  error.clear();
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

}  // namespace

struct Gfn2PeriodicCpuExecutionCache::Impl {
  explicit Impl(generativeqc::runtime::CpuIsa cpu_isa)
      : mulliken_kernels(mulliken_kernels_for_cpu_isa(cpu_isa)),
        integral_kernels(common::integral_kernels_for_cpu_isa(cpu_isa)) {}

  ~Impl() { backend.release_thread_resources(); }

  std::mutex mutex;
  CpuLinearAlgebraBackend backend;
  bool backend_initialized = false;
  std::vector<PeriodicSystemKey> keys;
  std::vector<std::unique_ptr<PeriodicSystemExecution>> systems;
  std::vector<std::uint8_t> workspace_reused;
  const MullikenKernelTable mulliken_kernels;
  const common::IntegralKernelTable integral_kernels;

  generativeqc_xtb_status_t ensure_backend(std::string& error) {
    if (backend_initialized) {
      return GENERATIVEQC_XTB_STATUS_SUCCESS;
    }
    const auto status = make_mkl_rt_lp64_backend(backend, error);
    if (status == GENERATIVEQC_XTB_STATUS_SUCCESS) {
      backend_initialized = true;
    }
    return status;
  }

  generativeqc_xtb_status_t ensure_systems(const std::vector<PeriodicSystemKey>& requested,
                                           bool& had_prior_topology, std::string& error) {
    had_prior_topology = !keys.empty();
    if (requested == keys) {
      workspace_reused.assign(requested.size(), 1u);
      return GENERATIVEQC_XTB_STATUS_SUCCESS;
    }
    std::vector<PeriodicSystemKey> candidate_keys = requested;
    std::vector<std::unique_ptr<PeriodicSystemExecution>> candidate;
    candidate.reserve(requested.size());
    for (const auto& key : requested) {
      auto system =
          std::make_unique<PeriodicSystemExecution>(key, mulliken_kernels, integral_kernels);
      const auto status = system->build(error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
        return status;
      }
      candidate.push_back(std::move(system));
    }
    systems.swap(candidate);
    keys.swap(candidate_keys);
    workspace_reused.assign(keys.size(), 0u);
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
};

Gfn2PeriodicCpuExecutionCache::Gfn2PeriodicCpuExecutionCache(generativeqc::runtime::CpuIsa cpu_isa)
    : impl_(std::make_unique<Impl>(cpu_isa)) {}

Gfn2PeriodicCpuExecutionCache::~Gfn2PeriodicCpuExecutionCache() = default;

void Gfn2PeriodicCpuExecutionCache::clear_warm_checkpoints() noexcept {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  for (auto& system : impl_->systems) {
    if (system) system->clear_warm_checkpoint();
  }
}

generativeqc_xtb_status_t execute_periodic_gfn2_cpu(Gfn2PeriodicCpuExecutionCache& cache,
                                                    const Gfn2PeriodicBatchRequest& request,
                                                    std::vector<Gfn2PeriodicSystemResult>& results,
                                                    std::string& error) {
  if (request.systems.empty()) {
    error = "periodic CPU GFN2 batch requires at least one system";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (request.maximum_iterations <= 0 || request.mixer_history < 1 || request.mixer_history > 64 ||
      !(request.mixer_damping > 0.0) || request.mixer_damping > 1.0 ||
      !std::isfinite(request.mixer_damping) || !(request.charge_tolerance > 0.0) ||
      !std::isfinite(request.charge_tolerance) || !(request.energy_tolerance > 0.0) ||
      !std::isfinite(request.energy_tolerance) || request.electronic_temperature < 0.0 ||
      !std::isfinite(request.electronic_temperature)) {
    error = "periodic CPU GFN2 compute options are invalid";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  for (const auto& sys : request.systems) {
    if (sys.atomic_numbers.empty() || sys.positions.size() != 3u * sys.atomic_numbers.size()) {
      error = "periodic CPU GFN2 system has inconsistent atom and coordinate counts";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (!(sys.pbc[0] && sys.pbc[1] && sys.pbc[2])) {
      error = "periodic CPU GFN2 requires 3-D periodicity (pbc=(True, True, True))";
      return GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    }
    if (sys.charge != 0) {
      error =
          "periodic GFN2-xTB currently requires a neutral unit cell (charge == 0); "
          "charged-cell background conventions are not yet admitted";
      return GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    }
    if (sys.unpaired_electrons < 0) {
      error = "periodic CPU GFN2 unpaired_electrons must be nonnegative";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (sys.active && !all_finite(sys.positions)) {
      error = "periodic CPU GFN2 positions contain NaN or infinity";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
  }

  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    auto& impl = *cache.impl_;

    std::vector<PeriodicSystemKey> requested_keys;
    requested_keys.reserve(request.systems.size());
    for (const auto& sys : request.systems) {
      PeriodicSystemKey key;
      key.atomic_numbers = sys.atomic_numbers;
      key.charge = sys.charge;
      key.unpaired_electrons = sys.unpaired_electrons;
      key.maximum_iterations = request.maximum_iterations;
      key.charge_tolerance = request.charge_tolerance;
      key.energy_tolerance = request.energy_tolerance;
      key.electronic_temperature = request.electronic_temperature;
      key.scc_mixer_history = request.mixer_history;
      key.scc_mixer_damping = request.mixer_damping;
      requested_keys.push_back(std::move(key));
    }

    auto status = impl.ensure_backend(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return status;
    }
    bool had_prior_topology = false;
    status = impl.ensure_systems(requested_keys, had_prior_topology, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return status;
    }

    results.assign(request.systems.size(), Gfn2PeriodicSystemResult{});
    for (std::size_t idx = 0; idx < request.systems.size(); ++idx) {
      auto& out = results[idx];
      const auto& sys = request.systems[idx];
      if (!sys.active) {
        out.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
        out.workspace_reused = impl.workspace_reused[idx] != 0u;
        out.scc_disposition = Gfn2SccDisposition::kFreshRequested;
        continue;
      }
      std::string sys_error;
      const auto sys_status =
          impl.systems[idx]->infer(impl.backend, sys, request, impl.workspace_reused[idx] != 0u,
                                   had_prior_topology, out, sys_error);
      out.status = sys_status;
      out.detail = std::move(sys_error);
      if (sys_status != GENERATIVEQC_XTB_STATUS_SUCCESS &&
          sys_status != GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED &&
          sys_status != GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
        // Structural or invalid-geometry errors surface cleanly per system or whole call.
        out.converged = false;
        out.energy = std::numeric_limits<double>::quiet_NaN();
      }
    }

    error.clear();
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate periodic CPU GFN2 execution staging";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exc) {
    error = exc.what();
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
}

}  // namespace generativeqc::xtb::detail
