#ifndef GENERATIVEQC_CORE_TYPES_HPP
#define GENERATIVEQC_CORE_TYPES_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace generativeqc::core {

// Native numerical tags do not depend on C handle layouts or public headers.
// api/native_method_inputs.hpp verifies them against the versioned ABI.
using Backend = std::int32_t;
inline constexpr Backend kCpuReferenceBackend = 0;
inline constexpr Backend kCudaBackend = 1;
inline constexpr Backend kHybridCudaBackend = 2;

using BasisRepresentation = std::int32_t;
inline constexpr BasisRepresentation kCartesianBasis = 0;
inline constexpr BasisRepresentation kSphericalBasis = 1;

struct Atom {
  int atomic_number{};
  std::array<double, 3> position{};
  int ecp_core{};
  [[nodiscard]] int ionic_charge() const noexcept { return atomic_number - ecp_core; }
};

struct EcpTerm {
  unsigned atom_index{};
  int channel{-1};
  unsigned power{};
  double exponent{}, coefficient{};
  bool operator==(const EcpTerm&) const = default;
};

struct Primitive {
  double exponent{};
  double coefficient{};
};

struct ExternalPointCharge {
  std::array<double, 3> position{};
  double charge{};
  bool operator==(const ExternalPointCharge&) const = default;
};

/** Optional electrostatic-embedding environment for QM/MM calculations.
 *
 * Real-space MM point charges enter the one-electron core Hamiltonian and
 * nuclear-point repulsion directly. When periodic Mulliken terms are present,
 * the self-consistent periodic energy
 *   E_per = q^T b + 0.5 * q^T A q
 * (with q_I = Z_I^ion - sum_{mu in I} (D S)_{mu,mu}) adds
 *   dF_{mu,nu} = -0.5 * (V_{atom(mu)} + V_{atom(nu)}) * S_{mu,nu}
 * to the Fock matrix, where V = b + A q.
 */
struct ExternalElectrostatics {
  std::vector<ExternalPointCharge> point_charges;
  std::vector<double> periodic_mm_shift;
  std::vector<double> periodic_image_response;
  bool operator==(const ExternalElectrostatics&) const = default;

  [[nodiscard]] bool has_point_charges() const noexcept { return !point_charges.empty(); }
  [[nodiscard]] bool has_periodic_mulliken() const noexcept {
    return !periodic_mm_shift.empty() || !periodic_image_response.empty();
  }
  [[nodiscard]] bool active() const noexcept {
    return has_point_charges() || has_periodic_mulliken();
  }
};

struct Shell {
  std::uint32_t atom_index{};
  std::uint32_t angular_momentum{};
  std::vector<Primitive> primitives;
};

/** One Brillouin-zone k-point in fractional reciprocal-lattice coordinates
 * (k_cart = fractional * B) with positive integration weight (sum = 1). */
struct PeriodicKPoint {
  std::array<double, 3> fractional{0.0, 0.0, 0.0};
  double weight{1.0};
};

/** Periodic electronic occupation / metallic smearing scheme. */
enum class PeriodicOccupationScheme : std::uint32_t {
  Fixed = 0,
  FermiDirac = 1,
  Gaussian = 2,
  MethfesselPaxton = 3,
};

struct PeriodicBoundary {
  bool enabled{false};
  std::array<bool, 3> pbc{false, false, false};
  /** Row-major 3x3 direct lattice vectors (a, b, c) in Bohr. */
  std::array<double, 9> lattice{};
  /** Optional explicit Brillouin-zone k-point set; empty denotes Gamma-only. */
  std::vector<PeriodicKPoint> kpoints;
  /** Electronic occupation scheme and smearing width sigma in Hartree. */
  PeriodicOccupationScheme occupation_scheme{PeriodicOccupationScheme::Fixed};
  double smearing_width_eh{0.0};

  [[nodiscard]] bool is_gamma_only() const noexcept {
    if (kpoints.empty()) return true;
    if (kpoints.size() != 1u) return false;
    const auto& f = kpoints[0].fractional;
    return std::abs(f[0]) <= 1.0e-14 && std::abs(f[1]) <= 1.0e-14 && std::abs(f[2]) <= 1.0e-14;
  }

  [[nodiscard]] bool is_smeared() const noexcept {
    return occupation_scheme != PeriodicOccupationScheme::Fixed;
  }
};

struct System {
  std::vector<Atom> atoms;
  std::vector<Shell> shells;
  int charge{};
  unsigned multiplicity{1};
  int electron_count{};
  BasisRepresentation basis_representation{kCartesianBasis};
  std::vector<EcpTerm> ecp_terms;
  PeriodicBoundary periodic;
  ExternalElectrostatics external_electrostatics;
};

/** One context-owned execution workspace, independent of method interfaces.
 *
 * A method may retain at most one workspace here instead of rebuilding its
 * backend for every prepared calculation. Prepared owners also hold a strong
 * reference, so replacement cannot invalidate an outstanding calculation.
 * Acquisition/replacement is protected by the owning API context's mutex;
 * each concrete workspace owns its scientific identity and execution lock.
 */
class ContextWorkspace {
 public:
  virtual ~ContextWorkspace() = default;
};

struct ContextState {
  Backend requested_backend{kCpuReferenceBackend};
  Backend executed_backend{kCpuReferenceBackend};
  int device_id{0};
  std::string device_name;
  int compute_capability_major{};
  int compute_capability_minor{};
  int warp_size{};
  int maximum_threads_per_sm{};
  int maximum_blocks_per_sm{};
  int registers_per_sm{};
  int maximum_registers_per_thread{};
  std::size_t shared_memory_per_block{};
  std::size_t shared_memory_per_sm{};
  int multiprocessor_count{};
  std::string aot_profile_name{"generic_cuda"};
  bool aot_profile_tuned{};
  bool aot_profile_portable{true};
  bool aot_profile_compatible{};
  std::shared_ptr<ContextWorkspace> workspace;
};

}  // namespace generativeqc::core

#endif
