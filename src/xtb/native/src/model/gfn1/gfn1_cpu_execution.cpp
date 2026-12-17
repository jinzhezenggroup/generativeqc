#include "model/gfn1/gfn1_cpu_execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

#include "data/parameters/gfn1.hpp"
#include "dft/dispersion/d3_bj.hpp"
#include "generated_gfn1_native.hpp"
#include "generated_gfn2_electronic_native.hpp"
#include "generated_gfn2_scc_free_energy_native.hpp"
#include "model/common/basis.hpp"
#include "model/common/integrals.hpp"
#include "model/common/sto.hpp"
#include "model/gfn2/eigensolver.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/spin.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "solver/cpu/johnson_broyden.hpp"

namespace generativeqc::xtb::detail::gfn1 {
namespace {

using namespace generativeqc::xtb::detail;
namespace params = generativeqc::xtb::parameters::gfn1;
namespace broyden = generativeqc::solver::cpu;
namespace disp = generativeqc::dft::dispersion;

constexpr std::size_t kHostAlignment = 64u;
// Historical tblite eV-to-Hartree conversion retained by both GFN1 and GFN2.
constexpr double kElectronvoltToHartree = 1.0 / 27.21138505;
constexpr double kDefaultMixerDamping = 0.4;
constexpr double kHalogenCutoffBohr = 20.0;
constexpr double kD3CnCutoffBohr = 25.0;
constexpr double kD3PairCutoffBohr = 50.0;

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
    host_aligned_free(data_);
    data_ = nullptr;
    size_ = 0u;
    if (requested > std::numeric_limits<std::size_t>::max() - (kHostAlignment - 1u)) {
      return false;
    }
    const std::size_t useful = std::max<std::size_t>(requested, 1u);
    const std::size_t padded = (useful + kHostAlignment - 1u) & ~(kHostAlignment - 1u);
    data_ = host_aligned_allocate(kHostAlignment, padded);
    if (data_ == nullptr) {
      return false;
    }
    size_ = padded;
    std::memset(data_, 0, size_);
    return true;
  }

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void* data_ = nullptr;
  std::size_t size_ = 0u;
};

bool is_halogen_donor(std::int32_t atomic_number) noexcept {
  return atomic_number == 17 || atomic_number == 35 || atomic_number == 53 || atomic_number == 85;
}

bool is_halogen_acceptor(std::int32_t atomic_number) noexcept {
  return atomic_number == 7 || atomic_number == 8 || atomic_number == 15 || atomic_number == 16;
}

generativeqc_xtb_status_t make_gfn1_basis_plan(std::span<const std::int32_t> atomic_numbers,
                                               common::BasisPlan& plan,
                                               std::vector<double>& reference_shell_occupations,
                                               std::vector<double>& shell_hardness,
                                               std::string& error) {
  const auto nat = static_cast<std::int64_t>(atomic_numbers.size());
  if (nat <= 0) {
    error = "GFN1-xTB requires at least one atom";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  common::BasisPlan created;
  created.batch_size = 1;
  created.total_atoms = nat;
  created.atom_offsets = {0, nat};
  created.atom_shell_offsets.resize(static_cast<std::size_t>(nat) + 1u);
  created.atom_orbital_offsets.resize(static_cast<std::size_t>(nat) + 1u);
  created.atom_cartesian_orbital_offsets.resize(static_cast<std::size_t>(nat) + 1u);
  created.atom_primitive_offsets.resize(static_cast<std::size_t>(nat) + 1u);

  for (std::int64_t atom = 0; atom < nat; ++atom) {
    const auto idx = static_cast<std::size_t>(atom);
    created.atom_shell_offsets[idx] = created.total_shells;
    created.atom_orbital_offsets[idx] = created.total_orbitals;
    created.atom_cartesian_orbital_offsets[idx] = created.total_cartesian_orbitals;
    created.atom_primitive_offsets[idx] = created.total_primitives;

    const std::int32_t z = atomic_numbers[idx];
    const auto* element = params::find_element(static_cast<std::uint32_t>(z));
    if (element == nullptr || element->atomic_number != z) {
      error = "GFN1-xTB supports atomic numbers 1..86 only";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    const auto* shells = params::kShells.data() + element->shell_offset;
    std::array<std::uint8_t, 5> first_count{};
    for (std::size_t ls = 0; ls < element->shell_count; ++ls) {
      const auto& sh = shells[ls];
      const double* alpha_ptr = nullptr;
      const double* coeff_ptr = nullptr;
      if (sh.angular_momentum > 2u || sh.gaussian_count < 1u || sh.gaussian_count > 6u ||
          !(sh.slater > 0.0) || !std::isfinite(sh.slater) ||
          !common::sto_table(sh.principal_quantum_number, sh.angular_momentum, sh.gaussian_count,
                             alpha_ptr, coeff_ptr)) {
        error = "GFN1-xTB references an unsupported STO-nG shell";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      const std::int64_t spherical = 2 * static_cast<std::int64_t>(sh.angular_momentum) + 1;
      const std::int64_t cartesian = (static_cast<std::int64_t>(sh.angular_momentum) + 1) *
                                     (static_cast<std::int64_t>(sh.angular_momentum) + 2) / 2;
      std::int64_t primitives = sh.gaussian_count;
      if (first_count[sh.angular_momentum] != 0u) {
        primitives += first_count[sh.angular_momentum];
      } else {
        first_count[sh.angular_momentum] = sh.gaussian_count;
      }
      if (primitives > static_cast<std::int64_t>(common::kMaximumContractedPrimitives)) {
        error = "GFN1-xTB contracted primitive count exceeds common STO limit";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      created.total_shells += 1;
      created.total_orbitals += spherical;
      created.total_cartesian_orbitals += cartesian;
      created.total_primitives += primitives;
      created.maximum_angular_momentum =
          std::max(created.maximum_angular_momentum, sh.angular_momentum);
    }
  }
  const auto atom_count = static_cast<std::size_t>(nat);
  created.atom_shell_offsets[atom_count] = created.total_shells;
  created.atom_orbital_offsets[atom_count] = created.total_orbitals;
  created.atom_cartesian_orbital_offsets[atom_count] = created.total_cartesian_orbitals;
  created.atom_primitive_offsets[atom_count] = created.total_primitives;

  const auto shell_count = static_cast<std::size_t>(created.total_shells);
  const auto prim_count = static_cast<std::size_t>(created.total_primitives);
  created.shell_orbital_offsets.resize(shell_count + 1u);
  created.shell_cartesian_orbital_offsets.resize(shell_count + 1u);
  created.shell_primitive_offsets.resize(shell_count + 1u);
  created.shell_to_atom.resize(shell_count);
  created.principal_quantum_numbers.resize(shell_count);
  created.angular_momenta.resize(shell_count);
  created.shell_is_valence.resize(shell_count);
  created.slater_exponents.resize(shell_count);
  created.primitive_exponents.resize(prim_count);
  created.primitive_coefficients.resize(prim_count);
  reference_shell_occupations.resize(shell_count);
  shell_hardness.resize(shell_count);

  std::int64_t shell_index = 0;
  std::int64_t orbital_index = 0;
  std::int64_t cartesian_index = 0;
  std::int64_t primitive_index = 0;
  double min_alpha = std::numeric_limits<double>::infinity();

  for (std::int64_t atom = 0; atom < nat; ++atom) {
    const auto* element = params::find_element(
        static_cast<std::uint32_t>(atomic_numbers[static_cast<std::size_t>(atom)]));
    const auto* shells = params::kShells.data() + element->shell_offset;
    std::array<std::int64_t, 5> first_shell;
    first_shell.fill(-1);

    for (std::size_t ls = 0; ls < element->shell_count; ++ls) {
      const auto& sh = shells[ls];
      const auto cur_sh = static_cast<std::size_t>(shell_index);
      const auto cur_pr = static_cast<std::size_t>(primitive_index);
      created.shell_orbital_offsets[cur_sh] = orbital_index;
      created.shell_cartesian_orbital_offsets[cur_sh] = cartesian_index;
      created.shell_primitive_offsets[cur_sh] = primitive_index;
      created.shell_to_atom[cur_sh] = atom;
      created.principal_quantum_numbers[cur_sh] = sh.principal_quantum_number;
      created.angular_momenta[cur_sh] = sh.angular_momentum;
      created.shell_is_valence[cur_sh] = sh.is_valence ? 1u : 0u;
      created.slater_exponents[cur_sh] = sh.slater;
      reference_shell_occupations[cur_sh] = sh.reference_occupation;
      shell_hardness[cur_sh] = element->gam * sh.shell_hubbard_scale;

      double* alpha = created.primitive_exponents.data() + cur_pr;
      double* coeff = created.primitive_coefficients.data() + cur_pr;
      if (!common::expand_sto_shell(sh.principal_quantum_number, sh.angular_momentum,
                                    sh.gaussian_count, sh.slater, alpha, coeff,
                                    common::StoExpansion::kGfn1)) {
        error = "GFN1-xTB STO shell expansion failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      std::size_t actual_count = sh.gaussian_count;
      const std::size_t l = sh.angular_momentum;
      if (first_shell[l] >= 0) {
        // Orthogonalize repeated same-l shells (e.g. H 2s polarization against H 1s).
        const auto first = static_cast<std::size_t>(first_shell[l]);
        const auto first_begin = static_cast<std::size_t>(created.shell_primitive_offsets[first]);
        const auto first_n = static_cast<std::size_t>(created.shell_primitive_offsets[first + 1u] -
                                                      created.shell_primitive_offsets[first]);
        common::orthogonalize_to_first(created.primitive_exponents.data() + first_begin,
                                       created.primitive_coefficients.data() + first_begin, first_n,
                                       alpha, coeff, sh.gaussian_count);
        actual_count += first_n;
      } else {
        first_shell[l] = shell_index;
      }
      for (std::size_t p = 0; p < actual_count; ++p) {
        min_alpha = std::min(min_alpha, alpha[p]);
      }

      ++shell_index;
      orbital_index += 2 * static_cast<std::int64_t>(sh.angular_momentum) + 1;
      cartesian_index += (static_cast<std::int64_t>(sh.angular_momentum) + 1) *
                         (static_cast<std::int64_t>(sh.angular_momentum) + 2) / 2;
      primitive_index += static_cast<std::int64_t>(actual_count);
      created.shell_primitive_offsets[static_cast<std::size_t>(shell_index)] = primitive_index;
    }
  }
  created.shell_orbital_offsets[shell_count] = orbital_index;
  created.shell_cartesian_orbital_offsets[shell_count] = cartesian_index;
  created.shell_primitive_offsets[shell_count] = primitive_index;
  created.minimum_primitive_exponent = min_alpha;
  created.batch_shell_offsets = {0, created.total_shells};
  created.batch_orbital_offsets = {0, created.total_orbitals};
  created.batch_cartesian_orbital_offsets = {0, created.total_cartesian_orbitals};
  created.batch_primitive_offsets = {0, created.total_primitives};

  plan = std::move(created);
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t make_gfn1_h0_plan(const common::BasisPlan& basis,
                                            const common::IntegralPlan& integrals,
                                            std::span<const std::int32_t> atomic_numbers,
                                            gfn2::H0Plan& plan, std::string& error) {
  gfn2::H0Plan created;
  created.batch_size = basis.batch_size;
  created.total_atoms = basis.total_atoms;
  created.total_shells = basis.total_shells;
  created.total_orbitals = basis.total_orbitals;
  created.total_matrix_elements = integrals.total_matrix_elements;
  created.atom_offsets = basis.atom_offsets;
  created.batch_shell_offsets = basis.batch_shell_offsets;
  created.batch_orbital_offsets = basis.batch_orbital_offsets;
  created.matrix_offsets = integrals.matrix_offsets;
  created.atomic_radii.resize(static_cast<std::size_t>(basis.total_atoms));
  created.shell_levels.resize(static_cast<std::size_t>(basis.total_shells));
  created.shell_coordination_scale.resize(static_cast<std::size_t>(basis.total_shells));
  created.shell_polynomial.resize(static_cast<std::size_t>(basis.total_shells));

  for (std::int64_t atom = 0; atom < basis.total_atoms; ++atom) {
    const auto idx = static_cast<std::size_t>(atom);
    const auto* element = params::find_element(static_cast<std::uint32_t>(atomic_numbers[idx]));
    if (element == nullptr) {
      error = "GFN1 H0 plan contains an unsupported atomic number";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    created.atomic_radii[idx] = element->atomic_radius_bohr;
    const std::int64_t sh_begin = basis.atom_shell_offsets[idx];
    const std::int64_t sh_end = basis.atom_shell_offsets[idx + 1u];
    for (std::int64_t sh = sh_begin; sh < sh_end; ++sh) {
      const auto local_sh = static_cast<std::size_t>(sh - sh_begin);
      const auto& sp = params::kShells[static_cast<std::size_t>(element->shell_offset) + local_sh];
      const auto sh_idx = static_cast<std::size_t>(sh);
      created.shell_levels[sh_idx] = sp.level_electronvolt * kElectronvoltToHartree;
      created.shell_coordination_scale[sh_idx] =
          sp.coordination_number_scale_electronvolt * kElectronvoltToHartree;
      created.shell_polynomial[sh_idx] = sp.shell_polynomial;
    }
  }

  const auto nsh = static_cast<std::size_t>(basis.total_shells);
  created.shell_pair_offsets = {0, basis.total_shells * basis.total_shells};
  created.shell_pair_scale.resize(nsh * nsh);

  // Exact tblite GFN1 get_hscale rule: valence-valence pairs include kpair,
  // kshell(l_i, l_j), and the Pauling electronegativity factor (wexp == 0);
  // pairs involving a non-valence polarization shell (H 2s) use kpol = 2.85.
  for (std::size_t first = 0; first < nsh; ++first) {
    const auto first_atom = static_cast<std::size_t>(basis.shell_to_atom[first]);
    const auto first_z = static_cast<std::uint32_t>(atomic_numbers[first_atom]);
    const auto* first_el = params::find_element(first_z);
    const std::size_t first_l = basis.angular_momenta[first];
    const bool first_val = basis.shell_is_valence[first] != 0u;
    for (std::size_t second = 0; second < nsh; ++second) {
      const auto second_atom = static_cast<std::size_t>(basis.shell_to_atom[second]);
      const auto second_z = static_cast<std::uint32_t>(atomic_numbers[second_atom]);
      const auto* second_el = params::find_element(second_z);
      const std::size_t second_l = basis.angular_momenta[second];
      const bool second_val = basis.shell_is_valence[second] != 0u;

      double scale = 0.0;
      if (first_val && second_val) {
        const double den = first_el->electronegativity - second_el->electronegativity;
        const double en_scale = 1.0 + params::kGlobal.hamiltonian_enscale * den * den;
        const double shell_scale = params::kGlobal.shell_pair_scale[first_l * 3u + second_l];
        const double elem_pair_scale = params::pair_scale(first_z, second_z);
        scale = elem_pair_scale * shell_scale * en_scale;
      } else if (first_val && !second_val) {
        scale = 0.5 * (params::kGlobal.shell_pair_scale[first_l * 3u + first_l] +
                       params::kGlobal.hamiltonian_kpol);
      } else if (!first_val && second_val) {
        scale = 0.5 * (params::kGlobal.shell_pair_scale[second_l * 3u + second_l] +
                       params::kGlobal.hamiltonian_kpol);
      } else {
        scale = params::kGlobal.hamiltonian_kpol;
      }
      created.shell_pair_scale[first * nsh + second] = scale;
    }
  }

  plan = std::move(created);
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

struct TopologyKey {
  std::vector<std::int32_t> atomic_numbers;
  int charge = 0;
  unsigned multiplicity = 1u;
  std::int32_t spin_channels = 1;
  std::int32_t mixer_history = 8;
  double charge_tolerance = 1.0e-8;

  bool operator==(const TopologyKey& other) const noexcept = default;
};

struct PreparedGfn1State {
  TopologyKey key;
  std::uint64_t geometry_generation = 0u;

  common::BasisPlan basis;
  common::IntegralPlan integrals;
  gfn2::H0Plan h0_plan;
  gfn2::ES2Plan es2_plan;
  gfn2::WavefunctionLayout wfn_layout;
  gfn2::EigensolverPlan eigen_plan;
  gfn2::SpinPolarizationPlan spin_plan;
  broyden::BroydenPlan broyden_plan;
  std::vector<std::int64_t> orbital_to_shell;
  std::vector<std::int64_t> orbital_to_atom;

  // Aligned workspaces for reused native runtime components.
  AlignedBuffer wfn_buffer;
  gfn2::WavefunctionView wfn_view;
  AlignedBuffer overlap_cache_buffer;
  gfn2::EigensolverOverlapCache overlap_cache;
  AlignedBuffer eigen_work_buffer;
  gfn2::EigensolverWorkspace eigen_work;
  AlignedBuffer broyden_state_buffer;
  broyden::BroydenState broyden_state;
  AlignedBuffer broyden_work_buffer;
  broyden::BroydenWorkspace broyden_work;
  AlignedBuffer integral_work_buffer;

  // Geometry and SCC scratch vectors.
  std::vector<double> coordination_numbers;
  std::vector<double> overlap;
  std::vector<double> h0_matrix;
  std::vector<double> hamiltonian;
  std::vector<double> es2_matrix;
  std::vector<double> es2_matrix_scratch;
  std::vector<double> es2_shell_scratch;
  std::vector<double> es2_batch_scratch;
  std::vector<double> es2_gradient_scratch;
  gfn2::ES2GeometryCache es2_cache;
  gfn2::ES2Workspace es2_workspace;

  std::vector<double> qsh_raw;
  std::vector<double> qat_raw;
  std::vector<double> qat_mixed;
  std::vector<double> v_es2_sh;
  std::vector<double> v_es3_at;
  std::vector<double> v_spin_sh;
  std::vector<double> d3_work;

  // Force scratch vectors.
  std::vector<double> total_density;
  std::vector<double> spin_density;
  std::vector<double> total_weighted_density;
  std::vector<double> overlap_adjoint;
  std::vector<double> cn_adjoint;
  std::vector<double> grad_total;
  std::vector<double> grad_component;

  // Optional warm-start qsh checkpoint.
  bool has_warm_qsh = false;
  std::vector<double> warm_qsh;
};

generativeqc_xtb_status_t build_prepared_state(const TopologyKey& key, PreparedGfn1State& state,
                                               std::string& error) {
  state = {};
  state.key = key;

  std::vector<double> ref_shell_occ;
  std::vector<double> shell_hardness;
  generativeqc_xtb_status_t status =
      make_gfn1_basis_plan(key.atomic_numbers, state.basis, ref_shell_occ, shell_hardness, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = common::make_integral_plan(state.basis, state.integrals, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status =
      make_gfn1_h0_plan(state.basis, state.integrals, key.atomic_numbers, state.h0_plan, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = gfn2::make_es2_plan_from_shell_hardness(state.basis, gfn2::ES2HardnessAverage::kHarmonic,
                                                   shell_hardness.data(), state.basis.total_shells,
                                                   state.es2_plan, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  const double molecular_charge = static_cast<double>(key.charge);
  const std::int32_t unpaired = static_cast<std::int32_t>(key.multiplicity - 1u);
  const std::int32_t spin_channels = key.spin_channels;
  status = gfn2::make_wavefunction_layout_from_reference_occupations(
      state.basis, key.atomic_numbers.data(), ref_shell_occ.data(), state.basis.total_shells,
      &molecular_charge, &unpaired, &spin_channels, state.wfn_layout, error,
      GENERATIVEQC_XTB_MODEL_GFN1_XTB);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = gfn2::make_eigensolver_plan(state.wfn_layout, state.eigen_plan, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = gfn2::make_spin_polarization_plan(state.basis, state.wfn_layout, state.spin_plan, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  // GFN1 mixes only qsh (nspin * nsh elements); bind one field to BroydenPlan.
  broyden::BroydenVectorLayoutView broyden_layout{};
  broyden_layout.batch_size = 1;
  broyden_layout.workspace_size_bytes = state.wfn_layout.workspace_size_bytes;
  broyden_layout.workspace_alignment = gfn2::kWavefunctionWorkspaceAlignment;
  broyden_layout.field_count = 1u;
  broyden_layout.fields[0] = {state.wfn_layout.qsh.offset_bytes, state.wfn_layout.qsh.size_bytes,
                              state.wfn_layout.qsh.element_count,
                              state.wfn_layout.qsh.system_offsets.data(),
                              state.wfn_layout.qsh.system_offsets.size()};
  const double scaled_max_tolerance =
      key.charge_tolerance <= std::numeric_limits<double>::max() / 10.0
          ? key.charge_tolerance * 10.0
          : std::numeric_limits<double>::max();
  const generativeqc::solver::BroydenPolicy policy{static_cast<std::int64_t>(key.mixer_history),
                                                   kDefaultMixerDamping, key.charge_tolerance,
                                                   std::max(scaled_max_tolerance, 1.0e-7)};
  const generativeqc::solver::BroydenStatusEncoding status_encoding{0, 1, 2};
  if (broyden::make_broyden_plan(broyden_layout, policy, status_encoding, state.broyden_plan,
                                 error) != generativeqc::solver::BroydenResult::success) {
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  // Allocate and bind aligned workspaces.
  if (!state.wfn_buffer.allocate(state.wfn_layout.workspace_size_bytes) ||
      !state.overlap_cache_buffer.allocate(state.eigen_plan.overlap_cache_size_bytes()) ||
      !state.eigen_work_buffer.allocate(state.eigen_plan.workspace_size_bytes()) ||
      !state.broyden_state_buffer.allocate(state.broyden_plan.state_size_bytes()) ||
      !state.broyden_work_buffer.allocate(state.broyden_plan.workspace_size_bytes()) ||
      !state.integral_work_buffer.allocate(state.integrals.workspace_size_bytes)) {
    error = "failed to allocate CPU GFN1-xTB workspaces";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  }

  status = gfn2::bind_wavefunction_view(state.wfn_layout, state.wfn_buffer.data(),
                                        state.wfn_buffer.size(), state.wfn_view, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = gfn2::bind_eigensolver_overlap_cache(state.eigen_plan, state.overlap_cache_buffer.data(),
                                                state.overlap_cache_buffer.size(),
                                                state.overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status =
      gfn2::bind_eigensolver_workspace(state.eigen_plan, state.eigen_work_buffer.data(),
                                       state.eigen_work_buffer.size(), state.eigen_work, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  if (broyden::bind_broyden_state(state.broyden_plan, state.broyden_state_buffer.data(),
                                  state.broyden_state_buffer.size(), state.broyden_state,
                                  error) != generativeqc::solver::BroydenResult::success ||
      broyden::bind_broyden_workspace(state.broyden_plan, state.broyden_work_buffer.data(),
                                      state.broyden_work_buffer.size(), state.broyden_work,
                                      error) != generativeqc::solver::BroydenResult::success) {
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }

  const auto nat = static_cast<std::size_t>(state.basis.total_atoms);
  const auto nsh = static_cast<std::size_t>(state.basis.total_shells);
  const auto nao = static_cast<std::size_t>(state.basis.total_orbitals);
  const auto nspin = static_cast<std::size_t>(spin_channels);
  const auto mat = nao * nao;

  state.orbital_to_shell.resize(nao);
  state.orbital_to_atom.resize(nao);
  for (std::size_t sh = 0; sh < nsh; ++sh) {
    const std::int64_t atom = state.basis.shell_to_atom[sh];
    for (std::int64_t ao = state.basis.shell_orbital_offsets[sh];
         ao < state.basis.shell_orbital_offsets[sh + 1u]; ++ao) {
      state.orbital_to_shell[static_cast<std::size_t>(ao)] = static_cast<std::int64_t>(sh);
      state.orbital_to_atom[static_cast<std::size_t>(ao)] = atom;
    }
  }

  state.coordination_numbers.resize(nat, 0.0);
  state.overlap.resize(mat, 0.0);
  state.h0_matrix.resize(mat, 0.0);
  state.hamiltonian.resize(nspin * mat, 0.0);
  state.es2_matrix.resize(static_cast<std::size_t>(state.es2_plan.total_matrix_elements()), 0.0);
  state.es2_matrix_scratch.resize(state.es2_matrix.size(), 0.0);
  state.es2_shell_scratch.resize(nsh, 0.0);
  state.es2_batch_scratch.resize(1u, 0.0);
  state.es2_gradient_scratch.resize(3u * nat, 0.0);
  state.es2_workspace = {state.es2_matrix_scratch.data(),
                         static_cast<std::int64_t>(state.es2_matrix_scratch.size()),
                         state.es2_shell_scratch.data(),
                         static_cast<std::int64_t>(state.es2_shell_scratch.size()),
                         state.es2_batch_scratch.data(),
                         static_cast<std::int64_t>(state.es2_batch_scratch.size()),
                         state.es2_gradient_scratch.data(),
                         static_cast<std::int64_t>(state.es2_gradient_scratch.size())};

  state.qsh_raw.resize(nspin * nsh, 0.0);
  state.qat_raw.resize(nspin * nat, 0.0);
  state.qat_mixed.resize(nat, 0.0);
  state.v_es2_sh.resize(nsh, 0.0);
  state.v_es3_at.resize(nat, 0.0);
  state.v_spin_sh.resize(nspin * nsh, 0.0);
  state.d3_work.resize(disp::d3_workspace_elements(nat), 0.0);

  state.total_density.resize(mat, 0.0);
  state.spin_density.resize(nspin == 2u ? mat : 0u, 0.0);
  state.total_weighted_density.resize(mat, 0.0);
  state.overlap_adjoint.resize(mat, 0.0);
  state.cn_adjoint.resize(nat, 0.0);
  state.grad_total.resize(3u * nat, 0.0);
  state.grad_component.resize(3u * nat, 0.0);

  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t evaluate_pair_cn_and_repulsion(
    std::span<const std::int32_t> atomic_numbers, std::span<const double> positions,
    std::vector<double>& coordination_numbers, double& repulsion_energy, double* repulsion_gradient,
    std::string& error) {
  const std::size_t nat = atomic_numbers.size();
  std::fill(coordination_numbers.begin(), coordination_numbers.end(), 0.0);
  repulsion_energy = 0.0;
  if (repulsion_gradient != nullptr) {
    std::fill_n(repulsion_gradient, 3u * nat, 0.0);
  }

  const double cutoff2 =
      params::kGlobal.coordination_cutoff_bohr * params::kGlobal.coordination_cutoff_bohr;
  const double min_r2 = params::kGlobal.coordination_coincident_distance_squared_cutoff_bohr2;

  for (std::size_t i = 0; i < nat; ++i) {
    const auto* el_i = params::find_element(static_cast<std::uint32_t>(atomic_numbers[i]));
    for (std::size_t j = i + 1u; j < nat; ++j) {
      const auto* el_j = params::find_element(static_cast<std::uint32_t>(atomic_numbers[j]));
      const double dx = positions[3u * i] - positions[3u * j];
      const double dy = positions[3u * i + 1u] - positions[3u * j + 1u];
      const double dz = positions[3u * i + 2u] - positions[3u * j + 2u];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (!std::isfinite(r2)) {
        error = "GFN1-xTB interatomic distance overflowed";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
      if (r2 < min_r2) {
        error = "GFN1-xTB rejects coincident atoms";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
      if (r2 > cutoff2) {
        continue;
      }
      const double r = std::sqrt(r2);
      const double rcov_sum = el_i->covalent_radius_bohr + el_j->covalent_radius_bohr;
      generated::Gfn1CoordinationPairResult cn_pair{};
      if (!generated::evaluate_gfn1_coordination_pair(r, rcov_sum, cn_pair)) {
        error = "GFN1-xTB generated coordination pair evaluation failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      coordination_numbers[i] += cn_pair.value;
      coordination_numbers[j] += cn_pair.value;

      const double pair_alpha = std::sqrt(el_i->arep * el_j->arep);
      const double pair_charge = el_i->zeff * el_j->zeff;
      generated::Gfn1RepulsionPairResult rep_pair{};
      if (!generated::evaluate_gfn1_repulsion_pair(r, pair_alpha, pair_charge, rep_pair)) {
        error = "GFN1-xTB generated repulsion pair evaluation failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      repulsion_energy += rep_pair.energy;
      if (repulsion_gradient != nullptr) {
        const double scale = rep_pair.distance_derivative / r;
        repulsion_gradient[3u * i] += scale * dx;
        repulsion_gradient[3u * i + 1u] += scale * dy;
        repulsion_gradient[3u * i + 2u] += scale * dz;
        repulsion_gradient[3u * j] -= scale * dx;
        repulsion_gradient[3u * j + 1u] -= scale * dy;
        repulsion_gradient[3u * j + 2u] -= scale * dz;
      }
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t add_cn_chain_rule_gradient(std::span<const std::int32_t> atomic_numbers,
                                                     std::span<const double> positions,
                                                     const double* cn_adjoint, double* gradient,
                                                     std::string& error) {
  const std::size_t nat = atomic_numbers.size();
  const double cutoff2 =
      params::kGlobal.coordination_cutoff_bohr * params::kGlobal.coordination_cutoff_bohr;
  const double min_r2 = params::kGlobal.coordination_coincident_distance_squared_cutoff_bohr2;

  for (std::size_t i = 0; i < nat; ++i) {
    const auto* el_i = params::find_element(static_cast<std::uint32_t>(atomic_numbers[i]));
    for (std::size_t j = i + 1u; j < nat; ++j) {
      const auto* el_j = params::find_element(static_cast<std::uint32_t>(atomic_numbers[j]));
      const double dx = positions[3u * i] - positions[3u * j];
      const double dy = positions[3u * i + 1u] - positions[3u * j + 1u];
      const double dz = positions[3u * i + 2u] - positions[3u * j + 2u];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < min_r2 || r2 > cutoff2) {
        continue;
      }
      const double r = std::sqrt(r2);
      const double rcov_sum = el_i->covalent_radius_bohr + el_j->covalent_radius_bohr;
      generated::Gfn1CoordinationPairResult cn_pair{};
      if (!generated::evaluate_gfn1_coordination_pair(r, rcov_sum, cn_pair)) {
        error = "GFN1-xTB generated coordination derivative failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      const double scale = (cn_adjoint[i] + cn_adjoint[j]) * cn_pair.distance_derivative / r;
      gradient[3u * i] += scale * dx;
      gradient[3u * i + 1u] += scale * dy;
      gradient[3u * i + 2u] += scale * dz;
      gradient[3u * j] -= scale * dx;
      gradient[3u * j + 1u] -= scale * dy;
      gradient[3u * j + 2u] -= scale * dz;
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t evaluate_halogen_correction(std::span<const std::int32_t> atomic_numbers,
                                                      std::span<const double> positions,
                                                      double& halogen_energy,
                                                      double* halogen_gradient,
                                                      std::string& error) {
  const std::size_t nat = atomic_numbers.size();
  halogen_energy = 0.0;
  if (halogen_gradient != nullptr) {
    std::fill_n(halogen_gradient, 3u * nat, 0.0);
  }
  const double cutoff2 = kHalogenCutoffBohr * kHalogenCutoffBohr;

  for (std::size_t donor = 0; donor < nat; ++donor) {
    if (!is_halogen_donor(atomic_numbers[donor])) continue;
    const auto* donor_el = params::find_element(static_cast<std::uint32_t>(atomic_numbers[donor]));

    // Nearest positive-distance atom with strict '<' (lowest atom index tie-break).
    std::size_t neighbor = nat;
    double best_r2 = std::numeric_limits<double>::infinity();
    for (std::size_t cand = 0; cand < nat; ++cand) {
      if (cand == donor) continue;
      const double dx = positions[3u * cand] - positions[3u * donor];
      const double dy = positions[3u * cand + 1u] - positions[3u * donor + 1u];
      const double dz = positions[3u * cand + 2u] - positions[3u * donor + 2u];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 0.0 && r2 < best_r2) {
        best_r2 = r2;
        neighbor = cand;
      }
    }
    if (neighbor == nat) continue;

    for (std::size_t acceptor = 0; acceptor < nat; ++acceptor) {
      if (!is_halogen_acceptor(atomic_numbers[acceptor]) || acceptor == neighbor ||
          acceptor == donor) {
        continue;
      }
      const double dx = positions[3u * acceptor] - positions[3u * donor];
      const double dy = positions[3u * acceptor + 1u] - positions[3u * donor + 1u];
      const double dz = positions[3u * acceptor + 2u] - positions[3u * donor + 2u];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > cutoff2) continue;
      if (!(r2 > 0.0)) {
        error = "GFN1-xTB halogen correction encountered coincident donor/acceptor";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }

      const auto* acc_el =
          params::find_element(static_cast<std::uint32_t>(atomic_numbers[acceptor]));
      const double scaled_radius = params::kGlobal.halogen_radius_scale *
                                   (donor_el->atomic_radius_bohr + acc_el->atomic_radius_bohr);

      generated::Gfn1HalogenTripletResult res{};
      if (!generated::evaluate_gfn1_halogen_triplet(
              positions[3u * neighbor], positions[3u * neighbor + 1u],
              positions[3u * neighbor + 2u], positions[3u * donor], positions[3u * donor + 1u],
              positions[3u * donor + 2u], positions[3u * acceptor], positions[3u * acceptor + 1u],
              positions[3u * acceptor + 2u], donor_el->xbond, scaled_radius,
              halogen_gradient != nullptr, res)) {
        error = "GFN1-xTB generated halogen triplet evaluation failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      halogen_energy += res.energy;
      if (halogen_gradient != nullptr) {
        for (std::size_t axis = 0; axis < 3u; ++axis) {
          halogen_gradient[3u * neighbor + axis] += res.ga[axis];
          halogen_gradient[3u * donor + axis] += res.gb[axis];
          halogen_gradient[3u * acceptor + axis] += res.gc[axis];
        }
      }
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

void compute_atomic_charges_from_shells(const common::BasisPlan& basis, const double* qsh,
                                        double* qat) {
  const auto nat = static_cast<std::size_t>(basis.total_atoms);
  for (std::size_t atom = 0; atom < nat; ++atom) {
    double sum = 0.0;
    for (std::int64_t sh = basis.atom_shell_offsets[atom]; sh < basis.atom_shell_offsets[atom + 1u];
         ++sh) {
      sum += qsh[static_cast<std::size_t>(sh)];
    }
    qat[atom] = sum;
  }
}

void compute_mulliken_charges(const PreparedGfn1State& state, std::int32_t nspin,
                              const double* density, std::vector<double>& qsh_raw,
                              std::vector<double>& qat_raw) {
  const auto nat = static_cast<std::size_t>(state.basis.total_atoms);
  const auto nsh = static_cast<std::size_t>(state.basis.total_shells);
  const auto nao = static_cast<std::size_t>(state.basis.total_orbitals);
  const auto mat = nao * nao;

  std::fill(qsh_raw.begin(), qsh_raw.end(), 0.0);
  std::fill(qat_raw.begin(), qat_raw.end(), 0.0);

  if (nspin == 1) {
    for (std::size_t sh = 0; sh < nsh; ++sh) {
      qsh_raw[sh] = state.wfn_layout.reference_shell_occupations[sh];
    }
    for (std::size_t ket = 0; ket < nao; ++ket) {
      const auto sh = static_cast<std::size_t>(state.orbital_to_shell[ket]);
      double pop = 0.0;
      for (std::size_t bra = 0; bra < nao; ++bra) {
        pop += density[bra * nao + ket] * state.overlap[bra * nao + ket];
      }
      qsh_raw[sh] -= pop;
    }
    compute_atomic_charges_from_shells(state.basis, qsh_raw.data(), qat_raw.data());
  } else {
    for (std::size_t sh = 0; sh < nsh; ++sh) {
      qsh_raw[sh] = state.wfn_layout.reference_shell_occupations[sh];
    }
    const double* p_alpha = density;
    const double* p_beta = density + mat;
    for (std::size_t ket = 0; ket < nao; ++ket) {
      const auto sh = static_cast<std::size_t>(state.orbital_to_shell[ket]);
      double pop_a = 0.0;
      double pop_b = 0.0;
      for (std::size_t bra = 0; bra < nao; ++bra) {
        const double s_val = state.overlap[bra * nao + ket];
        pop_a += p_alpha[bra * nao + ket] * s_val;
        pop_b += p_beta[bra * nao + ket] * s_val;
      }
      qsh_raw[sh] -= (pop_a + pop_b);
      qsh_raw[nsh + sh] += (pop_b - pop_a);  // tblite convention: m = N_beta - N_alpha
    }
    compute_atomic_charges_from_shells(state.basis, qsh_raw.data(), qat_raw.data());
    compute_atomic_charges_from_shells(state.basis, qsh_raw.data() + nsh, qat_raw.data() + nat);
  }
}

generativeqc_xtb_status_t evaluate_potentials(PreparedGfn1State& state, std::int32_t nspin,
                                              const double* qsh_in, const double* qat_in,
                                              std::string& error) {
  const auto nat = static_cast<std::size_t>(state.basis.total_atoms);
  generativeqc_xtb_status_t status = gfn2::evaluate_es2_potential_system_cpu(
      state.es2_plan, state.es2_cache, 0, qsh_in, state.v_es2_sh.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  for (std::size_t atom = 0; atom < nat; ++atom) {
    const auto* el =
        params::find_element(static_cast<std::uint32_t>(state.key.atomic_numbers[atom]));
    if (!generated::evaluate_gfn1_es3_potential(el->gam3, qat_in[atom], &state.v_es3_at[atom])) {
      error = "GFN1-xTB generated ES3 potential evaluation failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
  }
#ifdef __EMSCRIPTEN__
  if (generativeqc::runtime::web_solvation::active_xtb()) {
    generativeqc::runtime::web_solvation::evaluate_xtb(qat_in, nat, state.v_es3_at.data());
  }
#endif

  std::fill(state.v_spin_sh.begin(), state.v_spin_sh.end(), 0.0);
  if (nspin == 2) {
    double spin_energy_unused = 0.0;
    status = gfn2::evaluate_spin_polarization_system_cpu(
        gfn2::make_spin_polarization_view(state.spin_plan), 0, qsh_in, spin_energy_unused,
        state.v_spin_sh.data(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t assemble_hamiltonian(PreparedGfn1State& state, std::int32_t nspin,
                                               std::string& error) {
  const auto nsh = static_cast<std::size_t>(state.basis.total_shells);
  const auto nao = static_cast<std::size_t>(state.basis.total_orbitals);
  const auto mat = nao * nao;

  for (std::int32_t spin = 0; spin < nspin; ++spin) {
    double* h_spin = state.hamiltonian.data() + static_cast<std::size_t>(spin) * mat;
    const double spin_sign = (nspin == 2) ? (spin == 0 ? 1.0 : -1.0) : 0.0;
    for (std::size_t row = 0; row < nao; ++row) {
      const auto r_sh = static_cast<std::size_t>(state.orbital_to_shell[row]);
      const auto r_at = static_cast<std::size_t>(state.orbital_to_atom[row]);
      const double r_vsh =
          state.v_es2_sh[r_sh] + spin_sign * (nspin == 2 ? state.v_spin_sh[nsh + r_sh] : 0.0);
      const double r_vat = state.v_es3_at[r_at];
      for (std::size_t col = row; col < nao; ++col) {
        const auto c_sh = static_cast<std::size_t>(state.orbital_to_shell[col]);
        const auto c_at = static_cast<std::size_t>(state.orbital_to_atom[col]);
        const double c_vsh =
            state.v_es2_sh[c_sh] + spin_sign * (nspin == 2 ? state.v_spin_sh[nsh + c_sh] : 0.0);
        const double c_vat = state.v_es3_at[c_at];

        const std::size_t fwd = row * nao + col;
        const std::size_t rev = col * nao + row;
        double shift = 0.0;
        if (!generated::gfn2_scalar_hamiltonian_update_tensor(state.overlap[fwd], r_vat, r_vsh,
                                                              c_vat, c_vsh, shift, shift)) {
          error = "GFN1-xTB Hamiltonian assembly overflowed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        const double h_val = state.h0_matrix[fwd] + shift;
        if (!std::isfinite(h_val)) {
          error = "GFN1-xTB Hamiltonian matrix element is not finite";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        h_spin[fwd] = h_val;
        h_spin[rev] = h_val;
      }
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t evaluate_electronic_free_energy(const PreparedGfn1State& state,
                                                          std::int32_t nspin, double temperature,
                                                          double entropy, double& free_energy,
                                                          std::string& error) {
  const auto nat = static_cast<std::size_t>(state.basis.total_atoms);
  const auto nao = static_cast<std::size_t>(state.basis.total_orbitals);
  const auto mat = nao * nao;

  double core_energy = 0.0;
  for (std::int32_t spin = 0; spin < nspin; ++spin) {
    const double* p_spin = state.wfn_view.density + static_cast<std::size_t>(spin) * mat;
    for (std::size_t idx = 0; idx < mat; ++idx) {
      if (!generated::gfn2_core_energy_update_tensor(p_spin[idx], state.h0_matrix[idx], core_energy,
                                                     core_energy)) {
        error = "GFN1-xTB core energy contraction overflowed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
    }
  }

  double es2_energy = 0.0;
  generativeqc_xtb_status_t status = gfn2::add_es2_energy_system_cpu(
      state.es2_plan, state.es2_cache, 0, state.qsh_raw.data(), es2_energy, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  double es3_energy = 0.0;
  for (std::size_t atom = 0; atom < nat; ++atom) {
    const auto* el =
        params::find_element(static_cast<std::uint32_t>(state.key.atomic_numbers[atom]));
    double atom_es3 = 0.0;
    if (!generated::evaluate_gfn1_es3_energy(el->gam3, state.qat_raw[atom], &atom_es3)) {
      error = "GFN1-xTB generated ES3 energy evaluation failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    es3_energy += atom_es3;
  }

  double spin_energy = 0.0;
  if (nspin == 2) {
    status = gfn2::add_spin_polarization_energy_system_cpu(
        gfn2::make_spin_polarization_view(state.spin_plan), 0, state.qsh_raw.data(), spin_energy,
        error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }

  double cpcm_energy = 0.0;
#ifdef __EMSCRIPTEN__
  if (generativeqc::runtime::web_solvation::active_xtb()) {
    cpcm_energy =
        generativeqc::runtime::web_solvation::evaluate_xtb(state.qat_raw.data(), nat, nullptr);
  }
#endif
  const double internal_energy = core_energy + es2_energy + es3_energy + spin_energy + cpcm_energy;
  if (!generated::compose_gfn2_scc_free_energy(temperature, entropy, internal_energy,
                                               free_energy)) {
    error = "GFN1-xTB electronic free-energy composition overflowed";
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

}  // namespace

struct Gfn1CpuExecutionCache::Impl {
  std::mutex mutex;
  bool has_backend = false;
  gfn2::CpuLinearAlgebraBackend backend;
  std::unique_ptr<PreparedGfn1State> state;

  generativeqc_xtb_status_t ensure_backend(std::string& error) {
    if (has_backend) return GENERATIVEQC_XTB_STATUS_SUCCESS;
    const generativeqc_xtb_status_t status = gfn2::make_mkl_rt_lp64_backend(backend, error);
    if (status == GENERATIVEQC_XTB_STATUS_SUCCESS) {
      has_backend = true;
    }
    return status;
  }

  generativeqc_xtb_status_t run_scc_loop(const Gfn1CpuRequest& request, bool start_warm,
                                         double& elec_energy, std::uint32_t& out_iterations,
                                         std::string& error) {
    auto& st = *state;
    const std::int32_t nspin = st.key.spin_channels;
    const auto nsh = static_cast<std::size_t>(st.basis.total_shells);
    const std::size_t qsh_len = static_cast<std::size_t>(nspin) * nsh;

    generativeqc_xtb_status_t status =
        gfn2::initialize_sad_multipole_state(st.wfn_layout, st.wfn_view, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

    if (start_warm && st.has_warm_qsh && st.warm_qsh.size() == qsh_len) {
      std::copy_n(st.warm_qsh.data(), qsh_len, st.wfn_view.qsh);
    }

    broyden::BroydenVectorView mix_vec{};
    mix_vec.workspace_base = st.wfn_view.workspace_base;
    mix_vec.workspace_size_bytes = st.wfn_view.workspace_size_bytes;
    mix_vec.field_count = 1u;
    mix_vec.fields[0] = st.wfn_view.qsh;
    if (broyden::initialize_broyden_state(st.broyden_plan, mix_vec, st.broyden_state, error) !=
        generativeqc::solver::BroydenResult::success) {
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }

    generativeqc_xtb_status_t sys_status = GENERATIVEQC_XTB_STATUS_SUCCESS;
    double chem_pot[2] = {0.0, 0.0};
    double entropy = 0.0;
    double band_energy = 0.0;
    double eig_free_energy = 0.0;
    gfn2::EigensolverThermodynamicsView thermo{&sys_status,  1u, chem_pot,         2u, &entropy, 1u,
                                               &band_energy, 1u, &eig_free_energy, 1u};

    double prev_free_energy = 0.0;
    bool converged = false;
    out_iterations = 0u;

    for (std::int32_t iter = 1; iter <= request.maximum_iterations; ++iter) {
      out_iterations = static_cast<std::uint32_t>(iter);

      compute_atomic_charges_from_shells(st.basis, st.wfn_view.qsh, st.qat_mixed.data());
      status = evaluate_potentials(st, nspin, st.wfn_view.qsh, st.qat_mixed.data(), error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

      status = assemble_hamiltonian(st, nspin, error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

      status = gfn2::solve_eigensystem_cpu(
          st.eigen_plan, 0, st.overlap_cache, st.geometry_generation, st.hamiltonian.data(),
          request.electronic_temperature, backend, st.eigen_work, st.wfn_view, thermo, error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
      if (sys_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
        error = "GFN1-xTB generalized eigensolver failed";
        return sys_status;
      }

      compute_mulliken_charges(st, nspin, st.wfn_view.density, st.qsh_raw, st.qat_raw);

      double cur_free_energy = 0.0;
      status = evaluate_electronic_free_energy(st, nspin, request.electronic_temperature, entropy,
                                               cur_free_energy, error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

      const double energy_change = std::abs(cur_free_energy - prev_free_energy);
      prev_free_energy = cur_free_energy;

      // Copy newly solved raw qsh into the wavefunction buffer for Broyden mixing.
      std::copy_n(st.qsh_raw.data(), qsh_len, st.wfn_view.qsh);
      const auto mix_res = broyden::mix_broyden_system(st.broyden_plan, 0, mix_vec,
                                                       st.broyden_state, st.broyden_work, error);
      if (mix_res != generativeqc::solver::BroydenResult::success ||
          st.broyden_state.system_statuses[0] != 0) {
        error = "GFN1-xTB Broyden charge mixing encountered a numerical failure";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }

      const double q_rms = st.broyden_state.residual_rms[0];
      if (energy_change <= request.energy_tolerance && q_rms <= request.charge_tolerance) {
        elec_energy = cur_free_energy;
        converged = true;
        break;
      }
    }

    if (!converged) {
      error = "GFN1-xTB SCC did not converge within maximum_iterations";
      return GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
    }
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
};

bool gfn1_model_electron_count(std::span<const std::int32_t> atomic_numbers, int charge,
                               std::int64_t& electron_count) noexcept {
  double total_ref = 0.0;
  for (std::int32_t z : atomic_numbers) {
    if (z <= 0) return false;
    const auto* element = params::find_element(static_cast<std::uint32_t>(z));
    if (element == nullptr || element->atomic_number != z) return false;
    const auto* shells = params::kShells.data() + element->shell_offset;
    for (std::size_t ls = 0; ls < element->shell_count; ++ls) {
      total_ref += shells[ls].reference_occupation;
    }
  }
  const double net = total_ref - static_cast<double>(charge);
  if (!std::isfinite(net) || net < -1.0e15 || net > 1.0e15) return false;
  electron_count = static_cast<std::int64_t>(std::llround(net));
  return true;
}

Gfn1CpuExecutionCache::Gfn1CpuExecutionCache() : impl_(std::make_unique<Impl>()) {}
Gfn1CpuExecutionCache::~Gfn1CpuExecutionCache() = default;
Gfn1CpuExecutionCache::Gfn1CpuExecutionCache(Gfn1CpuExecutionCache&&) noexcept = default;
Gfn1CpuExecutionCache& Gfn1CpuExecutionCache::operator=(Gfn1CpuExecutionCache&&) noexcept = default;

void Gfn1CpuExecutionCache::clear_warm_checkpoints() noexcept {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->state) {
    impl_->state->has_warm_qsh = false;
    impl_->state->warm_qsh.clear();
  }
}

Gfn1CpuResult Gfn1CpuExecutionCache::execute(const Gfn1CpuRequest& request) {
  Gfn1CpuResult out;
  std::lock_guard<std::mutex> lock(impl_->mutex);

  if (request.atomic_numbers.empty() ||
      request.positions.size() != 3u * request.atomic_numbers.size()) {
    out.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    out.detail = "GFN1-xTB requires non-empty atomic_numbers and 3*nat positions";
    return out;
  }
  for (double coord : request.positions) {
    if (!std::isfinite(coord)) {
      out.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      out.detail = "GFN1-xTB coordinates must be finite";
      return out;
    }
  }
  if (request.multiplicity == 0u || (request.spin_channels != 1 && request.spin_channels != 2) ||
      request.maximum_iterations <= 0 || request.mixer_history <= 0 || request.mixer_history > 64 ||
      !(request.energy_tolerance > 0.0) || !std::isfinite(request.energy_tolerance) ||
      !(request.charge_tolerance > 0.0) || !std::isfinite(request.charge_tolerance) ||
      !(request.electronic_temperature >= 0.0) || !std::isfinite(request.electronic_temperature)) {
    out.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    out.detail = "GFN1-xTB options contain invalid iteration, mixer, spin, or tolerance controls";
    return out;
  }

  std::string error;
  generativeqc_xtb_status_t status = impl_->ensure_backend(error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }

  TopologyKey key;
  key.atomic_numbers.assign(request.atomic_numbers.begin(), request.atomic_numbers.end());
  key.charge = request.charge;
  key.multiplicity = request.multiplicity;
  key.spin_channels = request.spin_channels;
  key.mixer_history = request.mixer_history;
  key.charge_tolerance = request.charge_tolerance;

  const bool reused = impl_->state != nullptr && impl_->state->key == key;
  if (!reused) {
    // Release any prior mismatched state before allocating the replacement,
    // and build into a temporary owner so any allocation failure or exception
    // immediately frees partially allocated workspaces.
    impl_->state.reset();
    auto candidate = std::make_unique<PreparedGfn1State>();
    status = build_prepared_state(key, *candidate, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }
    impl_->state = std::move(candidate);
  }
  out.workspace_reused = reused;

  auto& st = *impl_->state;
  st.geometry_generation += 1u;
  const std::size_t nat = request.atomic_numbers.size();
  const auto nsh = static_cast<std::size_t>(st.basis.total_shells);
  const auto nao = static_cast<std::size_t>(st.basis.total_orbitals);
  const auto mat = nao * nao;
  const std::int32_t nspin = key.spin_channels;

  // 1. Pairwise CN + nuclear repulsion (generated TensorIR + AD).
  double repulsion_energy = 0.0;
  status = evaluate_pair_cn_and_repulsion(
      request.atomic_numbers, request.positions, st.coordination_numbers, repulsion_energy,
      request.compute_forces ? st.grad_total.data() : nullptr, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }

  // 2. Halogen correction (generated TripletIR + reverse-mode VJP).
  double halogen_energy = 0.0;
  status = evaluate_halogen_correction(request.atomic_numbers, request.positions, halogen_energy,
                                       request.compute_forces ? st.grad_component.data() : nullptr,
                                       error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }
  if (request.compute_forces) {
    for (std::size_t i = 0; i < 3u * nat; ++i) st.grad_total[i] += st.grad_component[i];
  }

  // 3. Two-body D3(BJ) dispersion (shared compiler-owned D3(BJ) runtime).
  const disp::D3Parameters d3_params{params::kGlobal.dispersion_s6,
                                     params::kGlobal.dispersion_s8,
                                     params::kGlobal.dispersion_a1,
                                     params::kGlobal.dispersion_a2,
                                     params::kGlobal.dispersion_s9,
                                     kD3CnCutoffBohr,
                                     kD3PairCutoffBohr,
                                     0.0};
  double dispersion_energy = 0.0;
  const disp::D3Status d3_status = disp::evaluate_d3_bj(
      nat, request.atomic_numbers.data(), request.positions.data(), d3_params,
      disp::d3_host_tables(), st.d3_work.data(), st.d3_work.size(), &dispersion_energy,
      request.compute_forces ? st.grad_component.data() : nullptr);
  if (d3_status != disp::D3Status::success) {
    out.status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    out.detail = "GFN1-xTB D3(BJ) dispersion evaluation failed";
    return out;
  }
  if (request.compute_forces) {
    for (std::size_t i = 0; i < 3u * nat; ++i) st.grad_total[i] += st.grad_component[i];
  }

  // 4. STO-mG overlap, H0 core Hamiltonian, harmonic ES2 Coulomb matrix, and S Cholesky factor.
  status = common::evaluate_overlap_cpu(st.basis, st.integrals, request.positions.data(),
                                        st.overlap.data(), st.integral_work_buffer.data(),
                                        st.integral_work_buffer.size(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }

  status = gfn2::evaluate_h0_cpu(st.basis, st.integrals, st.h0_plan, request.positions.data(),
                                 st.coordination_numbers.data(), st.overlap.data(),
                                 st.h0_matrix.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }

  status = gfn2::update_es2_geometry_cache_cpu(
      st.es2_plan, request.positions.data(), st.geometry_generation, st.es2_matrix.data(),
      st.es2_matrix.size(), st.es2_workspace, st.es2_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }

  status = gfn2::factor_overlap_cpu(st.eigen_plan, st.overlap.data(), st.geometry_generation,
                                    impl_->backend, st.eigen_work, st.overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = status;
    out.detail = error;
    return out;
  }
  if (st.overlap_cache.system_statuses[0] != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    out.status = st.overlap_cache.system_statuses[0];
    out.detail = "GFN1-xTB overlap matrix Cholesky factorization failed";
    return out;
  }

  // 5. Self-consistent charge (SCC) fixed-point iteration.
  const bool try_warm = request.use_warm_start && st.has_warm_qsh;
  out.warm_start_used = try_warm;
  double elec_energy = 0.0;
  std::uint32_t iterations = 0u;
  status = impl_->run_scc_loop(request, try_warm, elec_energy, iterations, error);
  if (try_warm && request.allow_warm_fallback &&
      (status == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED ||
       status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED)) {
    out.warm_start_fallback = true;
    error.clear();
    status = impl_->run_scc_loop(request, false, elec_energy, iterations, error);
  }
  out.iterations = iterations;
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    if (request.update_warm_state) {
      st.has_warm_qsh = false;
      st.warm_qsh.clear();
    }
    out.status = status;
    out.detail = error;
    return out;
  }

  out.electronic_energy = elec_energy;
  out.repulsion_energy = repulsion_energy;
  out.dispersion_energy = dispersion_energy;
  out.halogen_energy = halogen_energy;
  out.energy = elec_energy + repulsion_energy + dispersion_energy + halogen_energy;
  out.converged = true;
  if (request.compute_atomic_charges) {
    out.atomic_charges.assign(st.qat_raw.begin(),
                              st.qat_raw.begin() + static_cast<std::ptrdiff_t>(nat));
  }
  out.shell_charges.assign(st.qsh_raw.begin(),
                           st.qsh_raw.begin() + static_cast<std::ptrdiff_t>(nsh));

  // 6. Stationary analytic forces (F = -dE/dR).
  if (request.compute_forces) {
    // Re-evaluate stationary potentials strictly at the converged raw charges.
    status = evaluate_potentials(st, nspin, st.qsh_raw.data(), st.qat_raw.data(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }

    if (nspin == 1) {
      std::copy_n(st.wfn_view.density, mat, st.total_density.data());
      std::copy_n(st.wfn_view.energy_weighted_density, mat, st.total_weighted_density.data());
    } else {
      const double* p_a = st.wfn_view.density;
      const double* p_b = st.wfn_view.density + mat;
      const double* w_a = st.wfn_view.energy_weighted_density;
      const double* w_b = st.wfn_view.energy_weighted_density + mat;
      for (std::size_t idx = 0; idx < mat; ++idx) {
        st.total_density[idx] = p_a[idx] + p_b[idx];
        st.spin_density[idx] = p_a[idx] - p_b[idx];
        st.total_weighted_density[idx] = w_a[idx] + w_b[idx];
      }
    }

    std::fill(st.overlap_adjoint.begin(), st.overlap_adjoint.end(), 0.0);
    std::fill(st.cn_adjoint.begin(), st.cn_adjoint.end(), 0.0);
    std::fill(st.grad_component.begin(), st.grad_component.end(), 0.0);

    // H0 direct polynomial gradient + dE/dCN + (dH0/dS)^T P.
    status = gfn2::add_h0_vjp_cpu(st.basis, st.integrals, st.h0_plan, request.positions.data(),
                                  st.coordination_numbers.data(), st.overlap.data(),
                                  st.total_density.data(), st.overlap_adjoint.data(),
                                  st.cn_adjoint.data(), st.grad_component.data(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }

    // Pulay -W and stationary Mulliken overlap potential adjoints.
    for (std::size_t idx = 0; idx < mat; ++idx) {
      st.overlap_adjoint[idx] -= st.total_weighted_density[idx];
    }
    for (std::size_t row = 0; row < nao; ++row) {
      const auto r_sh = static_cast<std::size_t>(st.orbital_to_shell[row]);
      const auto r_at = static_cast<std::size_t>(st.orbital_to_atom[row]);
      const double r_u = st.v_es2_sh[r_sh] + st.v_es3_at[r_at];
      const double r_vs = (nspin == 2) ? st.v_spin_sh[nsh + r_sh] : 0.0;
      for (std::size_t col = row; col < nao; ++col) {
        const auto c_sh = static_cast<std::size_t>(st.orbital_to_shell[col]);
        const auto c_at = static_cast<std::size_t>(st.orbital_to_atom[col]);
        const double c_u = st.v_es2_sh[c_sh] + st.v_es3_at[c_at];
        const std::size_t fwd = row * nao + col;
        const std::size_t rev = col * nao + row;
        const double pair_p = st.total_density[fwd] + (fwd == rev ? 0.0 : st.total_density[rev]);
        double inc = 0.0;
        if (!generated::gfn2_scalar_integral_vjp_tensor(0.0, r_u, 0.0, c_u, pair_p, inc)) {
          out.status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          out.detail = "GFN1-xTB stationary overlap adjoint overflowed";
          return out;
        }
        st.overlap_adjoint[fwd] += inc;
        if (nspin == 2) {
          const double c_vs = st.v_spin_sh[nsh + c_sh];
          const double pair_ps = st.spin_density[fwd] + (fwd == rev ? 0.0 : st.spin_density[rev]);
          double spin_inc = 0.0;
          if (!generated::gfn2_scalar_integral_vjp_tensor(0.0, r_vs, 0.0, c_vs, pair_ps,
                                                          spin_inc)) {
            out.status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
            out.detail = "GFN1-xTB stationary spin overlap adjoint overflowed";
            return out;
          }
          st.overlap_adjoint[fwd] += spin_inc;
        }
      }
    }

    status = common::add_overlap_gradient_cpu(st.basis, st.integrals, request.positions.data(),
                                              st.overlap_adjoint.data(), st.grad_component.data(),
                                              st.integral_work_buffer.data(),
                                              st.integral_work_buffer.size(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }

    status = add_cn_chain_rule_gradient(request.atomic_numbers, request.positions,
                                        st.cn_adjoint.data(), st.grad_component.data(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }
    for (std::size_t i = 0; i < 3u * nat; ++i) st.grad_total[i] += st.grad_component[i];

    // Fixed-q harmonic ES2 gradient.
    std::fill(st.grad_component.begin(), st.grad_component.end(), 0.0);
    status = gfn2::add_es2_gradient_cpu(st.es2_plan, st.es2_cache, request.positions.data(),
                                        st.geometry_generation, st.qsh_raw.data(),
                                        st.grad_component.data(), st.es2_workspace, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      out.status = status;
      out.detail = error;
      return out;
    }
    for (std::size_t i = 0; i < 3u * nat; ++i) st.grad_total[i] += st.grad_component[i];
#ifdef __EMSCRIPTEN__
    if (generativeqc::runtime::web_solvation::active_xtb()) {
      generativeqc::runtime::web_solvation::add_xtb_gradient(
          st.qat_raw.data(), nat, st.grad_total.data(), st.grad_total.size());
    }
#endif

    out.forces.resize(3u * nat);
    for (std::size_t i = 0; i < 3u * nat; ++i) {
      if (!std::isfinite(st.grad_total[i])) {
        out.status = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        out.detail = "GFN1-xTB analytic force is not finite";
        return out;
      }
      out.forces[i] = -st.grad_total[i];
    }
  }

  // Publish the warm seed only after both SCC and optional force assembly succeed
  // so failed executions never overwrite a previously retained seed.
  if (request.update_warm_state) {
    st.warm_qsh.assign(st.qsh_raw.begin(), st.qsh_raw.end());
    st.has_warm_qsh = true;
  }

  out.status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  return out;
}

}  // namespace generativeqc::xtb::detail::gfn1
