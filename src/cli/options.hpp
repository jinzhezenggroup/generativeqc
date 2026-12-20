#ifndef GENERATIVEQC_CLI_OPTIONS_HPP
#define GENERATIVEQC_CLI_OPTIONS_HPP

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/ks.hpp"
#include "methods/named_ks_catalog.hpp"
#include "scf/default_controls.hpp"

namespace generativeqc::cli {

namespace method_generated = methods::named_ks;

class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Both execution and dry-run planning resolve the same scientific inputs.
struct RunOptions {
  std::string input;
  std::string method_name{"gfn2-xtb"};
  generativeqc_method method{GENERATIVEQC_METHOD_GFN2_XTB};
  std::string basis_name{"sto-3g"};
  std::string auxiliary_basis_name;
  generativeqc_basis_representation representation{GENERATIVEQC_BASIS_CARTESIAN};
  generativeqc_density_fitting_mode density_fitting{GENERATIVEQC_DENSITY_FITTING_NONE};
  generativeqc_ks_exchange_provider exchange_provider{GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT};
  generativeqc_backend backend{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  int device_id{0};
  int charge{0};
  std::uint32_t multiplicity{1};
  std::optional<std::uint32_t> max_iterations;
  std::optional<double> energy_tolerance;
  std::optional<double> density_tolerance;
  std::optional<double> screening_tolerance;
  bool input_angstrom{true};
  bool basis_explicit{false};
  bool auxiliary_basis_explicit{false};
  bool representation_explicit{false};
  bool density_fitting_explicit{false};
  const method_generated::Method* composition{nullptr};
  // A method-defined orbital template can also serve a cheaper Gaussian
  // optimization stage; its source stays separate from that stage's model.
  const method_generated::Method* basis_program{nullptr};
  bool grid_explicit{false};
  generativeqc::KsGrid grid{};
  std::optional<generativeqc::KsGrid> nonlocal_grid;
  bool forces{false};
  bool json{false};
  std::uint32_t diis_history{8};
  // Zero kind preserves the CLI's core-density start. A selected provider is
  // copied by native preparation; these controls never alter the target SCF.
  generativeqc_initial_guess_options initial_guess = [] {
    generativeqc_initial_guess_options value{};
    value.struct_size = sizeof(value);
    value.abi_version = GENERATIVEQC_ABI_VERSION;
    return value;
  }();
  std::string initial_guess_name{"none"};
  bool automatic_initial_guess() const noexcept { return initial_guess_name == "auto"; }
  bool initial_guess_explicit{false}, initial_guess_controls_explicit{false};
  std::uint32_t batch{1};
  std::optional<std::uint64_t> host_bytes, device_bytes, pinned_host_bytes;
  std::optional<std::uint64_t> owned_device_bytes;
  std::uint64_t cpu_packed_eri_bytes{0};
  std::uint64_t cpu_shell_eri_cache_bytes{};
  std::uint64_t host_reserve_bytes{0}, device_reserve_bytes{0};
  double headroom_fraction{0};
  generativeqc_precision_mode precision{GENERATIVEQC_PRECISION_FP64};
  std::uint64_t correlation_memory_bytes{0}, density_fitting_memory_bytes{0};
  std::uint64_t nonlocal_memory_bytes{256ull << 20}, dispersion_memory_bytes{256ull << 20};
  double density_fitting_threshold{1e-10}, mp2_denominator_threshold{1e-10};
  std::uint32_t ccsd_max_iterations{100}, ccsd_diis_history{6};
  double ccsd_energy_tolerance{1e-11}, ccsd_residual_tolerance{1e-9};
  double ccsd_denominator_threshold{1e-10}, ccsd_damping{0}, ccsd_level_shift{0};
  // Native geometry optimization controls; ignored by singlepoints.
  // Empty stages chooses the automatic GFN2 / PBE / target planner.
  struct GeometryConstraintOption {
    enum class Kind { Distance, Angle, Dihedral };
    Kind kind{Kind::Distance};
    std::array<int, 4> atoms{};
    // Raw CLI target: Distance in --units (Angstrom/Bohr); Angle/Dihedral in degrees.
    std::optional<double> target;
  };
  std::string optimization_stages;
  std::string preopt_basis_name;
  std::string optimization_output;
  std::uint32_t optimization_max_steps{80};
  double optimization_fmax{3e-4};                  // Hartree/Bohr
  double optimization_max_step{0.35};              // Bohr per atom
  double optimization_constraint_tolerance{1e-6};  // Bohr / rad
  std::vector<GeometryConstraintOption> optimization_constraints;
  bool optimization_plan_only{false};
};

inline System create_method_basis_system(Context& context, std::span<const generativeqc_atom> atoms,
                                         const RunOptions& options) {
  const auto& program = *options.basis_program;
  generativeqc_named_ks_descriptor named{};
  named.struct_size = sizeof(named);
  named.abi_version = GENERATIVEQC_ABI_VERSION;
  named.name = program.name.data();
  named.identity = program.identity.data();
  return System(context, atoms, named, options.charge, options.multiplicity);
}

// One policy for run/optimize and resource planning; independent of numerical
// screening, which retains its existing CLI defaults. Correlated methods
// deliberately keep their tighter reference-orbital stopping conditions.
struct ScfConvergenceControls {
  double energy_tolerance;
  double density_tolerance;
};

[[nodiscard]] inline ScfConvergenceControls resolve_scf_convergence(const RunOptions& options,
                                                                    bool correlated) noexcept {
  const auto defaults = scf::defaults::for_method(options.method);
  const double default_energy = correlated ? 1.0e-12 : defaults.energy;
  const double default_density = correlated ? 1.0e-10 : defaults.density;
  return {options.energy_tolerance.value_or(default_energy),
          options.density_tolerance.value_or(default_density)};
}

}  // namespace generativeqc::cli
#endif
