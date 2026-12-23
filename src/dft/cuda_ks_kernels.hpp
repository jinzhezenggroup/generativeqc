#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace generativeqc::dft::cuda_ks_detail {
/** Detect numerical core-spectrum ties touching the beta frontier. The cold
 * seed, not the physical Hamiltonian, may resolve this otherwise arbitrary
 * gauge. Both adjacent occupied/virtual clusters participate in the check. */
void core_guess_frontier_tie(cudaStream_t stream, std::size_t dimension, int occupied_beta,
                             const double* energies, int* tied);
/** Deterministic 1e-8-Eh diagonal tie-break in the orthogonal cold-guess basis.
 * Never apply this to an SCF, DIIS, final-state or response Fock matrix. */
void break_core_guess_ties(cudaStream_t stream, std::size_t dimension, double* core_guess);
/** Fix each cold orbital's arbitrary sign before mixing distinct columns.
 * The first AO among numerically tied largest components defines its phase. */
void orient_core_guess_orbitals(cudaStream_t stream, std::size_t dimension, double* coefficients);

struct Scalars {
  double one_electron{}, hartree{}, exact_exchange{}, xc{};
  double residual{}, density_change{};
  double residual_rms{}, density_rms{};
  // Snapshot admission checks the largest AO commutator entry, not its RMS.
  double maximum_residual{};
  double orbital_gradient{};
  double frontier_gap{};
  double electrons[2]{}, grid_electrons[2]{};
  double energy_change{};
  int failure{};
  // Preserve the unrounded compensated electronic trace for convergence.
  double electronic_energy{}, electronic_energy_correction{};
  double spin_overlap_trace{};
  double periodic_energy{};
};

struct Control {
  double previous_energy{};
  double previous_energy_correction{};
  std::uint32_t iterations{};
  int active{}, converged{}, failed{};
};

void reset_control(cudaStream_t stream, unsigned spins, int occupied_alpha, int occupied_beta,
                   Control* control, std::uint8_t* enabled, std::uint8_t* spin_enabled);
/** Merge independently integrated AO potentials and energies. Electron counts
 * remain those of the primary quadrature; either numerical error invalidates it. */
void merge_grid_contributions(cudaStream_t stream, std::size_t elements, double* potential,
                              double* totals, int* error, const double* nonlocal_potential,
                              const double* nonlocal_totals, const int* nonlocal_error);
void assemble_fock(cudaStream_t stream, std::size_t n, unsigned spins, const double* hcore,
                   const double* coulomb, const double* exchange, double exchange_coefficient,
                   const double* range_exchange, double range_exchange_coefficient,
                   const double* potential, const std::uint8_t* enabled, double* fock);
/** Sum alpha and beta spin densities into a single total-density matrix on device. */
void sum_spin_density(cudaStream_t stream, std::size_t matrix, const double* density,
                      const std::uint8_t* enabled, double* total_density_out);
/** Evaluate periodic Lowdin charges q_I = Z_I^ion - sum_{mu in I} (S^{1/2} D S^{1/2})_{mu,mu}
 * from precomputed sh_d = S^{1/2} D_tot and symmetric s_half = S^{1/2}, along with
 * V_I = b_I + (A q)_I and E_per = q^T b + 0.5 * q^T A q. */
void periodic_lowdin_charges_and_potential(cudaStream_t stream, std::size_t n, std::size_t natoms,
                                           const std::uint32_t* ao_atom,
                                           const double* ionic_charges, const double* b_shift,
                                           const double* a_response, const double* sh_d,
                                           const double* s_half, const std::uint8_t* enabled,
                                           double* scratch_q, double* scratch_v,
                                           double* periodic_energy_out);
/** Compute out[mu, nu] = v_atom[ao_atom[mu]] * s_half[mu, nu] on device. */
void periodic_lowdin_scale_rows(cudaStream_t stream, std::size_t n, const std::uint32_t* ao_atom,
                                const double* v_atom, const double* s_half,
                                const std::uint8_t* enabled, double* out);
/** Subtract symmetrized S^{1/2} diag(V) S^{1/2} from every spin block of fock on device. */
void periodic_lowdin_sub_fock(cudaStream_t stream, std::size_t n, unsigned spins,
                              const double* df_mat, const std::uint8_t* enabled, double* fock);
/** Closed-shell D(angle) = D + 2(c'c'^T - hh^T), c' = cos(angle) h + sin(angle) l.
 * homo/lumo are contiguous S-orthonormal AO columns of one canonical frame.
 * D(0) is D bit for bit; the S-weighted electron count is unchanged. */
void frontier_rotation_density(cudaStream_t stream, std::size_t dimension, const double* density,
                               const double* homo, const double* lumo, double angle,
                               double* output);
/** Write c'(angle) = cos(angle) * homo + sin(angle) * lumo into output[0..dimension).
 * Enables occupied-factor RI-K evaluation for the exact rotated closed-shell state
 * without mutating the canonical eigenframe or staged force scratch. */
void frontier_rotation_orbital_column(cudaStream_t stream, std::size_t dimension,
                                      const double* homo, const double* lumo, double angle,
                                      double* output);
/** Retain a cold-start proposal in otherwise idle DIIS storage. Physical F[D]
 * is immutable; the first/last undamped sweeps never read uninitialized history.
 * The owner must retire this scratch role before admitting Pulay history. */
void cold_start_fock(cudaStream_t stream, std::size_t elements, const double* physical_fock,
                     double* previous_proposal, double* proposal, bool damp);
void stabilize_uks_proposal(cudaStream_t stream, std::size_t n, const double* overlap,
                            const double* occupied_projector, const std::uint8_t* enabled,
                            double* proposal_fock);
/** Inspect the sorted Aufbau spectrum without transferring orbital arrays. */
void uks_frontier_gap(cudaStream_t stream, std::size_t dimension, int alpha, int beta,
                      const double* energies, const std::uint8_t* enabled, Scalars* output);
/** Move the integer-occupied root first in column-major SCF storage. Two
 * spin-by-dimension scratch vectors are borrowed from the caller. */
void follow_uks_root(cudaStream_t stream, std::size_t dimension, int alpha, int beta,
                     const double* metric_coefficients, const double* projected_coefficients,
                     const double* coefficients, const double* energies,
                     const std::uint8_t* enabled, double* scores, double* selected,
                     double* ordered_coefficients, double* ordered_energies);
void diagnostics(cudaStream_t stream, std::size_t n, unsigned spins, const double* density,
                 const double* proposal, const double* residual, const double* hcore,
                 const double* overlap, const double* coulomb, const double* exchange,
                 double exchange_coefficient, const double* range_exchange,
                 double range_exchange_coefficient, const double* xc_totals, const int* xc_error,
                 const int* jk_error, const int* range_jk_error, const int* nonlocal_domain_error,
                 const int* nonlocal_pair_error, const int* solver_info,
                 const std::uint8_t* enabled, Scalars* output, bool retain_orbital_gradient = false,
                 bool retain_spin_overlap_trace = false, const double* periodic_energy = nullptr);
/** Reduce Tr((S D_alpha)(S D_beta)) from [S D_alpha, S D_beta] into Scalars. */
void spin_overlap_trace(cudaStream_t stream, std::size_t n, const double* overlap_density,
                        const std::uint8_t* enabled, Scalars* output);
/** Reduce X^T(FDS-SDF)X without retaining an extra resident matrix. */
void orbital_gradient(cudaStream_t stream, std::size_t n, const double* transformed_residual,
                      const std::uint8_t* enabled, Scalars* output);
void advance(cudaStream_t stream, std::size_t n, unsigned spins, double nuclear_repulsion,
             int occupied_alpha, int occupied_beta, double energy_tolerance,
             double density_tolerance, unsigned max_iterations, bool warm_updates, Scalars* current,
             Control* control, const double* proposal, double* density, double* warm,
             std::uint8_t* enabled, std::uint8_t* spin_enabled);
}  // namespace generativeqc::dft::cuda_ks_detail
