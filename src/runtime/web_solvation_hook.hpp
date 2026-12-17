#pragma once

#include <cstddef>
#include <utility>

namespace generativeqc::runtime::web_solvation {

#ifdef __EMSCRIPTEN__

/** Thread-local C-PCM implicit solvation callbacks installed by the browser
 * WASM bridge for one calculation. Strictly compiled out on native builds so
 * desktop/CUDA solvers and ABIs have zero overhead or behavioral change. */
struct AoCallbacks {
  void* context{nullptr};
  // Given total AO density matrix D = P_alpha + P_beta (row-major nbf x nbf),
  // accumulate the symmetric reaction-field potential V_cpcm into v_fock_add
  // (length nbf*nbf) and write:
  //   e_pol     = 0.5 * q^T V_mol(D)   (full electrostatic solvation free energy)
  //   e_nuc_pol = 0.5 * q^T V_nuc      (nuclear contribution for HF 0.5*Tr(D(H+F)))
  void (*evaluate_ao)(void* ctx, const double* density_total, std::size_t nbf, double* v_fock_add,
                      double& e_pol, double& e_nuc_pol){nullptr};
  // Given converged total AO density D (row-major nbf x nbf), accumulate the
  // explicit fixed-density C-PCM nuclear gradient dG_pol/dR|_D into grad_out.
  void (*add_ao_gradient)(void* ctx, const double* density_total, std::size_t nbf, double* grad_out,
                          std::size_t ncoord){nullptr};
};

struct XtbCallbacks {
  void* context{nullptr};
  // Given net Mulliken atomic charges q_at (length natoms), accumulate the
  // reaction-field atomic potential v_solv_A = dG_pol/dq_A into atomic_pot_add
  // (when non-null) and return G_pol = 0.5 * q_surf^T V(q_at).
  double (*evaluate_xtb)(void* ctx, const double* atomic_charges, std::size_t natoms,
                         double* atomic_pot_add){nullptr};
  // Given converged net Mulliken atomic charges q_at, accumulate the explicit
  // fixed-charge C-PCM nuclear gradient dG_pol/dR|_q into grad_out.
  void (*add_xtb_gradient)(void* ctx, const double* atomic_charges, std::size_t natoms,
                           double* grad_out, std::size_t ncoord){nullptr};
};

inline thread_local AoCallbacks current_ao{};
inline thread_local XtbCallbacks current_xtb{};

class AoScope {
 public:
  explicit AoScope(AoCallbacks callbacks) : previous_(std::exchange(current_ao, callbacks)) {}
  ~AoScope() { current_ao = previous_; }
  AoScope(const AoScope&) = delete;
  AoScope& operator=(const AoScope&) = delete;

 private:
  AoCallbacks previous_;
};

class XtbScope {
 public:
  explicit XtbScope(XtbCallbacks callbacks) : previous_(std::exchange(current_xtb, callbacks)) {}
  ~XtbScope() { current_xtb = previous_; }
  XtbScope(const XtbScope&) = delete;
  XtbScope& operator=(const XtbScope&) = delete;

 private:
  XtbCallbacks previous_;
};

inline bool active_ao() noexcept {
  return current_ao.context != nullptr && current_ao.evaluate_ao != nullptr;
}

inline void evaluate_ao(const double* density_total, std::size_t nbf, double* v_fock_add,
                        double& e_pol, double& e_nuc_pol) {
  current_ao.evaluate_ao(current_ao.context, density_total, nbf, v_fock_add, e_pol, e_nuc_pol);
}

inline void add_ao_gradient(const double* density_total, std::size_t nbf, double* grad_out,
                            std::size_t ncoord) {
  if (current_ao.context != nullptr && current_ao.add_ao_gradient != nullptr) {
    current_ao.add_ao_gradient(current_ao.context, density_total, nbf, grad_out, ncoord);
  }
}

inline bool active_xtb() noexcept {
  return current_xtb.context != nullptr && current_xtb.evaluate_xtb != nullptr;
}

inline double evaluate_xtb(const double* atomic_charges, std::size_t natoms,
                           double* atomic_pot_add) {
  return current_xtb.evaluate_xtb(current_xtb.context, atomic_charges, natoms, atomic_pot_add);
}

inline void add_xtb_gradient(const double* atomic_charges, std::size_t natoms, double* grad_out,
                             std::size_t ncoord) {
  if (current_xtb.context != nullptr && current_xtb.add_xtb_gradient != nullptr) {
    current_xtb.add_xtb_gradient(current_xtb.context, atomic_charges, natoms, grad_out, ncoord);
  }
}

#endif

}  // namespace generativeqc::runtime::web_solvation
