#pragma once

namespace generativeqc::scf::initial_guess {

/** Thread-local opt-in toggle for broken-symmetry singlet UHF/UKS frontier
 * orbital mixing (45 deg HOMO/LUMO rotation on the beta channel when
 * alpha_occupied == beta_occupied). Inactive by default so ordinary singlet
 * UHF/UKS calculations are untouched. */
inline thread_local bool tls_broken_symmetry_singlet = false;

inline bool broken_symmetry_singlet() noexcept { return tls_broken_symmetry_singlet; }

class BrokenSymmetryScope {
 public:
  explicit BrokenSymmetryScope(bool enabled) noexcept : previous_(tls_broken_symmetry_singlet) {
    tls_broken_symmetry_singlet = enabled;
  }
  ~BrokenSymmetryScope() noexcept { tls_broken_symmetry_singlet = previous_; }
  BrokenSymmetryScope(const BrokenSymmetryScope&) = delete;
  BrokenSymmetryScope& operator=(const BrokenSymmetryScope&) = delete;

 private:
  bool previous_;
};

}  // namespace generativeqc::scf::initial_guess
