#pragma once

namespace generativeqc::dft {

/** Point result in spin density, Cartesian density gradient and kinetic-density conventions.
 * The kinetic coefficient is vtau/2 for the native weak-form Fock assembly. */
struct SemilocalPointValue {
  double energy{};
  double rho[2]{};
  double gradient[2][3]{};
  double kinetic[2]{};
};

}  // namespace generativeqc::dft
