/** CUDA device kernels and stream-ordered launchers for DF shell-pair and
 *  auxiliary radial envelope screening norms (split out of
 *  df_gradient_bridge.cu so the ~2.7k LOC host orchestration compiles with
 *  the host C++ compiler). */

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "generated_df_pair_screening.cuh"
#include "scf/cuda/df_shell_derivatives.cuh"

namespace generativeqc::scf::detail {
namespace {

/** Prepare shell envelopes once, independently of auxiliary panels and weights.
 * Native code owns normalized-basis traversal and storage. The compiler owns
 * the radial envelope and raised/lowered center derivative mathematics.
 */
__global__ void build_df_pair_force_norms(DfShellBasisView view, const double* positions,
                                          std::size_t shells, double* output) {
  const auto index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= shells * (shells + 1) / 2) return;
  auto first = static_cast<std::size_t>((sqrt(8.0 * index + 1) - 1) * .5);
  while (first * (first + 1) / 2 > index) --first;
  while ((first + 1) * (first + 2) / 2 <= index) ++first;
  const auto second = index - first * (first + 1) / 2;
  const auto& b = view.basis;
  const auto* a_power = b.term_angular + view.ao_offsets[first] * view.expansion_terms * 3;
  const auto* b_power = b.term_angular + view.ao_offsets[second] * view.expansion_terms * 3;
  const unsigned la = a_power[0] + a_power[1] + a_power[2];
  const unsigned lb = b_power[0] + b_power[1] + b_power[2];
  double distance2 = 0;
  for (unsigned axis = 0; axis < 3; ++axis) {
    const double delta =
        positions[3 * b.shell_atoms[first] + axis] - positions[3 * b.shell_atoms[second] + axis];
    distance2 += delta * delta;
  }
  const double distance = sqrt(distance2);
  double bound = 0;
  for (auto ia = b.primitive_offsets[first]; ia < b.primitive_offsets[first + 1]; ++ia)
    for (auto ib = b.primitive_offsets[second]; ib < b.primitive_offsets[second + 1]; ++ib) {
      const double coefficient = fabs(b.coefficients[ia] * b.coefficients[ib]);
      // A product underflow must never hide a later large normalization factor.
      if (!coefficient && b.coefficients[ia] && b.coefficients[ib]) {
        bound = HUGE_VAL;
        continue;
      }
      bound += generated_df_screening::radial_pair_derivative_norm(
          la, lb, b.exponents[ia], b.exponents[ib], distance, coefficient);
    }
  output[first * shells + second] = output[second * shells + first] = bound;
}

__global__ void build_df_auxiliary_value_norms(DfShellBasisView view, std::size_t shells,
                                               double* output) {
  const auto shell = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (shell >= shells) return;
  const auto& b = view.basis;
  const auto* power = b.term_angular + view.ao_offsets[shell] * view.expansion_terms * 3;
  const unsigned angular = power[0] + power[1] + power[2];
  double bound = 0;
  for (auto p = b.primitive_offsets[shell]; p < b.primitive_offsets[shell + 1]; ++p)
    bound += generated_df_screening::radial_pair_norm(angular, 0, b.exponents[p], 0, 0,
                                                      fabs(b.coefficients[p]));
  output[shell] = bound;
}

}  // namespace

void launch_build_df_pair_force_norms(DfShellBasisView view, const double* positions,
                                      std::size_t shells, double* output, cudaStream_t stream) {
  build_df_pair_force_norms<<<(shells * (shells + 1) / 2 + 127) / 128, 128, 0, stream>>>(
      view, positions, shells, output);
}

void launch_build_df_auxiliary_value_norms(DfShellBasisView view, std::size_t shells,
                                           double* output, cudaStream_t stream) {
  build_df_auxiliary_value_norms<<<(shells + 127) / 128, 128, 0, stream>>>(view, shells, output);
}

}  // namespace generativeqc::scf::detail
