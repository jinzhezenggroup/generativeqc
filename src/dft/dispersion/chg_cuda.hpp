#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace generativeqc::dft::dispersion {

/** Retained, bounded CUDA CHG (ωB97X-D) dispersion runtime owner.
 *
 * Pairwise equations, compiler-AD radial scatter coefficients, parameter
 * tables, and device kernels are emitted into ``generated_chg_dispersion.hpp``
 * by ``python/generativeqc_compiler/geometry/chg_dispersion.py``. This owner
 * manages only device/stream/buffer lifetime, coordinate uploads, and
 * status-gated readback.
 */
class ChgCudaPlan {
 public:
  static std::size_t numeric_bytes(std::size_t atoms, bool second_order = false);
  ChgCudaPlan(int device, std::span<const std::int32_t> numbers, std::size_t maximum_bytes,
              bool second_order = false);
  ~ChgCudaPlan();
  ChgCudaPlan(const ChgCudaPlan&) = delete;
  ChgCudaPlan& operator=(const ChgCudaPlan&) = delete;
  void execute(std::span<const double> xyz, double& energy, std::span<double> gradient);
  /** Apply the analytic Cartesian Hessian of CHG dispersion without materializing
   * an N^2 matrix. Requires ``second_order = true`` capacity reservation at construction. */
  void apply_hessian(std::span<const double> xyz, std::span<const double> direction,
                     std::span<double> output);
  /** Launch the compiler-generated Hessian-action kernel on a caller-owned CUDA stream
   * (passed opaquely as ``void*`` to keep this header backend-neutral), borrowing only
   * immutable element tables. Returns the CUDA error code cast to ``int`` (0 == cudaSuccess). */
  int launch_hessian_device(const double* xyz, const double* direction, double* output,
                            int* statuses, void* stream) const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace generativeqc::dft::dispersion
