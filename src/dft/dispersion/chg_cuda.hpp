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
  static std::size_t numeric_bytes(std::size_t atoms);
  ChgCudaPlan(int device, std::span<const std::int32_t> numbers, std::size_t maximum_bytes);
  ~ChgCudaPlan();
  ChgCudaPlan(const ChgCudaPlan&) = delete;
  ChgCudaPlan& operator=(const ChgCudaPlan&) = delete;
  void execute(std::span<const double> xyz, double& energy, std::span<double> gradient);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace generativeqc::dft::dispersion
