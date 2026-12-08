#pragma once

#include <cstddef>

namespace generativeqc::tensor {

// Portable double-double compensated row-major GEMM:
//   C = beta * C + alpha * op(A) * op(B)
// Uses TwoProd (FMA) + TwoSum accumulation to suppress catastrophic cancellation
// (e.g. cond(J) ~ 1e10 inverse-Cholesky DF pair contractions) and deterministic
// row-partitioned host parallelism on native builds (bitwise identical across
// thread counts).
void cpu_gemm_compensated(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda, const double* b,
                          std::size_t ldb, double beta, double* c, std::size_t ldc);

}  // namespace generativeqc::tensor
