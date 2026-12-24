#ifndef GENERATIVEQC_DFT_PERIODIC_RESPONSE_CUDA_HPP
#define GENERATIVEQC_DFT_PERIODIC_RESPONSE_CUDA_HPP

#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"

namespace generativeqc::dft {

#if GENERATIVEQC_HAS_CUDA

/** GPU-resident periodic linear-response kernel engine for Sternheimer CPKS HVP
 * and primitive-cell q-point DFPT.
 *
 * Accelerates both linearized kernel operators inside the Sternheimer PCG loop:
 *  1. Linearized RS-GDF Coulomb J response (complex q-point L(k+q, k) via
 *     cublasZgemv, or q = 0 Hermitian-packed L(k) via cublasDgemv + pack/unpack).
 *  2. Linearized periodic Becke f_xc kernel contraction via cuBLAS ZGEMM +
 *     fused pointwise 5x5 XC Hessian kernels, retaining full AO tables on GPU
 *     when the unit-cell AO grid fits in memory and streaming tiles otherwise.
 */
class PeriodicResponseCudaEngine {
 public:
  PeriodicResponseCudaEngine();
  ~PeriodicResponseCudaEngine();
  PeriodicResponseCudaEngine(const PeriodicResponseCudaEngine&) = delete;
  PeriodicResponseCudaEngine& operator=(const PeriodicResponseCudaEngine&) = delete;

  bool init(int device_id, std::string& error);

  /** Upload single-q RS-GDF complex factors L_r(k_m + q, k_m) [nk][rank * nbf * nbf]. */
  bool upload_q_gdf(std::size_t nbf, std::size_t rank,
                    const std::vector<core::PeriodicKPoint>& kpoints,
                    const std::vector<std::vector<std::complex<double>>>& l_kq, std::string& error);

  /** Execute dJ^q(k_m + q, k_m) = L(k_m + q, k_m) * sum_n w_n L(k_n + q, k_n)^H dD(k_n + q, k_n)
   * on the GPU via cublasZgemv. */
  bool apply_coulomb_j_q(const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
                         std::vector<std::vector<std::complex<double>>>& delta_j_kq,
                         std::string& error);

  /** Upload q = 0 Hermitian-packed real/imag RS-GDF factors L_re/L_im [nk][nbf_pair * rank]. */
  bool upload_k0_gdf(std::size_t nbf, std::size_t nbf_pair, std::size_t rank,
                     const std::vector<core::PeriodicKPoint>& kpoints,
                     const std::vector<std::vector<double>>& l_re_k,
                     const std::vector<std::vector<double>>& l_im_k, std::string& error);

  /** Execute q = 0 Hermitian RS-GDF Coulomb J[dD] on the GPU via cublasDgemv. */
  bool apply_coulomb_j_k0(const std::vector<std::vector<std::complex<double>>>& delta_d_k,
                          std::vector<std::vector<std::complex<double>>>& delta_j_k,
                          std::string& error);

  /** Upload periodic 5x5 f_xc Hessian cache [npts * 25] and allocate GPU tile scratch. */
  bool init_xc_kernel(std::size_t nk, std::size_t nbf, std::size_t npts,
                      std::size_t max_tile_points, bool needs_tau,
                      const std::vector<core::PeriodicKPoint>& kpoints,
                      const std::vector<double>& hess_w, std::string& error);

  /** Optional: upload full cached Bloch AO tables once to avoid per-iteration H2D transfers. */
  bool upload_xc_ao_cached(bool same_bra_ket,
                           const std::vector<std::vector<std::complex<double>>>& val_bra,
                           const std::vector<std::vector<std::complex<double>>>& gx_bra,
                           const std::vector<std::vector<std::complex<double>>>& gy_bra,
                           const std::vector<std::vector<std::complex<double>>>& gz_bra,
                           const std::vector<std::vector<std::complex<double>>>& val_ket,
                           const std::vector<std::vector<std::complex<double>>>& gx_ket,
                           const std::vector<std::vector<std::complex<double>>>& gy_ket,
                           const std::vector<std::vector<std::complex<double>>>& gz_ket,
                           std::string& error);

  /** Execute full device-resident f_xc kernel contraction when AO tables were cached on GPU. */
  bool apply_xc_kernel_kq_cached(const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
                                 std::vector<std::vector<std::complex<double>>>& delta_vxc_kq,
                                 std::string& error);

  /** Begin tiled GPU f_xc accumulation (zero device accumulators and upload delta_d_kq once). */
  bool begin_xc_tiles(const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
                      std::string& error);

  /** Process one grid tile [g0, g0 + tile_n) on GPU and accumulate into device delta_vxc_kq. */
  bool accumulate_xc_tile(std::size_t g0, std::size_t tile_n, bool same_bra_ket,
                          const std::vector<std::vector<std::complex<double>>>& val_bra,
                          const std::vector<std::vector<std::complex<double>>>& gx_bra,
                          const std::vector<std::vector<std::complex<double>>>& gy_bra,
                          const std::vector<std::vector<std::complex<double>>>& gz_bra,
                          const std::vector<std::vector<std::complex<double>>>& val_ket,
                          const std::vector<std::vector<std::complex<double>>>& gx_ket,
                          const std::vector<std::vector<std::complex<double>>>& gy_ket,
                          const std::vector<std::vector<std::complex<double>>>& gz_ket,
                          std::string& error);

  /** Download accumulated delta_vxc_kq from GPU after all tiles have been processed. */
  bool finish_xc_tiles(std::vector<std::vector<std::complex<double>>>& delta_vxc_kq,
                       std::string& error);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::dft

#endif  // GENERATIVEQC_DFT_PERIODIC_RESPONSE_CUDA_HPP
