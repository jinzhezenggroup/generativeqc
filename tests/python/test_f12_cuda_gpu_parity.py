"""Real-GPU CUDA/cuBLAS execution parity tests for #3199-#3202 F12 AOT kernels.

Run inside a Slurm GPU allocation with ``GENERATIVEQC_TEST_CUDA=1``.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.cc.f12_residual import (
    emit_ccsd_f12_v_tile_aot_cuda,
    standard_v_tile,
)
from generativeqc_compiler.cc.tplus import emit_tplus_aot_cuda, evaluate_tplus
from generativeqc_compiler.cc.uccsd_df_virtual_ladder import (
    emit_uccsd_df_virtual_ladder_aot_cuda,
)
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.method.f12_focal_extrapolation import (
    emit_focal_linear_combine_aot_cuda,
)
from generativeqc_compiler.mp2.f12_cabs_singles import (
    build_cabs_singles_fock_vjp_program,
    emit_cabs_singles_aot_cuda,
)
from generativeqc_compiler.mp2.f12_molecular_pair import emit_molecular_pair_aot_cuda
from generativeqc_compiler.mp2.f12_unrestricted_reference import (
    emit_unrestricted_df_reference_aot_cuda,
)
from generativeqc_compiler.mp2.unrestricted_df_response import (
    emit_df_ump2_same_spin_aot_cuda,
)
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    execute,
    input_tensor,
    transpose_program,
)
from generativeqc_compiler.tensor.robust_density_fit import robust_fitted_operator
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)

ROOT = Path(__file__).resolve().parents[2]


def _gpu_arch_flag(nvcc: str) -> str:
    cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).splitlines()[0]
    cc = cap.strip().replace(".", "")
    supported = subprocess.check_output(
        [nvcc, "--list-gpu-arch"], text=True
    ).splitlines()
    if f"compute_{cc}" in supported:
        return f"-arch=sm_{cc}"
    return f"-arch={supported[-1].strip()}"


def _compile_cuda_so(tmp_path: Path, cu_source: Path, so_out: Path) -> ctypes.CDLL:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        candidate = Path("/usr/local/cuda-12.4/bin/nvcc")
        if candidate.is_file():
            nvcc = str(candidate)
    if nvcc is None:
        raise RuntimeError("allocated CUDA GPU test requires nvcc")
    launcher = resolve_compiler_cache()
    arch_flag = _gpu_arch_flag(nvcc)
    obj = cu_source.with_suffix(".o")
    res = run_cached_compiler(
        [
            nvcc,
            "-std=c++20",
            "-O2",
            arch_flag,
            "-Xcompiler=-fPIC",
            "-I",
            str(tmp_path),
            "-c",
            str(cu_source),
            "-o",
            str(obj),
        ],
        600.0,
        label="F12 GPU parity compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout
    link = run_cached_compiler(
        [nvcc, "-shared", str(obj), "-lcublas", "-lcudart", "-o", str(so_out)],
        300.0,
        label="F12 GPU parity link",
        launcher=launcher,
    )
    assert link.returncode == 0 and not link.timed_out, link.stderr or link.stdout
    return ctypes.CDLL(str(so_out))


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return np.ascontiguousarray(arr, dtype=np.float64).ctypes.data_as(
        ctypes.POINTER(ctypes.c_double)
    )


def _emit_robust_df_cuda() -> str:
    sp_aux = IndexSpace("aux", "auxiliary", 4)
    sp_l = IndexSpace("left", "orbital", 2)
    sp_r = IndexSpace("right", "virtual", 3)
    a0, a1 = Index("a", sp_aux), Index("b", sp_aux)
    li, ri = Index("l", sp_l), Index("r", sp_r)
    fit_l = input_tensor(
        "fit_left", TensorSpec((a0, li), role="input", differentiable=True)
    )
    raw_l = input_tensor(
        "raw_left", TensorSpec((a0, li), role="input", differentiable=True)
    )
    fit_r = input_tensor(
        "fit_right", TensorSpec((a0, ri), role="input", differentiable=True)
    )
    raw_r = input_tensor(
        "raw_right", TensorSpec((a0, ri), role="input", differentiable=True)
    )
    met = input_tensor(
        "metric", TensorSpec((a0, a1), role="input", differentiable=True)
    )
    primal = Program({"op": robust_fitted_operator(fit_l, raw_l, fit_r, raw_r, met)})
    shape_spec = RuntimeShapeSpec.from_spaces(
        ("aux", "left", "right"),
        simple_spaces={"aux": "aux", "left": "left", "right": "right"},
    )
    return emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "robust_df", prepare_runtime_program(primal, backend="cuda")
            ),
        ),
        shape_spec,
        namespace="robust_df_cu",
    )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TEST_CUDA") != "1",
    reason="Real-GPU execution requires GENERATIVEQC_TEST_CUDA=1 inside Slurm allocation",
)
def test_f12_cuda_gpu_execution_parity_across_all_methods(tmp_path: Path) -> None:
    """Execute #3199-#3202 generated CUDA/cuBLAS kernels on real GPU and verify parity."""
    (tmp_path / "cabs.cuh").write_text(emit_cabs_singles_aot_cuda())
    (tmp_path / "mp2_pair.cuh").write_text(
        emit_molecular_pair_aot_cuda(prefactored_metric=False)
    )
    (tmp_path / "robust_df.cuh").write_text(_emit_robust_df_cuda())
    (tmp_path / "cc_v_tile.cuh").write_text(emit_ccsd_f12_v_tile_aot_cuda())
    (tmp_path / "tplus.cuh").write_text(emit_tplus_aot_cuda())

    cu_src = tmp_path / "gpu_parity_driver.cu"
    cu_src.write_text(
        r"""
#include "cabs.cuh"
#include "mp2_pair.cuh"
#include "robust_df.cuh"
#include "cc_v_tile.cuh"
#include "tplus.cuh"
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
struct DeviceBuf {
  double* ptr{nullptr};
  explicit DeviceBuf(std::size_t n) {
    if (n > 0) {
      cudaError_t err = cudaMalloc(&ptr, n * sizeof(double));
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
  }
  DeviceBuf(const double* host, std::size_t n) : DeviceBuf(n) {
    if (n > 0) {
      cudaError_t err = cudaMemcpy(ptr, host, n * sizeof(double), cudaMemcpyHostToDevice);
      if (err != cudaSuccess) {
        cudaFree(ptr);
        throw std::runtime_error(cudaGetErrorString(err));
      }
    }
  }
  ~DeviceBuf() { if (ptr) cudaFree(ptr); }
  void copy_to_host(double* dst, std::size_t n) const {
    if (n > 0) {
      cudaError_t err = cudaMemcpy(dst, ptr, n * sizeof(double), cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
  }
};

struct NonFiniteFlag {
  int* ptr{nullptr};
  NonFiniteFlag() {
    cudaError_t err = cudaMalloc(&ptr, sizeof(int));
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    int zero = 0;
    err = cudaMemcpy(ptr, &zero, sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      cudaFree(ptr);
      throw std::runtime_error(cudaGetErrorString(err));
    }
  }
  ~NonFiniteFlag() { if (ptr) cudaFree(ptr); }
  int read() const {
    int val = -1;
    cudaError_t err = cudaMemcpy(&val, ptr, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return val;
  }
};

struct CublasGuard {
  cublasHandle_t h{nullptr};
  CublasGuard() {
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("cublasCreate failed");
  }
  ~CublasGuard() { if (h) cublasDestroy(h); }
};

static void copy_dev_to_host(const double* dev_src, double* host_dst, std::size_t n) {
  if (n > 0) {
    cudaError_t err = cudaMemcpy(host_dst, dev_src, n * sizeof(double), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  }
}
}  // namespace

extern "C" int gpu_cabs_singles(
    std::size_t occ, std::size_t ext,
    const double* fock, const double* u_occ, const double* u_ext,
    const double* eps_occ, const double* eps_ext,
    double* energy_out, double* amp_out, double* bar_fock_out, int* nonfinite_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    const std::size_t ri = occ + ext;
    DeviceBuf d_fock(fock, ri * ri);
    DeviceBuf d_uocc(u_occ, occ * occ);
    DeviceBuf d_uext(u_ext, ext * ext);
    DeviceBuf d_eocc(eps_occ, occ);
    DeviceBuf d_eext(eps_ext, ext);

    namespace cg = generativeqc::f12::cabs_cuda_generated;
    const std::size_t need_s = cg::cabs_singles_solve_arena_elements(occ, ext, 1);
    DeviceBuf arena_s(need_s);
    cg::cabs_singles_solve_Inputs sin{};
    sin.fock = d_fock.ptr; sin.u_occ = d_uocc.ptr; sin.u_ext = d_uext.ptr;
    sin.eps_occ = d_eocc.ptr; sin.eps_ext = d_eext.ptr;
    auto sout = cg::run_cabs_singles_solve_cuda(
        occ, ext, 1, sin, arena_s.ptr, need_s, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    copy_dev_to_host(sout.energy, energy_out, 1);
    copy_dev_to_host(sout.amplitudes, amp_out, occ * ext);

    const double one = 1.0;
    DeviceBuf d_one(&one, 1);
    const std::size_t need_v = cg::cabs_singles_fock_vjp_arena_elements(occ, ext, 1);
    DeviceBuf arena_v(need_v);
    cg::cabs_singles_fock_vjp_Inputs vin{};
    vin.amplitudes = sout.amplitudes;
    vin.bar_energy = d_one.ptr;
    auto vout = cg::run_cabs_singles_fock_vjp_cuda(
        occ, ext, 1, vin, arena_v.ptr, need_v, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    copy_dev_to_host(vout.bar_fock_sym, bar_fock_out, ri * ri);
    *nonfinite_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_cabs_singles: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_mp2_mol_pair(
    std::size_t occ, std::size_t vir, std::size_t cabs, std::size_t aux,
    const double* exchange, const double* fit_i, const double* fock,
    const double* met_dc, const double* met_f12, const double* met_fg, const double* met_f2,
    const double* raw_coul_i, const double* raw_dc_i, const double* raw_f12_i,
    const double* raw_fg_i, const double* raw_f2_i, const double* select_i,
    double* v_out, double* x_out, double* b_out, double* e_out,
    double* bar_fit_i, double* bar_fock, double* bar_raw_f12_i, double* bar_met_f12,
    int* nonfinite_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    const std::size_t ri = occ + vir + cabs;
    DeviceBuf d_exch(exchange, ri * ri), d_fiti(fit_i, aux * ri), d_fock(fock, ri * ri);
    DeviceBuf d_mdc(met_dc, aux * aux), d_mf(met_f12, aux * aux);
    DeviceBuf d_mfg(met_fg, aux * aux), d_mf2(met_f2, aux * aux);
    DeviceBuf d_rci(raw_coul_i, aux * ri), d_rdc(raw_dc_i, aux * ri);
    DeviceBuf d_rfi(raw_f12_i, aux * ri), d_rfg(raw_fg_i, aux * ri);
    DeviceBuf d_rf2(raw_f2_i, aux * ri), d_seli(select_i, occ);

    namespace mp = generativeqc::f12::mp2_pair_cuda_generated;
    const std::size_t need = mp::mp2_f12_diag_arena_elements(occ, vir, cabs, aux);
    DeviceBuf arena(need);
    mp::mp2_f12_diag_Inputs in{};
    in.exchange = d_exch.ptr; in.fit_i = d_fiti.ptr; in.fock = d_fock.ptr;
    in.metric_double_commutator = d_mdc.ptr; in.metric_f12 = d_mf.ptr;
    in.metric_f12_over_coulomb = d_mfg.ptr; in.metric_f12_squared = d_mf2.ptr;
    in.raw_coulomb_i = d_rci.ptr; in.raw_double_commutator_i = d_rdc.ptr;
    in.raw_f12_i = d_rfi.ptr; in.raw_f12_over_coulomb_i = d_rfg.ptr;
    in.raw_f12_squared_i = d_rf2.ptr; in.select_i = d_seli.ptr;
    auto out = mp::run_mp2_f12_diag_cuda(
        occ, vir, cabs, aux, in, arena.ptr, need, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    copy_dev_to_host(out.v_direct, v_out, 1);
    copy_dev_to_host(out.x_direct, x_out, 1);
    copy_dev_to_host(out.b_direct, b_out, 1);
    copy_dev_to_host(out.pair_energy, e_out, 1);

    const double seed = 1.0;
    DeviceBuf d_seed(&seed, 1);
    const std::size_t vneed = mp::mp2_f12_diag_vjp_arena_elements(occ, vir, cabs, aux);
    DeviceBuf varena(vneed);
    mp::mp2_f12_diag_vjp_Inputs vin{};
    vin.bar_pair_energy = d_seed.ptr;
    vin.exchange = d_exch.ptr; vin.fit_i = d_fiti.ptr; vin.fock = d_fock.ptr;
    vin.metric_double_commutator = d_mdc.ptr; vin.metric_f12 = d_mf.ptr;
    vin.metric_f12_over_coulomb = d_mfg.ptr; vin.metric_f12_squared = d_mf2.ptr;
    vin.raw_coulomb_i = d_rci.ptr; vin.raw_double_commutator_i = d_rdc.ptr;
    vin.raw_f12_i = d_rfi.ptr; vin.raw_f12_over_coulomb_i = d_rfg.ptr;
    vin.raw_f12_squared_i = d_rf2.ptr; vin.select_i = d_seli.ptr;
    auto vout = mp::run_mp2_f12_diag_vjp_cuda(
        occ, vir, cabs, aux, vin, varena.ptr, vneed, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    copy_dev_to_host(vout.bar_fit_i, bar_fit_i, aux * ri);
    copy_dev_to_host(vout.bar_fock, bar_fock, ri * ri);
    copy_dev_to_host(vout.bar_raw_f12_i, bar_raw_f12_i, aux * ri);
    copy_dev_to_host(vout.bar_metric_f12, bar_met_f12, aux * aux);
    *nonfinite_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_mp2_mol_pair: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_robust_df(
    std::size_t aux, std::size_t left, std::size_t right,
    const double* fl, const double* rl, const double* fr, const double* rr,
    const double* met, double* op_out, int* nonfinite_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    DeviceBuf dfl(fl, aux * left), drl(rl, aux * left);
    DeviceBuf dfr(fr, aux * right), drr(rr, aux * right), dmet(met, aux * aux);
    const std::size_t need = robust_df_cu::robust_df_arena_elements(aux, left, right);
    DeviceBuf arena(need);
    robust_df_cu::robust_df_Inputs in{};
    in.fit_left = dfl.ptr; in.raw_left = drl.ptr;
    in.fit_right = dfr.ptr; in.raw_right = drr.ptr; in.metric = dmet.ptr;
    auto out = robust_df_cu::run_robust_df_cuda(
        aux, left, right, in, arena.ptr, need, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    copy_dev_to_host(out.op, op_out, left * right);
    *nonfinite_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_robust_df: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_ccsd_v_tile(
    std::size_t obs, std::size_t aux, std::size_t left, std::size_t right,
    const double* fit_l, const double* gc, const double* f_obs, const double* raw_r,
    const double* bar_v,
    double* v_out, double* bar_fit_l, double* bar_gc, double* bar_f_obs, double* bar_raw_r,
    int* nonfinite_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    DeviceBuf dfl(fit_l, aux * left * obs), dgc(gc, left * right);
    DeviceBuf dfo(f_obs, obs * obs), drr(raw_r, aux * right * obs), dbv(bar_v, left * right);
    namespace vt = generativeqc::f12::cc_v_tile_cuda_generated;
    const std::size_t need = vt::cc_f12_v_tile_arena_elements(obs, aux, left, right);
    DeviceBuf arena(need);
    vt::cc_f12_v_tile_Inputs in{};
    in.fit_left = dfl.ptr; in.geminal_coulomb = dgc.ptr;
    in.geminal_obs = dfo.ptr; in.raw_coulomb_right = drr.ptr;
    auto out = vt::run_cc_f12_v_tile_cuda(
        obs, aux, left, right, in, arena.ptr, need, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    copy_dev_to_host(out.v, v_out, left * right);

    const std::size_t vneed = vt::cc_f12_v_tile_vjp_arena_elements(obs, aux, left, right);
    DeviceBuf varena(vneed);
    vt::cc_f12_v_tile_vjp_Inputs vin{};
    vin.bar_v = dbv.ptr; vin.fit_left = dfl.ptr;
    vin.geminal_obs = dfo.ptr; vin.raw_coulomb_right = drr.ptr;
    auto vout = vt::run_cc_f12_v_tile_vjp_cuda(
        obs, aux, left, right, vin, varena.ptr, vneed, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    copy_dev_to_host(vout.bar_fit_left, bar_fit_l, aux * left * obs);
    copy_dev_to_host(vout.bar_geminal_coulomb, bar_gc, left * right);
    copy_dev_to_host(vout.bar_geminal_obs, bar_f_obs, obs * obs);
    copy_dev_to_host(vout.bar_raw_coulomb_right, bar_raw_r, aux * right * obs);
    *nonfinite_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_ccsd_v_tile: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_tplus(
    std::size_t n_active,
    const double* mp2, const double* f12, const double* tri,
    double* e_out, double* cm_out, double* cf_out, double* ct_out,
    int* nonfinite_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    DeviceBuf dm(mp2, n_active), df(f12, n_active), dt(tri, n_active);
    namespace tp = generativeqc::cc::tplus_aot;
    const std::size_t need = tp::tplus_arena_elements(n_active);
    DeviceBuf arena(need);
    tp::tplus_Inputs in{};
    in.mp2 = dm.ptr; in.f12_increment = df.ptr; in.triples = dt.ptr;
    auto out = tp::run_tplus_cuda(
        n_active, in, arena.ptr, need, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    copy_dev_to_host(out.energy, e_out, 1);
    copy_dev_to_host(out.mp2_cotangent, cm_out, n_active);
    copy_dev_to_host(out.f12_cotangent, cf_out, n_active);
    copy_dev_to_host(out.triples_cotangent, ct_out, n_active);
    *nonfinite_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_tplus: %s\n", e.what());
    return 1;
  }
}
"""
    )

    lib = _compile_cuda_so(tmp_path, cu_src, tmp_path / "libf12_gpu_parity.so")
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)

    # 1. #3199 CABS Singles + Stationary dE/dF VJP on Psi4 1.11 water_df
    lib.gpu_cabs_singles.argtypes = [ctypes.c_size_t] * 2 + [dp] * 8 + [ip]
    cabs_data = np.load(
        ROOT / "tests" / "reference_data" / "f12" / "psi4_cabs_singles.npz",
        allow_pickle=True,
    )
    fock = np.ascontiguousarray(cabs_data["water_df_fock"], dtype=np.float64)
    occ = int(cabs_data["water_df_occupied"])
    ri = fock.shape[0]
    ext = ri - occ
    e_occ, u_occ = np.linalg.eigh(fock[:occ, :occ])
    e_ext, u_ext = np.linalg.eigh(fock[occ:, occ:])
    u_occ, u_ext = np.ascontiguousarray(u_occ), np.ascontiguousarray(u_ext)
    e_occ, e_ext = np.ascontiguousarray(e_occ), np.ascontiguousarray(e_ext)

    g_e = ctypes.c_double(0.0)
    g_amp = np.zeros((occ, ext), dtype=np.float64)
    g_bf = np.zeros((ri, ri), dtype=np.float64)
    nf = ctypes.c_int(-1)
    rc = lib.gpu_cabs_singles(
        occ,
        ext,
        _dptr(fock),
        _dptr(u_occ),
        _dptr(u_ext),
        _dptr(e_occ),
        _dptr(e_ext),
        ctypes.byref(g_e),
        _dptr(g_amp),
        _dptr(g_bf),
        ctypes.byref(nf),
    )
    assert rc == 0 and nf.value == 0
    assert abs(g_e.value - float(cabs_data["water_df_energy"])) < 1e-12
    ref_vjp = execute(
        build_cabs_singles_fock_vjp_program(occ, ext, spin_weight=2),
        {"amplitudes": g_amp, "bar_energy": np.array(1.0, dtype=np.float64)},
    ).outputs["bar_fock_sym"]
    assert np.allclose(g_bf, ref_vjp, rtol=1e-12, atol=1e-12)

    # 2. #3200 MP2-F12/3C(FIX) H2 molecular DF pair primal + VJP on real GPU
    lib.gpu_mp2_mol_pair.argtypes = [ctypes.c_size_t] * 4 + [dp] * 21 + [ip]
    mp2_d = np.load(
        ROOT / "tests" / "reference_data" / "f12" / "psi4_h2_molecular_pair.npz",
        allow_pickle=True,
    )
    occ_m, obs_m, ri_m = map(int, mp2_d["space"])
    vir_m, cabs_m = obs_m - occ_m, ri_m - obs_m
    aux_m = mp2_d["fit_i"].shape[0]
    mkeys = (
        "exchange",
        "fit_i",
        "fock",
        "metric_double_commutator",
        "metric_f12",
        "metric_f12_over_coulomb",
        "metric_f12_squared",
        "raw_coulomb_i",
        "raw_double_commutator_i",
        "raw_f12_i",
        "raw_f12_over_coulomb_i",
        "raw_f12_squared_i",
        "select_i",
    )
    marr = {k: np.ascontiguousarray(mp2_d[k], dtype=np.float64) for k in mkeys}

    def run_gpu_mp2(
        feed: dict[str, np.ndarray],
    ) -> tuple[
        float, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        gv, gx, gb, ge = (ctypes.c_double(0.0) for _ in range(4))
        bfit = np.zeros_like(feed["fit_i"])
        bfoc = np.zeros_like(feed["fock"])
        braw = np.zeros_like(feed["raw_f12_i"])
        bmet = np.zeros_like(feed["metric_f12"])
        nf_m = ctypes.c_int(-1)
        rc_m = lib.gpu_mp2_mol_pair(
            occ_m,
            vir_m,
            cabs_m,
            aux_m,
            *(_dptr(feed[k]) for k in mkeys),
            ctypes.byref(gv),
            ctypes.byref(gx),
            ctypes.byref(gb),
            ctypes.byref(ge),
            _dptr(bfit),
            _dptr(bfoc),
            _dptr(braw),
            _dptr(bmet),
            ctypes.byref(nf_m),
        )
        assert rc_m == 0 and nf_m.value == 0
        return gv.value, gx.value, gb.value, ge.value, bfit, bfoc, braw, bmet

    gv, gx, gb, ge, bfit, bfoc, braw, bmet = run_gpu_mp2(marr)
    assert abs(gv - float(mp2_d["v"])) < 1e-12
    assert abs(gx - float(mp2_d["x"])) < 1e-12
    assert abs(gb - float(mp2_d["b"])) < 1e-12
    assert abs(ge - float(mp2_d["pair_energy"])) < 1e-12

    rng = np.random.default_rng(5090)
    dirs = {}
    for k in ("fit_i", "fock", "raw_f12_i", "metric_f12"):
        raw_d = rng.standard_normal(marr[k].shape)
        dirs[k] = raw_d / max(1.0, float(np.linalg.norm(raw_d)))
    analytic = float(
        np.sum(bfit * dirs["fit_i"])
        + np.sum(bfoc * dirs["fock"])
        + np.sum(braw * dirs["raw_f12_i"])
        + np.sum(bmet * dirs["metric_f12"])
    )
    h = 1e-4
    ep = run_gpu_mp2({k: marr[k] + (h * dirs[k] if k in dirs else 0.0) for k in mkeys})[
        3
    ]
    em = run_gpu_mp2({k: marr[k] - (h * dirs[k] if k in dirs else 0.0) for k in mkeys})[
        3
    ]
    assert abs((ep - em) / (2.0 * h) - analytic) < 5e-7 * max(1.0, abs(analytic))

    # 3. #3200 Dunlap Robust DF on Psi4 1.11 Water (aux=198, ri=158) via real GPU cuBLAS
    lib.gpu_robust_df.argtypes = [ctypes.c_size_t] * 3 + [dp] * 6 + [ip]
    w_d = np.load(
        ROOT / "tests" / "reference_data" / "f12" / "psi4_water_robust_df.npz",
        allow_pickle=True,
    )
    occ_w, obs_w, ri_w, orb_w = map(int, w_d["space"])

    def run_gpu_rob(
        fl: np.ndarray, rl: np.ndarray, fr: np.ndarray, rr: np.ndarray, m: np.ndarray
    ) -> np.ndarray:
        out = np.zeros((fl.shape[1], fr.shape[1]), dtype=np.float64)
        nf_r = ctypes.c_int(-1)
        rc_r = lib.gpu_robust_df(
            fl.shape[0],
            fl.shape[1],
            fr.shape[1],
            _dptr(fl),
            _dptr(rl),
            _dptr(fr),
            _dptr(rr),
            _dptr(m),
            _dptr(out),
            ctypes.byref(nf_r),
        )
        assert rc_r == 0 and nf_r.value == 0
        return out

    fit_w = np.ascontiguousarray(w_d["fit"], dtype=np.float64)
    fit_orb = np.ascontiguousarray(fit_w[:, orb_w : orb_w + 1], dtype=np.float64)
    f_pq = run_gpu_rob(fit_w, w_d["f12/raw"], fit_w, w_d["f12/raw"], w_d["f12/metric"])
    f2_00 = float(
        run_gpu_rob(
            fit_orb,
            w_d["f12_squared/raw"],
            fit_orb,
            w_d["f12_squared/raw"],
            w_d["f12_squared/metric"],
        )[0, 0]
    )
    fg_00 = float(
        run_gpu_rob(
            fit_orb,
            w_d["f12_over_coulomb/raw"],
            fit_orb,
            w_d["f12_over_coulomb/raw"],
            w_d["f12_over_coulomb/metric"],
        )[0, 0]
    )
    g_pq = fit_w.T @ w_d["coulomb/raw"]
    v_w = (
        fg_00
        - float(np.sum(f_pq[:obs_w, :obs_w] * g_pq[:obs_w, :obs_w]))
        - 2.0 * float(np.sum(f_pq[:occ_w, obs_w:ri_w] * g_pq[:occ_w, obs_w:ri_w]))
    )
    x_w = (
        f2_00
        - float(np.sum(f_pq[:obs_w, :obs_w] ** 2))
        - 2.0 * float(np.sum(f_pq[:occ_w, obs_w:ri_w] ** 2))
    )
    assert abs(v_w - float(w_d["v"])) < 1e-13
    assert abs(x_w - float(w_d["x"])) < 1e-13

    # 4. #3201 CCSD-F12b pair-tiled V tile primal + VJP on real GPU
    lib.gpu_ccsd_v_tile.argtypes = [ctypes.c_size_t] * 4 + [dp] * 10 + [ip]
    obs_c, aux_c, left_c, right_c = 7, 11, 4, 5
    fit_l = rng.standard_normal((aux_c, left_c, obs_c))
    gc = rng.standard_normal((left_c, right_c))
    f_obs = rng.standard_normal((obs_c, obs_c))
    raw_r = rng.standard_normal((aux_c, right_c, obs_c))
    bar_v = rng.standard_normal((left_c, right_c))
    v_gpu = np.zeros((left_c, right_c))
    bfl_g = np.zeros_like(fit_l)
    bgc_g = np.zeros_like(gc)
    bfo_g = np.zeros_like(f_obs)
    brr_g = np.zeros_like(raw_r)
    nf_c = ctypes.c_int(-1)
    rc_c = lib.gpu_ccsd_v_tile(
        obs_c,
        aux_c,
        left_c,
        right_c,
        _dptr(fit_l),
        _dptr(gc),
        _dptr(f_obs),
        _dptr(raw_r),
        _dptr(bar_v),
        _dptr(v_gpu),
        _dptr(bfl_g),
        _dptr(bgc_g),
        _dptr(bfo_g),
        _dptr(brr_g),
        ctypes.byref(nf_c),
    )
    assert rc_c == 0 and nf_c.value == 0
    cc_prog = standard_v_tile(obs_c, aux_c, left_c, right_c)
    cc_vjp = transpose_program(cc_prog, ("v",)).program
    cc_ref = execute(
        cc_prog,
        {
            "fit_left": fit_l,
            "geminal_coulomb": gc,
            "geminal_obs": f_obs,
            "raw_coulomb_right": raw_r,
        },
    ).outputs
    cc_vref = execute(
        cc_vjp,
        {
            "bar_v": bar_v,
            "fit_left": fit_l,
            "geminal_obs": f_obs,
            "raw_coulomb_right": raw_r,
        },
    ).outputs
    assert np.allclose(v_gpu, cc_ref["v"], rtol=1e-12, atol=1e-12)
    assert np.allclose(bfl_g, cc_vref["bar_fit_left"], rtol=1e-12, atol=1e-12)
    assert np.allclose(bgc_g, cc_vref["bar_geminal_coulomb"], rtol=1e-12, atol=1e-12)
    assert np.allclose(bfo_g, cc_vref["bar_geminal_obs"], rtol=1e-12, atol=1e-12)
    assert np.allclose(brr_g, cc_vref["bar_raw_coulomb_right"], rtol=1e-12, atol=1e-12)

    # 5. #3202 (T+) including extreme 1e-180 / 1e180 scaled_bilinear on real GPU
    lib.gpu_tplus.argtypes = [ctypes.c_size_t] + [dp] * 7 + [ip]
    for mp2_v, f12_v, tri_v in (
        (
            -0.05 - 0.1 * rng.random(13),
            -0.02 - 0.04 * rng.random(13),
            -0.005 - 0.01 * rng.random(13),
        ),
        (
            np.array([-1e-180, 1e180]),
            np.array([-3e-180, 2e180]),
            np.array([-2e-180, -5e180]),
        ),
    ):
        n_act = mp2_v.size
        ge_t = ctypes.c_double(0.0)
        cm, cf, ct = (np.zeros(n_act) for _ in range(3))
        nf_t = ctypes.c_int(-1)
        rc_t = lib.gpu_tplus(
            n_act,
            _dptr(mp2_v),
            _dptr(f12_v),
            _dptr(tri_v),
            ctypes.byref(ge_t),
            _dptr(cm),
            _dptr(cf),
            _dptr(ct),
            ctypes.byref(nf_t),
        )
        assert rc_t == 0 and nf_t.value == 0
        ref_t = evaluate_tplus(mp2_v, f12_v, tri_v)
        assert np.isclose(ge_t.value, ref_t.energy, rtol=1e-14, atol=1e-14)
        assert np.allclose(cm, ref_t.mp2_cotangent, rtol=1e-14, atol=1e-14)
        assert np.allclose(cf, ref_t.f12_cotangent, rtol=1e-14, atol=1e-14)
        assert np.allclose(ct, ref_t.triples_cotangent, rtol=1e-14, atol=1e-14)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TEST_CUDA") != "1",
    reason="Real-GPU execution requires GENERATIVEQC_TEST_CUDA=1 inside Slurm allocation",
)
def test_f12_extended_frame_cv_uccsd_focal_gpu_parity(tmp_path: Path) -> None:
    """Execute DF-UHF nuclear adjoint, #3205 DF-UMP2, #3201 DF ladder, and #3206 focal on RTX 5090."""
    (tmp_path / "uhf_ref.cuh").write_text(emit_unrestricted_df_reference_aot_cuda())
    (tmp_path / "ump2_same.cuh").write_text(emit_df_ump2_same_spin_aot_cuda())
    (tmp_path / "df_lad.cuh").write_text(emit_uccsd_df_virtual_ladder_aot_cuda())
    (tmp_path / "focal.cuh").write_text(emit_focal_linear_combine_aot_cuda())

    cu_src = tmp_path / "gpu_ext_parity.cu"
    cu_src.write_text(
        r"""
#include "uhf_ref.cuh"
#include "ump2_same.cuh"
#include "df_lad.cuh"
#include "focal.cuh"
#include <cstdio>
#include <stdexcept>

namespace {
struct DeviceBuf {
  double* ptr{nullptr};
  explicit DeviceBuf(std::size_t n) {
    if (n > 0) {
      cudaError_t err = cudaMalloc(&ptr, n * sizeof(double));
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
  }
  DeviceBuf(const double* host, std::size_t n) : DeviceBuf(n) {
    if (n > 0) {
      cudaError_t err = cudaMemcpy(ptr, host, n * sizeof(double), cudaMemcpyHostToDevice);
      if (err != cudaSuccess) { cudaFree(ptr); throw std::runtime_error(cudaGetErrorString(err)); }
    }
  }
  ~DeviceBuf() { if (ptr) cudaFree(ptr); }
};
struct NonFiniteFlag {
  int* ptr{nullptr};
  NonFiniteFlag() {
    if (cudaMalloc(&ptr, sizeof(int)) != cudaSuccess) throw std::runtime_error("cudaMalloc flag");
    int z = 0;
    if (cudaMemcpy(ptr, &z, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(ptr); throw std::runtime_error("cudaMemcpy flag");
    }
  }
  ~NonFiniteFlag() { if (ptr) cudaFree(ptr); }
  int read() const {
    int v = -1;
    if (cudaMemcpy(&v, ptr, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("cudaMemcpy read flag");
    return v;
  }
};
struct CublasGuard {
  cublasHandle_t h{nullptr};
  CublasGuard() { if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate"); }
  ~CublasGuard() { if (h) cublasDestroy(h); }
};
static void d2h(const double* src, double* dst, std::size_t n) {
  if (n > 0 && cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("cudaMemcpy d2h");
}
}  // namespace

extern "C" int gpu_uhf_nuclear_adjoint(
    std::size_t na, std::size_t nb, std::size_t orb, std::size_t aux, std::size_t ao,
    const double* W, const double* dJ, const double* dR, const double* dS, const double* dH,
    const double* ca, const double* ba, const double* fsa, const double* ssa, const double* ea,
    const double* cb, const double* bb, const double* fsb, const double* ssb, const double* eb,
    const double* za, const double* zb,
    double* scalars_out, double* rhs_a_out, double* rhs_b_out,
    double* w_ovlp, double* w_hcore, double* w_met, double* w_3c, int* nf_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    const std::size_t va = orb - na, vb = orb - nb;
    DeviceBuf dW(W, aux * aux), ddJ(dJ, aux * aux), ddR(dR, aux * ao * ao);
    DeviceBuf ddS(dS, ao * ao), ddH(dH, ao * ao);
    DeviceBuf dca(ca, ao * orb), dba(ba, aux * orb * orb), dfsa(fsa, orb * orb), dssa(ssa, orb * orb), dea(ea, na);
    DeviceBuf dcb(cb, ao * orb), dbb(bb, aux * orb * orb), dfsb(fsb, orb * orb), dssb(ssb, orb * orb), deb(eb, nb);
    DeviceBuf dza(za, va * na), dzb(zb, vb * nb);

    namespace ur = generativeqc::f12::uhf_ref_cuda_aot;
    const std::size_t dn = ur::uhf_df_nuclear_direction_arena_elements(na, nb, orb, aux, ao);
    DeviceBuf da(dn);
    ur::uhf_df_nuclear_direction_Inputs din{};
    din.whitener = dW.ptr; din.dmetric = ddJ.ptr; din.dthree_center = ddR.ptr; din.doverlap = ddS.ptr; din.dhcore = ddH.ptr;
    din.coefficients_alpha = dca.ptr; din.df_alpha = dba.ptr; din.fock_seed_alpha = dfsa.ptr; din.overlap_seed_alpha = dssa.ptr; din.occupied_energies_alpha = dea.ptr;
    din.coefficients_beta = dcb.ptr; din.df_beta = dbb.ptr; din.fock_seed_beta = dfsb.ptr; din.overlap_seed_beta = dssb.ptr; din.occupied_energies_beta = deb.ptr;
    auto dout = ur::run_uhf_df_nuclear_direction_cuda(na, nb, orb, aux, ao, din, da.ptr, dn, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    d2h(dout.fixed_fock_alpha, scalars_out + 0, 1);
    d2h(dout.metric_density_alpha, scalars_out + 1, 1);
    d2h(dout.fixed_overlap_alpha, scalars_out + 2, 1);
    d2h(dout.fixed_fock_beta, scalars_out + 3, 1);
    d2h(dout.metric_density_beta, scalars_out + 4, 1);
    d2h(dout.fixed_overlap_beta, scalars_out + 5, 1);
    d2h(dout.rhs_alpha, rhs_a_out, va * na);
    d2h(dout.rhs_beta, rhs_b_out, vb * nb);

    const double one = 1.0;
    DeviceBuf d1(&one, 1);
    const std::size_t wn = ur::uhf_df_nuclear_weights_arena_elements(na, nb, orb, aux, ao);
    DeviceBuf wa(wn);
    ur::uhf_df_nuclear_weights_Inputs win{};
    win.whitener = dW.ptr;
    win.coefficients_alpha = dca.ptr; win.df_alpha = dba.ptr; win.fock_seed_alpha = dfsa.ptr; win.overlap_seed_alpha = dssa.ptr; win.occupied_energies_alpha = dea.ptr;
    win.coefficients_beta = dcb.ptr; win.df_beta = dbb.ptr; win.fock_seed_beta = dfsb.ptr; win.overlap_seed_beta = dssb.ptr; win.occupied_energies_beta = deb.ptr;
    win.bar_fixed_fock_alpha = d1.ptr; win.bar_metric_density_alpha = d1.ptr; win.bar_fixed_overlap_alpha = d1.ptr;
    win.bar_fixed_fock_beta = d1.ptr; win.bar_metric_density_beta = d1.ptr; win.bar_fixed_overlap_beta = d1.ptr;
    win.bar_rhs_alpha = dza.ptr; win.bar_rhs_beta = dzb.ptr;
    auto wout = ur::run_uhf_df_nuclear_weights_cuda(na, nb, orb, aux, ao, win, wa.ptr, wn, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    d2h(wout.overlap_ao, w_ovlp, ao * ao);
    d2h(wout.hcore_ao, w_hcore, ao * ao);
    d2h(wout.coulomb_metric, w_met, aux * aux);
    d2h(wout.ao_coulomb, w_3c, aux * ao * ao);
    *nf_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_uhf_nuclear_adjoint: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_ump2_same(
    std::size_t aux, std::size_t nocc, std::size_t nvir,
    const double* B, const double* eo, const double* ev,
    double* e_out, double* pe_out, double* bB_out, int* nf_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    const double neg1 = -1.0;
    DeviceBuf dB(B, aux * nocc * nvir), deo(eo, nocc), dev(ev, nvir), dneg(&neg1, 1);
    namespace us = generativeqc::mp2::df_ump2_same_cuda_aot;
    const std::size_t n1 = us::df_ump2_same_spin_weights_arena_elements(aux, nocc, nvir);
    DeviceBuf a1(n1);
    us::df_ump2_same_spin_weights_Inputs in{};
    in.B_alpha = dB.ptr; in.eo_alpha = deo.ptr; in.ev_alpha = dev.ptr; in.bar_force = dneg.ptr;
    auto out = us::run_df_ump2_same_spin_weights_cuda(aux, nocc, nvir, in, a1.ptr, n1, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    d2h(out.energy, e_out, 1);
    d2h(out.bar_B_alpha, bB_out, aux * nocc * nvir);

    const std::size_t n2 = us::df_ump2_same_spin_partition_arena_elements(aux, nocc, nvir);
    DeviceBuf a2(n2);
    us::df_ump2_same_spin_partition_Inputs pin{};
    pin.B_alpha = dB.ptr; pin.eo_alpha = deo.ptr; pin.ev_alpha = dev.ptr;
    auto pout = us::run_df_ump2_same_spin_partition_cuda(aux, nocc, nvir, pin, a2.ptr, n2, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    d2h(pout.pair_energies, pe_out, nocc * nocc);
    *nf_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_ump2_same: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_df_ladder(
    std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb, std::size_t aux,
    const double* taa, const double* tab, const double* tbb,
    const double* fa, const double* fb, const double* ra, const double* rb,
    const double* braa, const double* brab, const double* brbb,
    double* r2aa_o, double* r2ab_o, double* r2bb_o,
    double* btaa_o, double* btab_o, double* btbb_o, int* nf_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    DeviceBuf dtaa(taa, oa * oa * va * va), dtab(tab, oa * ob * va * vb), dtbb(tbb, ob * ob * vb * vb);
    DeviceBuf dfa(fa, aux * va * va), dfb(fb, aux * vb * vb), dra(ra, aux * va * va), drb(rb, aux * vb * vb);
    DeviceBuf dbraa(braa, oa * oa * va * va), dbrab(brab, oa * ob * va * vb), dbrbb(brbb, ob * ob * vb * vb);
    namespace dl = generativeqc::cc::ucc_df_ladder_cuda_aot;
    const std::size_t n1 = dl::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, aux);
    DeviceBuf a1(n1);
    dl::ucc_df_ladder_primal_Inputs in{};
    in.tau_aa = dtaa.ptr; in.tau_ab = dtab.ptr; in.tau_bb = dtbb.ptr;
    in.fit_left_alpha = dfa.ptr; in.fit_left_beta = dfb.ptr;
    in.raw_right_alpha = dra.ptr; in.raw_right_beta = drb.ptr;
    auto out = dl::run_ucc_df_ladder_primal_cuda(oa, ob, va, vb, aux, in, a1.ptr, n1, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    d2h(out.r2aa, r2aa_o, oa * oa * va * va);
    d2h(out.r2ab, r2ab_o, oa * ob * va * vb);
    d2h(out.r2bb, r2bb_o, ob * ob * vb * vb);

    const std::size_t n2 = dl::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, aux);
    DeviceBuf a2(n2);
    dl::ucc_df_ladder_tau_vjp_Inputs vin{};
    vin.bar_r2aa = dbraa.ptr; vin.bar_r2ab = dbrab.ptr; vin.bar_r2bb = dbrbb.ptr;
    vin.fit_left_alpha = dfa.ptr; vin.fit_left_beta = dfb.ptr;
    vin.raw_right_alpha = dra.ptr; vin.raw_right_beta = drb.ptr;
    auto vout = dl::run_ucc_df_ladder_tau_vjp_cuda(oa, ob, va, vb, aux, vin, a2.ptr, n2, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    d2h(vout.bar_tau_aa, btaa_o, oa * oa * va * va);
    d2h(vout.bar_tau_ab, btab_o, oa * ob * va * vb);
    d2h(vout.bar_tau_bb, btbb_o, ob * ob * vb * vb);
    *nf_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_df_ladder: %s\n", e.what());
    return 1;
  }
}

extern "C" int gpu_focal_combine(
    std::size_t nc, std::size_t nx,
    const double* w, const double* e, const double* f,
    double* te_o, double* tf_o, int* nf_out) {
  try {
    CublasGuard blas;
    NonFiniteFlag flag;
    DeviceBuf dw(w, nc), de(e, nc), df(f, nc * nx);
    namespace fl = generativeqc::method::f12_focal_cuda_aot;
    const std::size_t n = fl::f12_focal_combine_arena_elements(nc, nx);
    DeviceBuf a(n);
    fl::f12_focal_combine_Inputs in{};
    in.weights = dw.ptr; in.component_energies = de.ptr; in.component_forces = df.ptr;
    auto out = fl::run_f12_focal_combine_cuda(nc, nx, in, a.ptr, n, blas.h, nullptr, flag.ptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    d2h(out.total_energy, te_o, 1);
    d2h(out.total_force, tf_o, nx);
    *nf_out = flag.read();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_focal_combine: %s\n", e.what());
    return 1;
  }
}
"""
    )

    lib = _compile_cuda_so(tmp_path, cu_src, tmp_path / "libf12_ext_gpu_parity.so")
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    rng = np.random.default_rng(50902)

    # 1. DF-UHF nuclear direction vs weights exact adjoint on real GPU!
    lib.gpu_uhf_nuclear_adjoint.argtypes = [ctypes.c_size_t] * 5 + [dp] * 24 + [ip]
    na, nb, orb, aux, ao = 4, 2, 8, 6, 10
    va, vb = orb - na, orb - nb
    W = rng.standard_normal((aux, aux))
    dJ = rng.standard_normal((aux, aux))
    dJ = 0.5 * (dJ + dJ.T)
    dR = rng.standard_normal((aux, ao, ao))
    dR = 0.5 * (dR + np.swapaxes(dR, 1, 2))
    dS = rng.standard_normal((ao, ao))
    dS = 0.5 * (dS + dS.T)
    dH = rng.standard_normal((ao, ao))
    dH = 0.5 * (dH + dH.T)
    ca, cb = rng.standard_normal((ao, orb)), rng.standard_normal((ao, orb))
    ba = rng.standard_normal((aux, orb, orb))
    bb = rng.standard_normal((aux, orb, orb))
    fsa, ssa = rng.standard_normal((orb, orb)), rng.standard_normal((orb, orb))
    fsb, ssb = rng.standard_normal((orb, orb)), rng.standard_normal((orb, orb))
    ea, eb = rng.standard_normal(na), rng.standard_normal(nb)
    za, zb = rng.standard_normal((va, na)), rng.standard_normal((vb, nb))
    sc, ra_o, rb_o = np.zeros(6), np.zeros((va, na)), np.zeros((vb, nb))
    wo, wh, wm, w3 = (
        np.zeros((ao, ao)),
        np.zeros((ao, ao)),
        np.zeros((aux, aux)),
        np.zeros((aux, ao, ao)),
    )
    nf = ctypes.c_int(-1)
    rc = lib.gpu_uhf_nuclear_adjoint(
        na,
        nb,
        orb,
        aux,
        ao,
        _dptr(W),
        _dptr(dJ),
        _dptr(dR),
        _dptr(dS),
        _dptr(dH),
        _dptr(ca),
        _dptr(ba),
        _dptr(fsa),
        _dptr(ssa),
        _dptr(ea),
        _dptr(cb),
        _dptr(bb),
        _dptr(fsb),
        _dptr(ssb),
        _dptr(eb),
        _dptr(za),
        _dptr(zb),
        _dptr(sc),
        _dptr(ra_o),
        _dptr(rb_o),
        _dptr(wo),
        _dptr(wh),
        _dptr(wm),
        _dptr(w3),
        ctypes.byref(nf),
    )
    assert rc == 0 and nf.value == 0
    fwd = float(np.sum(sc) + np.sum(za * ra_o) + np.sum(zb * rb_o))
    rev = float(np.sum(wo * dS) + np.sum(wh * dH) + np.sum(wm * dJ) + np.sum(w3 * dR))
    assert np.isclose(fwd, rev, rtol=1e-12, atol=1e-12)

    # 2. #3205 DF-UMP2 same-spin energy, partition sum & B-gradient FD on real GPU!
    lib.gpu_ump2_same.argtypes = [ctypes.c_size_t] * 3 + [dp] * 6 + [ip]
    au, no, nv = 9, 4, 6
    B = rng.standard_normal((au, no, nv))
    eo, ev = -2.0 - rng.random(no), 0.5 + rng.random(nv)

    def run_gpu_u(b_arr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        e = ctypes.c_double(0.0)
        pe, bB = np.zeros((no, no)), np.zeros_like(b_arr)
        nf_u = ctypes.c_int(-1)
        assert (
            lib.gpu_ump2_same(
                au,
                no,
                nv,
                _dptr(b_arr),
                _dptr(eo),
                _dptr(ev),
                ctypes.byref(e),
                _dptr(pe),
                _dptr(bB),
                ctypes.byref(nf_u),
            )
            == 0
            and nf_u.value == 0
        )
        return float(e.value), pe, bB

    eu, peu, bBu = run_gpu_u(B)
    assert np.isclose(np.sum(peu), eu, rtol=1e-13, atol=1e-13)
    dB = rng.standard_normal(B.shape)
    dB /= np.linalg.norm(dB)
    ep, _, _ = run_gpu_u(B + 1e-4 * dB)
    em, _, _ = run_gpu_u(B - 1e-4 * dB)
    assert abs((ep - em) / 2e-4 - float(np.sum(bBu * dB))) < 1e-8 * max(
        1.0, abs(float(np.sum(bBu * dB)))
    )

    # 3. #3201 Virtual-bounded DF ladder primal + adjoint on real GPU!
    lib.gpu_df_ladder.argtypes = [ctypes.c_size_t] * 5 + [dp] * 16 + [ip]
    oa, ob, va_l, vb_l, ax_l = 3, 2, 5, 4, 7
    taa = rng.standard_normal((oa, oa, va_l, va_l))
    taa = 0.5 * (taa - np.swapaxes(taa, 2, 3))
    tab = rng.standard_normal((oa, ob, va_l, vb_l))
    tbb = rng.standard_normal((ob, ob, vb_l, vb_l))
    tbb = 0.5 * (tbb - np.swapaxes(tbb, 2, 3))
    fa, fb = (
        rng.standard_normal((ax_l, va_l, va_l)),
        rng.standard_normal((ax_l, vb_l, vb_l)),
    )
    ra, rb = (
        rng.standard_normal((ax_l, va_l, va_l)),
        rng.standard_normal((ax_l, vb_l, vb_l)),
    )
    braa, brab, brbb = (rng.standard_normal(x.shape) for x in (taa, tab, tbb))
    r2aa, r2ab, r2bb = (np.zeros_like(x) for x in (taa, tab, tbb))
    btaa, btab, btbb = (np.zeros_like(x) for x in (taa, tab, tbb))
    nf_l = ctypes.c_int(-1)
    assert (
        lib.gpu_df_ladder(
            oa,
            ob,
            va_l,
            vb_l,
            ax_l,
            _dptr(taa),
            _dptr(tab),
            _dptr(tbb),
            _dptr(fa),
            _dptr(fb),
            _dptr(ra),
            _dptr(rb),
            _dptr(braa),
            _dptr(brab),
            _dptr(brbb),
            _dptr(r2aa),
            _dptr(r2ab),
            _dptr(r2bb),
            _dptr(btaa),
            _dptr(btab),
            _dptr(btbb),
            ctypes.byref(nf_l),
        )
        == 0
        and nf_l.value == 0
    )
    eri_ab = np.einsum("Pae,Pbf->abef", fa, rb)
    assert np.allclose(
        r2ab, np.einsum("ijef,abef->ijab", tab, eri_ab), rtol=1e-12, atol=1e-12
    )
    lhs = float(np.sum(braa * r2aa) + np.sum(brab * r2ab) + np.sum(brbb * r2bb))
    rhs = float(np.sum(btaa * taa) + np.sum(btab * tab) + np.sum(btbb * tbb))
    assert np.isclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # 4. #3206 Focal linear energy & nuclear force combiner on real GPU!
    lib.gpu_focal_combine.argtypes = [ctypes.c_size_t] * 2 + [dp] * 5 + [ip]
    nc, nx = 8, 27
    w_f, e_f, f_f = (
        rng.standard_normal(nc),
        rng.standard_normal(nc),
        rng.standard_normal((nc, nx)),
    )
    te_o, tf_o, nf_f = ctypes.c_double(0.0), np.zeros(nx), ctypes.c_int(-1)
    assert (
        lib.gpu_focal_combine(
            nc,
            nx,
            _dptr(w_f),
            _dptr(e_f),
            _dptr(f_f),
            ctypes.byref(te_o),
            _dptr(tf_o),
            ctypes.byref(nf_f),
        )
        == 0
        and nf_f.value == 0
    )
    assert np.isclose(te_o.value, float(np.dot(w_f, e_f)), rtol=1e-14)
    assert np.allclose(tf_o, w_f @ f_f, rtol=1e-14, atol=1e-14)
