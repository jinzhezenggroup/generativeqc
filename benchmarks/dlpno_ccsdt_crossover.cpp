/**
 * End-to-End Scaling and Canonical DF-CCSD(T) Crossover Benchmark for Definition-Faithful
 * Closed-Shell GPU DLPNO-CCSD(T0)/(T1) (Issue #245 / [LCC05]).
 *
 * Reports per-stage wall-clock timings, CUDA transfer/kernel timings, bounded host/device peak
 * memory, pair/triple sparsity, and energy error vs canonical DF-CCSD(T) across increasing
 * linear alkane chains (C2H6, C4H10, C6H14, C8H18).
 */

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/dlpno_ccsd_t.hpp"
#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_dlpno_ccsd_t;
using generativeqc::local_cc::dlpno_method_name;
using generativeqc::local_cc::dlpno_preset_name;
using generativeqc::local_cc::DlpnoCcsdTOptions;
using generativeqc::local_cc::DlpnoCcsdTResult;
using generativeqc::local_cc::DlpnoMethod;
using generativeqc::local_cc::DlpnoPreset;

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) sh.primitives.push_back(Primitive{e, c});
  sys.shells.push_back(std::move(sh));
}

System build_bundled_obs(const std::vector<Atom>& atoms, const std::string& basis_name) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp = generativeqc::molecule::expand_bundled_basis(basis_name, c_atoms,
                                                                GENERATIVEQC_BASIS_SPHERICAL);
  System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(sys, detail, 5) !=
      GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error("OBS validate failed: " + detail);
  }
  return sys;
}

System build_compact_aux(const std::vector<Atom>& atoms) {
  System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t idx = 0; idx < atoms.size(); ++idx) {
    const int z = atoms[idx].atomic_number;
    if (z == 6) {
      add_shell(sys, idx, 0, {{22.0, 1.0}});
      add_shell(sys, idx, 0, {{5.5, 1.0}});
      add_shell(sys, idx, 0, {{1.4, 1.0}});
      add_shell(sys, idx, 0, {{0.35, 1.0}});
      add_shell(sys, idx, 1, {{4.8, 1.0}});
      add_shell(sys, idx, 1, {{1.2, 1.0}});
      add_shell(sys, idx, 1, {{0.32, 1.0}});
      add_shell(sys, idx, 2, {{1.8, 1.0}});
    } else if (z == 1) {
      add_shell(sys, idx, 0, {{4.2, 1.0}});
      add_shell(sys, idx, 0, {{1.05, 1.0}});
      add_shell(sys, idx, 0, {{0.26, 1.0}});
      add_shell(sys, idx, 1, {{1.45, 1.0}});
      add_shell(sys, idx, 1, {{0.42, 1.0}});
    }
  }
  std::string detail;
  if (generativeqc::molecule::validate_and_normalize(sys, detail, 5) !=
      GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error("AUX validate failed: " + detail);
  }
  return sys;
}

std::vector<Atom> linear_alkane_atoms(std::size_t n_c) {
  constexpr double kDx = 2.38;
  constexpr double kDy = 1.65;
  std::vector<Atom> atoms;
  for (std::size_t k = 0; k < n_c; ++k) {
    const double x = static_cast<double>(k) * kDx;
    const double y = (k % 2 == 0) ? 0.0 : kDy;
    const double sgn = (k % 2 == 0) ? -1.0 : 1.0;
    atoms.push_back(Atom{6, {x, y, 0.0}});
    atoms.push_back(Atom{1, {x, y + sgn * 1.18, +1.68}});
    atoms.push_back(Atom{1, {x, y + sgn * 1.18, -1.68}});
    if (k == 0) atoms.push_back(Atom{1, {x - 1.75, y + 1.10, 0.0}});
    if (k + 1 == n_c) atoms.push_back(Atom{1, {x + 1.75, y - sgn * 1.10, 0.0}});
  }
  return atoms;
}

void print_row(const std::string& mol, const DlpnoCcsdTResult& r, double canon_total,
               bool has_canon) {
  const double err_mha = has_canon ? 1000.0 * (r.total_energy - canon_total) : 0.0;
  std::cout << std::left << std::setw(7) << mol << " | " << std::setw(14)
            << r.provenance.method_name << " | " << std::setw(18) << r.provenance.preset_name
            << " | AO=" << std::right << std::setw(3) << r.stats.n_bf << " occ=" << std::setw(2)
            << r.stats.n_act_occ << " | pairs(S/W/T)=" << std::setw(3) << r.stats.strong_ccsd_pairs
            << "/" << std::setw(3) << r.stats.weak_mp2_pairs << "/" << std::setw(3)
            << r.stats.total_unique_pairs << " trip=" << std::setw(4)
            << r.stats.active_unique_triples << " | tot=" << std::fixed << std::setprecision(3)
            << r.timing.total_sec << "s (scf=" << r.timing.df_rhf_sec
            << " dom=" << (r.timing.domain_and_fit_sec + r.timing.lmp2_and_pno_sec)
            << " cc=" << r.timing.ccsd_sec << " T=" << r.timing.triples_sec
            << " gpuK=" << r.timing.cuda_kernel_sec << " h2d=" << r.timing.cuda_h2d_sec
            << " d2h=" << r.timing.cuda_d2h_sec << ")"
            << " | devMB=" << std::setprecision(1)
            << (static_cast<double>(r.stats.cuda_peak_device_bytes) / (1024.0 * 1024.0))
            << " hostMB="
            << (static_cast<double>(r.stats.peak_pair_state_bytes + r.stats.peak_triples_bytes) /
                (1024.0 * 1024.0))
            << " pad=" << std::setprecision(2) << r.stats.gpu_padding_overhead_ratio;
  if (has_canon) {
    std::cout << " | dE=" << std::showpos << std::setprecision(3) << err_mha << std::noshowpos
              << " mHa";
  } else {
    std::cout << " | dE=   N/A";
  }
  std::cout << std::endl;
}

}  // namespace

int main() {
  try {
    bool use_cuda = false;
#if GENERATIVEQC_HAS_CUDA
    int device_count = 0;
    use_cuda = (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0);
#endif
    std::cout << "=== DLPNO-CCSD(T0)/(T1) Scaling & Canonical Crossover Benchmark (use_cuda="
              << (use_cuda ? "true" : "false") << ") ===" << std::endl;

    for (std::size_t n_c :
         {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{6}, std::size_t{8}}) {
      const std::string name = "C" + std::to_string(n_c) + "H" + std::to_string(2 * n_c + 2);
      const auto atoms = linear_alkane_atoms(n_c);
      const System obs = build_bundled_obs(atoms, "def2-svp");
      const System aux = build_compact_aux(atoms);

      bool has_canon = false;
      double canon_tot = 0.0;
      if (n_c <= 3) {
        DlpnoCcsdTOptions opt_c{};
        // On canonical orbitals (f_mi = 0), single-pass (T0) IS exact canonical (T) without
        // allocating persistent O^3 V^3 T3 blocks.
        opt_c.method = DlpnoMethod::CcsdT0;
        opt_c.preset = DlpnoPreset::CanonicalReference;
        opt_c.n_frozen_core = n_c;
        opt_c.localize_occupied = false;
        opt_c.use_cuda = use_cuda;
        const auto rc = compute_dlpno_ccsd_t(obs, aux, opt_c);
        has_canon = true;
        canon_tot = rc.total_energy;
        print_row(name, rc, canon_tot, true);
      }

      for (DlpnoPreset preset : {DlpnoPreset::NormalPNO, DlpnoPreset::TightPNO}) {
        for (DlpnoMethod method : {DlpnoMethod::CcsdT0, DlpnoMethod::CcsdT1}) {
          if (n_c >= 6 && method == DlpnoMethod::CcsdT1) {
            continue;
          }
          DlpnoCcsdTOptions opt{};
          opt.method = method;
          opt.preset = preset;
          opt.n_frozen_core = n_c;
          opt.localize_occupied = true;
          opt.use_cuda = use_cuda;
          const auto r = compute_dlpno_ccsd_t(obs, aux, opt);
          print_row(name, r, canon_tot, has_canon);
        }
      }
      std::cout << std::endl;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << std::endl;
    return 1;
  }
}
