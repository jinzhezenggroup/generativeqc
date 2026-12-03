#include "integrals/ecp_f12_catalog.hpp"

#include <stdexcept>
#include <string>

namespace generativeqc::integrals {
namespace {

struct RawEcpEntry {
  int channel;  // -1 for local, 0=s, 1=p, 2=d, 3=f
  unsigned power;
  double exponent;
  double coefficient;
};

// Stuttgart-Cologne ECP10MDF for Br (Z=35, 10 core electrons, Z_eff=25).
// Source: Peterson et al., J. Chem. Phys. 119, 11113 (2003); verified against
// BSE / PySCF cc-pvdz-pp.
constexpr RawEcpEntry kBrEcp10Mdf[] = {
    // s channel (l = 0)
    {0, 2, 70.024257, 49.962834},
    {0, 2, 31.178412, 370.014205},
    {0, 2, 7.156593, 10.241439},
    // p channel (l = 1)
    {1, 2, 46.773471, 99.112244},
    {1, 2, 46.184120, 198.253046},
    {1, 2, 21.713858, 28.261740},
    {1, 2, 20.941792, 56.623366},
    // d channel (l = 2)
    {2, 2, 50.698839, -18.605853},
    {2, 2, 50.644764, -27.923280},
    {2, 2, 15.447509, -0.379693},
    {2, 2, 15.500259, -0.780583},
    {2, 2, 2.800391, 0.035968},
    {2, 2, 1.077480, 0.094397},
    // f channel (l = 3)
    {3, 2, 14.465606, -1.091269},
    {3, 2, 21.234065, -2.887691},
};

// Stuttgart-Cologne ECP28MDF for I (Z=53, 28 core electrons, Z_eff=25).
// Source: Peterson et al., J. Chem. Phys. 119, 11113 (2003); verified against
// BSE / PySCF cc-pvdz-pp and tests/data/conventional_ecp_cbs/native_basis_tz.json.
constexpr RawEcpEntry kIEcp28Mdf[] = {
    // s channel (l = 0)
    {0, 2, 40.033376, 49.989649},
    {0, 2, 17.300576, 281.006556},
    {0, 2, 8.851720, 61.416739},
    // p channel (l = 1)
    {1, 2, 15.720141, 67.416239},
    {1, 2, 15.208222, 134.807696},
    {1, 2, 8.294186, 14.566548},
    {1, 2, 7.753949, 28.968422},
    // d channel (l = 2)
    {2, 2, 13.817751, 35.538756},
    {2, 2, 13.587805, 53.339759},
    {2, 2, 6.947630, 9.716466},
    {2, 2, 6.960099, 14.977500},
    // f channel (l = 3)
    {3, 2, 18.522950, -20.176618},
    {3, 2, 18.251035, -26.088077},
    {3, 2, 7.557901, -0.220434},
    {3, 2, 7.597404, -0.221646},
};

}  // namespace

int small_core_mdf_ecp_electrons(int atomic_number) noexcept {
  if (atomic_number == 35) return 10;
  if (atomic_number == 53) return 28;
  return 0;
}

std::size_t attach_small_core_mdf_ecp(core::System& orbital_system) {
  std::size_t attached = 0;
  for (std::size_t idx = 0; idx < orbital_system.atoms.size(); ++idx) {
    auto& atom = orbital_system.atoms[idx];
    const int ncore = small_core_mdf_ecp_electrons(atom.atomic_number);
    if (ncore == 0) {
      continue;
    }
    if (atom.ecp_core != 0 && atom.ecp_core != ncore) {
      throw std::invalid_argument("conflicting ecp_core already set on Br/I atom");
    }
    for (const auto& existing : orbital_system.ecp_terms) {
      if (existing.atom_index == static_cast<unsigned>(idx)) {
        throw std::invalid_argument("ECP terms already present on Br/I atom");
      }
    }
    atom.ecp_core = ncore;
    const auto append_table = [&](const auto& table) {
      for (const auto& entry : table) {
        orbital_system.ecp_terms.push_back(core::EcpTerm{static_cast<unsigned>(idx), entry.channel,
                                                         entry.power, entry.exponent,
                                                         entry.coefficient});
      }
    };
    if (atom.atomic_number == 35) {
      append_table(kBrEcp10Mdf);
    } else if (atom.atomic_number == 53) {
      append_table(kIEcp28Mdf);
    }
    ++attached;
  }
  if (attached > 0 && orbital_system.electron_count > 0) {
    int ionic_sum = 0;
    for (const auto& atom : orbital_system.atoms) {
      ionic_sum += atom.ionic_charge();
    }
    orbital_system.electron_count = ionic_sum - orbital_system.charge;
  }
  return attached;
}

void validate_f12_ecp_assignment(const core::System& obs_system, const core::System& cabs_system,
                                 const core::System& df_aux_system) {
  if (!cabs_system.ecp_terms.empty()) {
    throw std::invalid_argument(
        "CABS/OptRI auxiliary system must not carry ECP terms (ECP belongs once on OBS)");
  }
  if (!df_aux_system.ecp_terms.empty()) {
    throw std::invalid_argument(
        "DF auxiliary system must not carry ECP terms (ECP belongs once on OBS)");
  }
  if (obs_system.atoms.size() != cabs_system.atoms.size() ||
      obs_system.atoms.size() != df_aux_system.atoms.size()) {
    throw std::invalid_argument("OBS, CABS, and DF auxiliary systems must have equal atom counts");
  }
  for (std::size_t i = 0; i < obs_system.atoms.size(); ++i) {
    const int obs_core = obs_system.atoms[i].ecp_core;
    const int cabs_core = cabs_system.atoms[i].ecp_core;
    const int aux_core = df_aux_system.atoms[i].ecp_core;
    if (cabs_core != 0 && cabs_core != obs_core) {
      throw std::invalid_argument("CABS atom ecp_core conflicts with OBS ecp_core");
    }
    if (aux_core != 0 && aux_core != obs_core) {
      throw std::invalid_argument("DF auxiliary atom ecp_core conflicts with OBS ecp_core");
    }
  }
}

}  // namespace generativeqc::integrals
