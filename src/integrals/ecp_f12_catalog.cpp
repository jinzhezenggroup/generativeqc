#include "integrals/ecp_f12_catalog.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace generativeqc::integrals {

int small_core_mdf_ecp_electrons(int atomic_number) noexcept {
  if (atomic_number == 35) return 10;
  if (atomic_number == 53) return 28;
  return 0;
}

std::size_t attach_small_core_mdf_ecp(core::System& orbital_system) {
  struct PendingAttachment {
    std::size_t atom_index;
    int atomic_number;
    int ncore;
  };
  std::vector<PendingAttachment> pending;
  for (std::size_t idx = 0; idx < orbital_system.atoms.size(); ++idx) {
    const auto& atom = orbital_system.atoms[idx];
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
    pending.push_back(PendingAttachment{idx, atom.atomic_number, ncore});
  }
  if (pending.empty()) {
    return 0;
  }

  // Stage all new terms before mutating orbital_system so validation or
  // allocation failures leave the caller's system untouched.
  std::vector<core::EcpTerm> new_terms;
  const auto append_table = [&](std::size_t idx, const auto& table) {
    for (const auto& entry : table) {
      new_terms.push_back(core::EcpTerm{static_cast<unsigned>(idx), entry.channel, entry.power,
                                        entry.exponent, entry.coefficient});
    }
  };
  for (const auto& item : pending) {
    if (item.atomic_number == 35) {
      append_table(item.atom_index, detail::kBrEcp10Mdf);
    } else if (item.atomic_number == 53) {
      append_table(item.atom_index, detail::kIEcp28Mdf);
    }
  }
  orbital_system.ecp_terms.reserve(orbital_system.ecp_terms.size() + new_terms.size());
  for (const auto& item : pending) {
    orbital_system.atoms[item.atom_index].ecp_core = item.ncore;
  }
  orbital_system.ecp_terms.insert(orbital_system.ecp_terms.end(), new_terms.begin(),
                                  new_terms.end());
  if (orbital_system.electron_count > 0) {
    int ionic_sum = 0;
    for (const auto& atom : orbital_system.atoms) {
      ionic_sum += atom.ionic_charge();
    }
    orbital_system.electron_count = ionic_sum - orbital_system.charge;
  }
  return pending.size();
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
  std::vector<bool> obs_has_ecp_term(obs_system.atoms.size(), false);
  for (const auto& term : obs_system.ecp_terms) {
    if (term.atom_index >= obs_system.atoms.size()) {
      throw std::invalid_argument("OBS ECP term references out-of-range atom index");
    }
    obs_has_ecp_term[term.atom_index] = true;
  }
  for (std::size_t i = 0; i < obs_system.atoms.size(); ++i) {
    const int obs_core = obs_system.atoms[i].ecp_core;
    const int cabs_core = cabs_system.atoms[i].ecp_core;
    const int aux_core = df_aux_system.atoms[i].ecp_core;
    if (obs_core < 0 || cabs_core < 0 || aux_core < 0) {
      throw std::invalid_argument("negative ecp_core is invalid");
    }
    if (obs_core > 0 && !obs_has_ecp_term[i]) {
      throw std::invalid_argument(
          "OBS atom with nonzero ecp_core must carry scalar ECP operator terms");
    }
    if (cabs_core != 0 && cabs_core != obs_core) {
      throw std::invalid_argument("CABS atom ecp_core conflicts with OBS ecp_core");
    }
    if (aux_core != 0 && aux_core != obs_core) {
      throw std::invalid_argument("DF auxiliary atom ecp_core conflicts with OBS ecp_core");
    }
  }
}

}  // namespace generativeqc::integrals
