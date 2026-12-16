"""Tests for offline CODATA 2022, NIST/IUPAC isotopes, tblite, and solvation snapshots."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
from generativeqc import constants as gqc_constants
from generativeqc import vibrations
from generativeqc.constants import codata_2022, constants_provenance
from generativeqc.elements import (
    default_atomic_masses,
    isotope_mass,
    most_abundant_isotope_mass,
    standard_atomic_weight,
)
from generativeqc.solvation import (
    SolventSpec,
    available_solvents,
    cavity_radius_angstrom,
    cavity_radius_bohr,
    get_solvent,
    solvation_provenance,
)

from tools.parameters.import_tblite_parameters import verify_against_native_headers

ROOT = Path(__file__).resolve().parents[2]


def test_codata_2022_constants_identities_and_vibrations_parity() -> None:
    # Exact NIST CODATA 2022 fundamental values
    assert gqc_constants.SPEED_OF_LIGHT_M_S == 299792458.0
    assert gqc_constants.BOHR_RADIUS_M == 5.29177210544e-11
    assert gqc_constants.HARTREE_ENERGY_J == 4.3597447222060e-18
    assert gqc_constants.DALTON_KG == 1.66053906892e-27
    assert abs(gqc_constants.BOHR_TO_ANGSTROM - 0.529177210544) < 1e-15
    assert (
        abs(gqc_constants.BOHR_TO_ANGSTROM * gqc_constants.ANGSTROM_TO_BOHR - 1.0)
        < 1e-15
    )
    assert abs(gqc_constants.HARTREE_TO_EV * gqc_constants.EV_TO_HARTREE - 1.0) < 1e-15
    assert (
        abs(
            gqc_constants.HARTREE_TO_EV
            - gqc_constants.HARTREE_ENERGY_J / gqc_constants.ELEMENTARY_CHARGE_C
        )
        < 1e-11
    )
    assert (
        abs(gqc_constants.HARTREE_TO_KJ_MOL / 4.184 - gqc_constants.HARTREE_TO_KCAL_MOL)
        < 1e-14
    )
    assert abs(gqc_constants.HARTREE_TO_KCAL_MOL - 627.5094740631) < 1e-7

    # Exact bit-for-bit match with vibrations.py's pinned 2022 CODATA SI values
    assert gqc_constants.HESSIAN_AU_TO_CM1 == vibrations._FREQUENCY_CM1
    assert gqc_constants.BOHR_TO_ANGSTROM == vibrations._BOHR_ANGSTROM

    # Immutable mapping & provenance
    with pytest.raises(TypeError):
        codata_2022()["bohr_to_angstrom"] = 0.0  # type: ignore[index]
    prov = constants_provenance()
    assert prov["license"] == "Public-Domain-US-Government"
    assert len(prov["allascii_sha256"]) == 64


def test_cpp_constants_and_isotopes_headers_compile_and_match_python(
    tmp_path: Path,
) -> None:
    src = tmp_path / "check_constants_isotopes.cpp"
    exe = tmp_path / "check_constants_isotopes"
    src.write_text(
        """
#include <cmath>
#include <cstdio>
#include "generativeqc/constants.hpp"
#include "molecule/isotopes.hpp"

int main() {
  namespace c = generativeqc::constants::codata2022;
  namespace m = generativeqc::molecule;
  static_assert(m::kMaxAtomicNumber == 118u);
  static_assert(m::standard_atomic_weight(0) == 0.0);
  static_assert(m::standard_atomic_weight(119) == 0.0);
  std::printf("%.17g %.17g %.17g %.17g %.17g %.17g\\n",
              c::kBohrToAngstrom,
              c::kHartreeToEv,
              c::kHessianAuToCm1,
              m::standard_atomic_weight(1),
              m::most_abundant_isotope_mass(8),
              m::most_abundant_isotope_mass(17));
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    out = subprocess.check_output([str(exe)], text=True).strip().split()
    bohr_ang, eh_ev, hess_cm1, h_std, o_iso, cl_iso = (float(x) for x in out)
    assert bohr_ang == gqc_constants.BOHR_TO_ANGSTROM
    assert eh_ev == gqc_constants.HARTREE_TO_EV
    assert hess_cm1 == gqc_constants.HESSIAN_AU_TO_CM1
    assert h_std == standard_atomic_weight("H")
    assert o_iso == most_abundant_isotope_mass("O")
    assert cl_iso == most_abundant_isotope_mass("Cl")


def test_atomic_weights_and_isotopes_cover_all_118_elements_and_match_pyscf() -> None:
    no_std_z = {43, 61, 84, 85, 86, 87, 88, 89, *range(93, 119)}
    for z in range(1, 119):
        m = most_abundant_isotope_mass(z)
        assert math.isfinite(m) and m > 0.0
        if z not in no_std_z:
            w = standard_atomic_weight(z)
            assert math.isfinite(w) and w > 0.0

    # Key nuclide checks including D, T, 12C exact, 13C, 18O, 35Cl/37Cl
    assert isotope_mass("C", 12) == 12.0
    assert abs(isotope_mass("C", 13) - 13.00335483507) < 1e-10
    assert abs(isotope_mass("H", 1) - 1.00782503223) < 1e-10
    assert abs(isotope_mass("D") - 2.01410177812) < 1e-10
    assert abs(isotope_mass("T") - 3.0160492779) < 1e-9
    assert isotope_mass("D") == isotope_mass("H", 2)
    assert abs(isotope_mass("O", 16) - 15.99491461957) < 1e-10
    assert abs(isotope_mass("O", 18) - 17.99915961286) < 1e-10
    assert abs(isotope_mass("Cl", 35) - 34.968852682) < 1e-8
    assert abs(isotope_mass("Cl", 37) - 36.965902602) < 1e-8

    # Helper for explicit mass-passing into vibrations.analyze_harmonic_modes
    h2o = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.43, 1.11)), ("D", (0.0, -1.43, 1.11))]
    masses = default_atomic_masses(h2o, mode="most_abundant")
    assert len(masses) == 3
    assert masses[0] == isotope_mass("O", 16)
    assert masses[1] == isotope_mass("H", 1)
    assert masses[2] == isotope_mass("D")

    std = default_atomic_masses(["O", "H", "D"], mode="standard")
    assert std == (
        standard_atomic_weight("O"),
        standard_atomic_weight("H"),
        isotope_mass("D"),
    )
    with pytest.raises(TypeError, match="not str/bytes"):
        default_atomic_masses("OH")
    with pytest.raises(ValueError, match="integer"):
        isotope_mass("D", 2.0)  # type: ignore[arg-type]

    # Elements without an IUPAC CIAAW standard atomic weight (e.g. Tc) must not
    # be reported as standard weights, while isotope-mass lookups remain valid.
    for elem in ("Tc", "Pm", "Po", "Np"):
        with pytest.raises(ValueError, match="no IUPAC CIAAW standard atomic weight"):
            standard_atomic_weight(elem)
        with pytest.raises(ValueError, match="no IUPAC CIAAW standard atomic weight"):
            default_atomic_masses([elem], mode="standard")
        assert most_abundant_isotope_mass(elem) > 0.0
    assert abs(standard_atomic_weight("Mo") - 95.95) < 1e-6

    # Cross-check CIAAW standard weights against PySCF's element table when available
    pyscf_elements = pytest.importorskip("pyscf.data.elements")
    no_std_z = {43, 61, 84, 85, 86, 87, 88, 89, *range(93, 119)}
    for z in range(1, 119):
        if z in no_std_z:
            with pytest.raises(
                ValueError, match="no IUPAC CIAAW standard atomic weight"
            ):
                standard_atomic_weight(z)
        else:
            assert standard_atomic_weight(z) == pytest.approx(
                pyscf_elements.MASSES[z], rel=1e-12
            )

    with pytest.raises(ValueError, match="unknown isotope"):
        isotope_mass("C", 99)


def test_tblite_parameter_snapshot_matches_native_xtb_headers() -> None:
    snap_path = ROOT / "tools/parameters/tblite_parameters.json"
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snapshot["schema"] == "generativeqc.tblite-parameters"
    assert snapshot["schema_version"] == 1
    assert snapshot["upstream"]["license"] == "LGPL-3.0-or-later"
    assert set(snapshot["methods"]) == {"GFN1-xTB", "GFN2-xTB", "IPEA1-xTB"}
    assert len(snapshot["spin_constants"]) == 86
    for method_data in snapshot["methods"].values():
        assert method_data["max_element"] == 86
        assert len(method_data["rep_alpha"]) == 86
        assert len(method_data["rep_zeff"]) == 86
        assert len(method_data["gam"]) == 86
        assert len(method_data["gam3"]) == 86

    report = verify_against_native_headers(snapshot)
    assert report["max_spin_diff"] == 0.0
    assert report["max_gfn2_global_diff"] == 0.0
    assert report["verified_elements"] == 86


def test_solvation_registry_solvents_aliases_and_cavity_radii() -> None:
    solvents = available_solvents()
    assert len(solvents) >= 90
    for required in (
        "water",
        "methanol",
        "ethanol",
        "acetonitrile",
        "dimethylsulfoxide",
        "dimethylformamide",
        "tetrahydrofuran",
        "methylenechloride",
        "chloroform",
        "acetone",
        "toluene",
        "benzene",
        "hexane",
        "cyclohexane",
    ):
        assert required in solvents

    water = get_solvent("water")
    assert isinstance(water, SolventSpec)
    assert water == get_solvent("H2O")
    assert water.dielectric == pytest.approx(78.36)
    assert water.refractive_index == pytest.approx(1.3328)
    assert water.optical_dielectric == pytest.approx(
        water.refractive_index**2, rel=1e-12
    )
    assert water.abraham_acidity == pytest.approx(0.82)
    assert water.abraham_basicity == pytest.approx(0.35)
    assert water.aromaticity_squared == pytest.approx(0.0)
    assert water.halogenicity_squared == pytest.approx(0.0)
    chloroform = get_solvent("chloroform")
    assert chloroform.halogenicity_squared == pytest.approx(0.5625)
    toluene = get_solvent("toluene")
    assert toluene.aromaticity_squared == pytest.approx(0.734449)

    # Aliases normalize case, spaces, and punctuation
    assert get_solvent("DMSO").name == "dimethylsulfoxide"
    assert get_solvent("DMF").name == "dimethylformamide"
    assert get_solvent("THF").name == "tetrahydrofuran"
    assert get_solvent("MeCN").name == "acetonitrile"
    assert get_solvent("DCM").name == "methylenechloride"
    assert get_solvent("CH2Cl2").name == "methylenechloride"
    assert get_solvent("CHCl3").name == "chloroform"
    assert get_solvent("n-hexane").name == "hexane"

    # Cavity radii across all 3 models
    assert cavity_radius_angstrom("C", model="bondi") == pytest.approx(1.70)
    assert cavity_radius_angstrom("C", model="cosmo") == pytest.approx(2.00)
    assert cavity_radius_angstrom("C", model="d3") == pytest.approx(1.45515)
    assert cavity_radius_bohr("O", model="bondi") == pytest.approx(
        1.52 * gqc_constants.ANGSTROM_TO_BOHR, rel=1e-12
    )

    # Fail-closed on unknown solvent, model, or unparameterized Bondi transition metal
    with pytest.raises(KeyError):
        get_solvent("not_a_real_solvent")
    with pytest.raises(ValueError, match="unsupported cavity radius model"):
        cavity_radius_angstrom("C", model="unknown")
    with pytest.raises(ValueError, match="does not tabulate"):
        cavity_radius_angstrom("Fe", model="bondi")

    prov = solvation_provenance()
    assert prov["license"] == "LGPL-3.0-or-later"
    assert len(prov["sha256"]) == 64
