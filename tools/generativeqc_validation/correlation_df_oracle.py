"""Independent PySCF correlation-only DF oracle, never a production consumer.

The conventional RHF object is deliberately not density-fitted. Its orbitals,
Fock and reference energy feed PySCF's DF-MP2 and optional DF-CCSD(T). Molecular
derivatives are obtained by reconverging displaced energies, including the
auxiliary-center and metric dependence.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

if TYPE_CHECKING:
    from collections.abc import Sequence


def basis_snapshot(name: str, elements: Sequence[int]) -> BasisSet:
    """Import the exact local PySCF basis decimals for matched oracle inputs."""
    from pyscf import gto

    records = {
        number: gto.basis.load(name, gto.mole._symbol(number))
        for number in sorted({int(element) for element in elements})
    }
    checksum = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    import pyscf

    return BasisSet(
        name=name,
        elements=tuple(
            ElementBasis(
                number,
                tuple(
                    BasisShell(
                        angular_momentum=shell[0],
                        exponents=tuple(str(primitive[0]) for primitive in shell[1:]),
                        coefficients=tuple(
                            tuple(str(primitive[column]) for primitive in shell[1:])
                            for column in range(1, len(shell[1]))
                        ),
                    )
                    for shell in shells
                ),
            )
            for number, shells in records.items()
        ),
        provenance=BasisProvenance(
            "local PySCF basis library", pyscf.__version__, "Apache-2.0", checksum
        ),
        representation="spherical",
    )


def energies(
    atoms: Sequence,
    orbital: str | dict,
    auxiliary: str,
    *,
    correlation_auxiliary: str | None = None,
    triples: bool = False,
    df_reference: bool = False,
    cartesian: bool = False,
    charge: int = 0,
    diagnostics: dict | None = None,
) -> dict[str, float]:
    """Independent DF correlation with an explicitly selected RHF Hamiltonian.

    Full DF with ``correlation_auxiliary=None`` uses ``auxiliary`` in both
    reference and correlation; supplying ``correlation_auxiliary`` decouples
    JKFIT (``auxiliary``) from RIFIT/MP2FIT (``correlation_auxiliary``).
    The default deliberately retains conventional RHF for legacy qualification.
    """
    from pyscf import cc, gto, lib, scf
    from pyscf.mp import dfmp2

    lib.num_threads(1)
    molecule = gto.M(
        atom=list(atoms),
        basis=orbital,
        unit="Bohr",
        verbose=0,
        cart=cartesian,
        charge=charge,
    )

    def _attach_cartesian_spectral_cderi(df_obj: object, aux_name: str) -> None:
        # Native Cartesian auxiliaries have unit self overlap. Metric rank
        # is not invariant to AO scaling: PySCF's default Cholesky retains
        # small positive directions that the specified relative spectral
        # cutoff discards. Construct that same scientific branch using only
        # independent libcint integrals and NumPy linear algebra.
        import numpy as np
        from pyscf import df

        auxiliary_molecule = df.addons.make_auxmol(molecule, aux_name)
        normalization = 1 / np.sqrt(np.diag(auxiliary_molecule.intor("int1e_ovlp")))
        metric = auxiliary_molecule.intor("int2c2e")
        metric *= normalization[:, None] * normalization[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(metric)
        retained = eigenvalues > 1e-10 * eigenvalues[-1]
        inverse_root = (
            eigenvectors[:, retained].T / np.sqrt(eigenvalues[retained])[:, None]
        )
        three_center = df.incore.aux_e2(molecule, auxiliary_molecule, aosym="s2ij")
        df_obj.auxmol = auxiliary_molecule
        df_obj._cderi = np.ascontiguousarray(
            inverse_root @ (three_center * normalization).T
        )

    reference = scf.RHF(molecule)
    if df_reference:
        reference = reference.density_fit(auxbasis=auxiliary)
        if cartesian:
            _attach_cartesian_spectral_cderi(reference.with_df, auxiliary)
    reference.conv_tol = 1e-13
    reference.conv_tol_grad = 1e-10
    reference.max_cycle = 200
    reference.kernel()
    if not reference.converged:
        raise RuntimeError("independent conventional RHF oracle did not converge")
    if diagnostics is not None:
        import numpy as np

        overlap = reference.get_ovlp()
        diagnostics.update(
            {
                "converged": bool(reference.converged),
                "nao": molecule.nao_nr(),
                "electrons": molecule.nelectron,
                "charge": molecule.charge,
                "spin": molecule.spin,
                "occupations": reference.mo_occ.tolist(),
                "orbital_energies": reference.mo_energy.tolist(),
                "orbital_gradient_norm": float(
                    np.linalg.norm(
                        reference.get_grad(reference.mo_coeff, reference.mo_occ)
                    )
                ),
                "overlap_min_eigenvalue": float(np.linalg.eigvalsh(overlap)[0]),
                "electron_trace": float(
                    np.einsum("ij,ji", reference.make_rdm1(), overlap)
                ),
            }
        )
        if df_reference:
            auxiliary_molecule = reference.with_df.auxmol
            metric = auxiliary_molecule.intor("int2c2e")
            if cartesian:
                normalization = 1 / np.sqrt(
                    np.diag(auxiliary_molecule.intor("int1e_ovlp"))
                )
                metric *= normalization[:, None] * normalization[None, :]
            spectrum = np.linalg.eigvalsh(metric)
            diagnostics["metric"] = {
                "auxiliary_count": len(spectrum),
                "relative_threshold": 1e-10,
                "retained_rank": int(np.count_nonzero(spectrum > 1e-10 * spectrum[-1])),
                "minimum_relative_eigenvalue": float(spectrum[0] / spectrum[-1]),
            }
    corr_aux = correlation_auxiliary or auxiliary
    reuse_ref_df = df_reference and correlation_auxiliary is None
    mp2 = dfmp2.DFMP2(reference).density_fit(auxbasis=corr_aux)
    if reuse_ref_df:
        mp2.with_df = reference.with_df
    elif cartesian:
        _attach_cartesian_spectral_cderi(mp2.with_df, corr_aux)
    mp2.kernel()
    result = {"rhf": float(reference.e_tot), "mp2": float(mp2.e_tot)}
    if triples:
        coupled_cluster = cc.CCSD(reference).density_fit(auxbasis=corr_aux)
        if reuse_ref_df:
            coupled_cluster.with_df = reference.with_df
        elif cartesian:
            coupled_cluster.with_df = mp2.with_df
        coupled_cluster.conv_tol = 1e-12
        coupled_cluster.conv_tol_normt = 1e-10
        coupled_cluster.max_cycle = 150
        coupled_cluster.kernel()
        if not coupled_cluster.converged:
            raise RuntimeError("independent DF-CCSD oracle did not converge")
        if diagnostics is not None:
            diagnostics["ccsd_converged"] = bool(coupled_cluster.converged)
        result["df-ccsd(t)"] = float(coupled_cluster.e_tot + coupled_cluster.ccsd_t())
    return result
