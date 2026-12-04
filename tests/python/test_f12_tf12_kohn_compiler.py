"""Compiler and independent PySCF oracle tests for Köhn (T)-F12 (#3202)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc_compiler.cc.tf12_kohn import (
    build_kohn_tf12_cabs_energy_program,
    build_kohn_tf12_vir_coupling_program,
    emit_kohn_tf12_aot_cpu,
    emit_kohn_tf12_aot_cuda,
)
from generativeqc_compiler.tensor import execute


def test_kohn_tf12_tensorir_and_aot_emission() -> None:
    rng = np.random.default_rng(3202)
    nv, nx = 4, 3
    f_vc = rng.normal(size=(nv, nv, nx))
    c_til = rng.normal(size=(nx, nv))
    vir_prog = build_kohn_tf12_vir_coupling_program(nv, nx)
    delta_w = execute(vir_prog, {"f_virt_cabs": f_vc, "c_tilde": c_til}).outputs[
        "delta_w"
    ]
    np.testing.assert_allclose(
        delta_w, np.einsum("abx,xc->abc", f_vc, c_til), atol=1e-13, rtol=1e-13
    )

    w_cabs = rng.normal(size=(nv, nv, nx))
    v_cabs = rng.normal(size=(nv, nv, nx))
    denom = -np.abs(rng.normal(loc=2.0, scale=0.3, size=(nv, nv, nx))) - 0.5
    cabs_prog = build_kohn_tf12_cabs_energy_program(nv, nx)
    e_cabs = float(
        execute(
            cabs_prog, {"w_cabs": w_cabs, "v_cabs": v_cabs, "denom_cabs": denom}
        ).outputs["energy"]
    )
    ref_e = float(np.sum((2.0 * w_cabs - np.swapaxes(w_cabs, 0, 1)) * v_cabs / denom))
    np.testing.assert_allclose(e_cabs, ref_e, atol=1e-13, rtol=1e-13)

    cpu_src = emit_kohn_tf12_aot_cpu()
    cuda_src = emit_kohn_tf12_aot_cuda()
    assert "run_kohn_tf12_vir_coupling_cpu" in cpu_src
    assert "run_kohn_tf12_cabs_energy_cpu" in cpu_src
    assert "run_kohn_tf12_vir_coupling_cuda" in cuda_src
    assert "run_kohn_tf12_cabs_energy_cuda" in cuda_src


def test_kohn_tf12_zero_geminal_matches_pyscf_ccsd_t() -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import ao2mo, cc, gto, scf

    mol = gto.Mole()
    mol.atom = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 1.43, 1.11)),
        ("H", (0.0, -1.43, 1.11)),
    ]
    mol.unit = "Bohr"
    mol.basis = {
        "O": [
            [0, [130.7, 0.1543], [23.81, 0.5353], [6.44, 0.4446]],
            [0, [5.03, -0.0999], [1.17, 0.3995], [0.38, 0.7001]],
            [1, [5.03, 0.1559], [1.17, 0.6077], [0.38, 0.3920]],
        ],
        "H": [[0, [3.42, 0.5], [0.62, 0.5]], [0, [0.17, 1.0]]],
    }
    mol.build()
    mf = scf.RHF(mol).run(conv_tol=1e-13, verbose=0)
    mycc = cc.CCSD(mf).run(conv_tol=1e-12, conv_tol_normt=1e-11, verbose=0)
    e_pyscf = float(mycc.ccsd_t())

    no = mol.nelectron // 2
    nmo = mf.mo_coeff.shape[1]
    nv = nmo - no
    eps = mf.mo_energy
    eri = ao2mo.full(mol, mf.mo_coeff, compact=False).reshape(nmo, nmo, nmo, nmo)
    v_ovov = eri[:no, no:, :no, no:]
    v_vvvo = eri[no:, no:, no:, :no]
    v_ooov = eri[:no, :no, :no, no:]
    t1 = mycc.t1
    t2 = mycc.t2

    # Exact closed-shell Lee-Rendell-Taylor formula used by compute_kohn_tf12_energy_cpu:
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    e_calc = 0.0
    for i in range(no):
        for j in range(no):
            for k in range(no):
                occ = (i, j, k)
                w = np.zeros((nv, nv, nv))
                for p in perms:
                    pi, pj, pk = occ[p[0]], occ[p[1]], occ[p[2]]
                    # term[a', b', c'] = sum_d (b'd|a'pi) t2[pj, pk, d, c'] - sum_l (l pj|pk c') t2[pi, l, a', b']
                    term = np.einsum(
                        "bda,dc->abc", v_vvvo[:, :, :, pi], t2[pj, pk]
                    ) - np.einsum("lc,lab->abc", v_ooov[:, pj, pk, :], t2[pi, :, :, :])
                    inv_p = [0, 0, 0]
                    for ax, dst in enumerate(p):
                        inv_p[dst] = ax
                    w += np.transpose(term, inv_p)
                v = (
                    w
                    + np.einsum("a,b,c->abc", np.ones(nv), np.ones(nv), t1[k])
                    * v_ovov[i, :, j, :][:, :, None]
                    + np.einsum("ac,b->abc", v_ovov[i, :, k, :], t1[j])
                    + np.einsum("bc,a->abc", v_ovov[j, :, k, :], t1[i])
                )
                denom = (
                    eps[i]
                    + eps[j]
                    + eps[k]
                    - eps[no:, None, None]
                    - eps[None, no:, None]
                    - eps[None, None, no:]
                )
                z = 4.0 * w + np.transpose(w, (1, 2, 0)) + np.transpose(w, (2, 0, 1))
                e_calc += float(
                    np.sum(z * (v - np.transpose(v, (2, 1, 0))) / denom) / 3.0
                )

    np.testing.assert_allclose(e_calc, e_pyscf, atol=1e-12, rtol=1e-10)

    # Also cross-check the exact LiH STO-3G PySCF ccsd_t() reference pinned by the native
    # `compute_kohn_tf12_energy_cpu` test in `tests/native/test_f12_3205_3202.cpp`.
    lih = gto.M(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.015))],
        basis="sto-3g",
        unit="Bohr",
        verbose=0,
    )
    lih_mf = scf.RHF(lih).run(conv_tol=1e-13, verbose=0)
    lih_cc = cc.CCSD(lih_mf).run(conv_tol=1e-13, conv_tol_normt=1e-12, verbose=0)
    np.testing.assert_allclose(
        float(lih_cc.ccsd_t()), -8.3934469146367228e-06, atol=1e-12, rtol=1e-10
    )
    assert pyscf is not None
