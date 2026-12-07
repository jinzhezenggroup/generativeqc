"""Termwise verification of canonical RHF and UHF CCSD-F12b equations (#3588 1.1a & 1.1b).

Compares the SP-dressed spatial RHF and spin-orbital UHF (aa, bb, ab) residuals
and geminal energy couplings produced by the compiler reference programs
(f12_residual, f12_geminal_energy, uccsd_f12_sources) against NumPy formulas.
These tests do not invoke the native routines in src/posthf/f12_ccsd.cpp or
src/posthf/f12_ccsd_uhf.cpp (native parity is verified separately in
tests/native/test_f12_3588_part1.cpp). This module verifies:
  1. Connected-only C*t2 energy coupling (no factor-of-2 double counting, no t1*t1).
  2. Complete V_vv, -V_vo t1 - t1 V_ov doubles terms, singles source, and singles
     energy back-coupling (Knizia Eqs. 4.123-4.127).
  3. Nonzero antisymmetrized aa, bb, ab spin-orbital blocks (n_o >= 2, n_v >= 2).
  4. Exact closed-shell spin-orbital reduction to spatial RHF.
"""

from __future__ import annotations

import numpy as np
from generativeqc_compiler.cc.f12_geminal_energy import all_pair_geminal_energy
from generativeqc_compiler.cc.f12_residual import fixed_pair_cc_residual
from generativeqc_compiler.cc.uccsd_f12_sources import (
    build_uccsd_f12_correction_program,
)
from generativeqc_compiler.cc.uccsd_layout import UCCSDLayout
from generativeqc_compiler.tensor import execute


def test_rhf_ccsd_f12b_residuals_and_energy_match_compiler_ir() -> None:
    rng = np.random.default_rng(42)
    no, nv = 3, 4
    # Particle-exchange symmetric raw tensors: T[i, j, p, q] == T[j, i, q, p].
    v_raw = rng.normal(size=(no, no, no + nv, no + nv))
    v_raw = 0.5 * (v_raw + v_raw.transpose(1, 0, 3, 2))
    c_raw = rng.normal(size=(no, no, nv, nv))
    c_raw = 0.5 * (c_raw + c_raw.transpose(1, 0, 3, 2))
    t1 = rng.normal(size=(no, nv))
    t2 = rng.normal(size=(no, no, nv, nv))
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))

    v_vv = v_raw[:, :, no:, no:]
    v_vo = v_raw[:, :, no:, :no]
    v_ov = v_raw[:, :, :no, no:]

    # 1. Compiler reference via fixed_pair_cc_residual (Knizia Eqs. 4.123-4.124).
    prog_diag = fixed_pair_cc_residual(no, nv, diagonal=True)
    prog_off = fixed_pair_cc_residual(no, nv, diagonal=False)
    r1_comp = np.zeros((no, nv))
    r2_comp = np.zeros((no, no, nv, nv))
    for i in range(no):
        sel_i = np.zeros(no)
        sel_i[i] = 1.0
        out = execute(
            prog_diag,
            {
                "t1": t1,
                "v_vv": v_vv[i, i],
                "v_ov": v_ov[i, i],
                "v_vo": v_vo[i, i],
                "fock_coupling_vv": c_raw[i, i],
                "select_m": sel_i,
            },
        )
        r2_comp[i, i] = out.outputs["doubles_mn"]
        r1_comp[i] += out.outputs["singles_m"]
        for j in range(i + 1, no):
            sel_j = np.zeros(no)
            sel_j[j] = 1.0
            out = execute(
                prog_off,
                {
                    "t1": t1,
                    "v_vv": v_vv[i, j],
                    "v_ov": v_ov[i, j],
                    "v_vo": v_vo[i, j],
                    "fock_coupling_vv": c_raw[i, j],
                    "select_m": sel_i,
                    "select_n": sel_j,
                },
            )
            r2_comp[i, j] = out.outputs["doubles_mn"]
            r2_comp[j, i] = out.outputs["doubles_mn"].T
            r1_comp[i] += out.outputs["singles_m"]
            r1_comp[j] += out.outputs["singles_n"]

    # 2. Compiler reference via all_pair_geminal_energy (Knizia Eqs. 4.125-4.127).
    prog_e = all_pair_geminal_energy(no, nv)
    zeros_oooo = np.zeros((no, no, no, no))
    zeros_oo = np.zeros((no, no))
    out_e = execute(
        prog_e,
        {
            "v": zeros_oooo,
            "x": zeros_oooo,
            "b": zeros_oooo,
            "foo": zeros_oo,
            "t1": t1,
            "c": c_raw,
            "t2": t2,
            "v_vv": v_vv,
            "v_vo": v_vo,
            "v_ov": v_ov,
        },
    )
    e_c_comp = float(out_e.outputs["f12a_geminal_energy"])
    e_f12b_comp = float(out_e.outputs["f12b_extra_energy"])

    # 3. SP-dressed spatial formulation implemented in src/posthf/f12_ccsd.cpp.
    c_sp = 0.375 * c_raw + 0.125 * c_raw.transpose(0, 1, 3, 2)
    w_vv = 0.375 * v_vv + 0.125 * v_vv.transpose(0, 1, 3, 2)
    w_vo = 0.375 * v_vo + 0.125 * v_ov.transpose(0, 1, 3, 2)

    r1_cpp = np.zeros((no, nv))
    for i in range(no):
        for j in range(no):
            r1_cpp[i] += 2.0 * w_vo[i, j, :, j] - w_vo[j, i, :, j]

    r2_cpp = (
        c_sp
        + w_vv
        - np.einsum("ijak,kb->ijab", w_vo, t1)
        - np.einsum("jibk,ka->ijab", w_vo, t1)
    )

    tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
    l_t2 = 2.0 * t2 - t2.transpose(0, 1, 3, 2)
    l_tau = 2.0 * tau - tau.transpose(0, 1, 3, 2)
    e_c_cpp = float(np.sum(l_t2 * c_sp))
    e_f12b_cpp = float(np.sum(l_tau * w_vv) + 2.0 * np.sum(r1_cpp * t1))

    np.testing.assert_allclose(r1_cpp, r1_comp, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r2_cpp, r2_comp, rtol=0.0, atol=1e-14)
    assert abs(e_c_cpp - e_c_comp) < 1e-14
    assert abs(e_f12b_cpp - e_f12b_comp) < 1e-14

    # 4. Issue #3588 section 1.1b exact scalar reproducer:
    #    no=1, nv=1, t1=0, C=0, V_vv=0.06, V_vo=V_ov=0.04 => r1=0.02, r2=0.03.
    prog_scalar = fixed_pair_cc_residual(1, 1, diagonal=True)
    out_scalar = execute(
        prog_scalar,
        {
            "t1": np.zeros((1, 1)),
            "v_vv": np.array([[0.06]]),
            "v_ov": np.array([[0.04]]),
            "v_vo": np.array([[0.04]]),
            "fock_coupling_vv": np.zeros((1, 1)),
            "select_m": np.array([1.0]),
        },
    )
    np.testing.assert_allclose(
        out_scalar.outputs["singles_m"], np.array([0.02]), rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        out_scalar.outputs["doubles_mn"], np.array([[0.03]]), rtol=0.0, atol=1e-15
    )


def test_uhf_ccsd_f12b_nonzero_spin_blocks_match_compiler_ir() -> None:
    rng = np.random.default_rng(123)
    oa, ob, va, vb = 3, 2, 4, 3
    layout = UCCSDLayout(oa, ob, va, vb)
    prog = build_uccsd_f12_correction_program(layout)

    t1a = rng.normal(size=(oa, va))
    t1b = rng.normal(size=(ob, vb))
    t2aa = rng.normal(size=(oa, oa, va, va))
    t2aa = 0.25 * (
        t2aa
        - t2aa.transpose(1, 0, 2, 3)
        - t2aa.transpose(0, 1, 3, 2)
        + t2aa.transpose(1, 0, 3, 2)
    )
    t2bb = rng.normal(size=(ob, ob, vb, vb))
    t2bb = 0.25 * (
        t2bb
        - t2bb.transpose(1, 0, 2, 3)
        - t2bb.transpose(0, 1, 3, 2)
        + t2bb.transpose(1, 0, 3, 2)
    )
    t2ab = rng.normal(size=(oa, ob, va, vb))

    c_aa = rng.normal(size=(oa, oa, va, va))
    c_aa = 0.25 * (
        c_aa
        - c_aa.transpose(1, 0, 2, 3)
        - c_aa.transpose(0, 1, 3, 2)
        + c_aa.transpose(1, 0, 3, 2)
    )
    c_bb = rng.normal(size=(ob, ob, vb, vb))
    c_bb = 0.25 * (
        c_bb
        - c_bb.transpose(1, 0, 2, 3)
        - c_bb.transpose(0, 1, 3, 2)
        + c_bb.transpose(1, 0, 3, 2)
    )
    c_ab = rng.normal(size=(oa, ob, va, vb))

    w_vv_aa = rng.normal(size=(oa, oa, va, va))
    w_vv_aa = 0.25 * (
        w_vv_aa
        - w_vv_aa.transpose(1, 0, 2, 3)
        - w_vv_aa.transpose(0, 1, 3, 2)
        + w_vv_aa.transpose(1, 0, 3, 2)
    )
    w_vv_bb = rng.normal(size=(ob, ob, vb, vb))
    w_vv_bb = 0.25 * (
        w_vv_bb
        - w_vv_bb.transpose(1, 0, 2, 3)
        - w_vv_bb.transpose(0, 1, 3, 2)
        + w_vv_bb.transpose(1, 0, 3, 2)
    )
    w_vv_ab = rng.normal(size=(oa, ob, va, vb))

    w_vo_aa = rng.normal(size=(oa, oa, va, oa))
    w_vo_aa = 0.5 * (w_vo_aa - w_vo_aa.transpose(1, 0, 2, 3))
    w_vo_bb = rng.normal(size=(ob, ob, vb, ob))
    w_vo_bb = 0.5 * (w_vo_bb - w_vo_bb.transpose(1, 0, 2, 3))
    w_vo_ab = rng.normal(size=(oa, ob, va, ob))
    w_ov_ab = rng.normal(size=(oa, ob, oa, vb))

    # Ensure all three spin blocks (aa, bb, ab) are strictly nonzero.
    assert (
        np.linalg.norm(t2aa) > 0.1
        and np.linalg.norm(t2bb) > 0.1
        and np.linalg.norm(t2ab) > 0.1
    )
    assert np.linalg.norm(w_vo_aa) > 0.1 and np.linalg.norm(w_vo_bb) > 0.1

    out = execute(
        prog,
        {
            "t1a": t1a,
            "t1b": t1b,
            "t2aa": t2aa,
            "t2bb": t2bb,
            "t2ab": t2ab,
            "c_f12_aaaa": c_aa,
            "c_f12_bbbb": c_bb,
            "c_f12_abab": c_ab,
            "c_f12_baba": c_ab.transpose(1, 0, 3, 2),
            "c_f12_abba": -c_ab.transpose(0, 1, 3, 2),
            "c_f12_baab": -c_ab.transpose(1, 0, 2, 3),
            "w_vv_aaaa": w_vv_aa,
            "w_vv_bbbb": w_vv_bb,
            "w_vv_abab": w_vv_ab,
            "w_vv_baba": w_vv_ab.transpose(1, 0, 3, 2),
            "w_vv_abba": -w_vv_ab.transpose(0, 1, 3, 2),
            "w_vv_baab": -w_vv_ab.transpose(1, 0, 2, 3),
            "w_vo_aaaa": w_vo_aa,
            "w_vo_bbbb": w_vo_bb,
            "w_vo_abab": w_vo_ab,
            "w_vo_abba": -w_ov_ab.transpose(0, 1, 3, 2),
            "w_vo_baba": w_ov_ab.transpose(1, 0, 3, 2),
            "w_vo_baab": -w_vo_ab.transpose(1, 0, 2, 3),
            "fixed_geminal_energy": np.array(0.0),
        },
    )

    r1a_cpp = np.einsum("ijaj->ia", w_vo_aa) + np.einsum("ijaj->ia", w_vo_ab)
    r1b_cpp = np.einsum("ijaj->ia", w_vo_bb) + np.einsum("ijib->jb", w_ov_ab)
    r2aa_cpp = (
        c_aa
        + w_vv_aa
        - np.einsum("ijak,kb->ijab", w_vo_aa, t1a)
        + np.einsum("ijbk,ka->ijab", w_vo_aa, t1a)
    )
    r2bb_cpp = (
        c_bb
        + w_vv_bb
        - np.einsum("ijak,kb->ijab", w_vo_bb, t1b)
        + np.einsum("ijbk,ka->ijab", w_vo_bb, t1b)
    )
    r2ab_cpp = (
        c_ab
        + w_vv_ab
        - np.einsum("ijak,kb->ijab", w_vo_ab, t1b)
        - np.einsum("ijkb,ka->ijab", w_ov_ab, t1a)
    )

    tau_aa = (
        t2aa + np.einsum("ia,jb->ijab", t1a, t1a) - np.einsum("ib,ja->ijab", t1a, t1a)
    )
    tau_bb = (
        t2bb + np.einsum("ia,jb->ijab", t1b, t1b) - np.einsum("ib,ja->ijab", t1b, t1b)
    )
    tau_ab = t2ab + np.einsum("ia,jb->ijab", t1a, t1b)

    e_cpp = float(
        0.25 * np.sum(c_aa * t2aa)
        + 0.25 * np.sum(c_bb * t2bb)
        + np.sum(c_ab * t2ab)
        + 0.25 * np.sum(w_vv_aa * tau_aa)
        + 0.25 * np.sum(w_vv_bb * tau_bb)
        + np.sum(w_vv_ab * tau_ab)
        + np.sum(r1a_cpp * t1a)
        + np.sum(r1b_cpp * t1b)
    )

    for name, val in [
        ("r1a", r1a_cpp),
        ("r1b", r1b_cpp),
        ("r2aa", r2aa_cpp),
        ("r2bb", r2bb_cpp),
        ("r2ab", r2ab_cpp),
    ]:
        np.testing.assert_allclose(val, out.outputs[name], rtol=0.0, atol=1e-14)
    assert abs(e_cpp - float(out.outputs["correlation_energy"])) < 1e-14


def test_uhf_spin_orbital_reduces_identically_to_rhf_closed_shell() -> None:
    rng = np.random.default_rng(7)
    no, nv = 3, 4
    v_raw = rng.normal(size=(no, no, no + nv, no + nv))
    v_raw = 0.5 * (v_raw + v_raw.transpose(1, 0, 3, 2))
    c_raw = rng.normal(size=(no, no, nv, nv))
    c_raw = 0.5 * (c_raw + c_raw.transpose(1, 0, 3, 2))
    t1 = rng.normal(size=(no, nv))
    t2 = rng.normal(size=(no, no, nv, nv))
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))

    v_vv = v_raw[:, :, no:, no:]
    v_vo = v_raw[:, :, no:, :no]
    v_ov = v_raw[:, :, :no, no:]

    # Spatial RHF SP-dressed quantities.
    c_sp = 0.375 * c_raw + 0.125 * c_raw.transpose(0, 1, 3, 2)
    w_vv = 0.375 * v_vv + 0.125 * v_vv.transpose(0, 1, 3, 2)
    w_vo = 0.375 * v_vo + 0.125 * v_ov.transpose(0, 1, 3, 2)
    r1_rhf = np.einsum("ijaj->ia", 2.0 * w_vo) - np.einsum("jiaj->ia", w_vo)
    r2_rhf = (
        c_sp
        + w_vv
        - np.einsum("ijak,kb->ijab", w_vo, t1)
        - np.einsum("jibk,ka->ijab", w_vo, t1)
    )
    tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
    e_rhf = float(
        np.sum((2.0 * t2 - t2.transpose(0, 1, 3, 2)) * c_sp)
        + np.sum((2.0 * tau - tau.transpose(0, 1, 3, 2)) * w_vv)
        + 2.0 * np.sum(r1_rhf * t1)
    )

    # Closed-shell spin-orbital UHF quantities built from identical spatial integrals.
    t2_aa = t2 - t2.transpose(0, 1, 3, 2)
    c_aa = 0.25 * (c_raw - c_raw.transpose(0, 1, 3, 2))
    w_vv_aa = 0.25 * (v_vv - v_vv.transpose(0, 1, 3, 2))
    w_vo_aa = 0.25 * (v_vo - v_ov.transpose(0, 1, 3, 2))
    c_ab = c_sp
    w_vv_ab = w_vv
    w_vo_ab = w_vo
    w_ov_ab = w_vo.transpose(1, 0, 3, 2)

    r1a_uhf = np.einsum("ijaj->ia", w_vo_aa) + np.einsum("ijaj->ia", w_vo_ab)
    r1b_uhf = np.einsum("ijaj->ia", w_vo_aa) + np.einsum("ijib->jb", w_ov_ab)
    r2ab_uhf = (
        c_ab
        + w_vv_ab
        - np.einsum("ijak,kb->ijab", w_vo_ab, t1)
        - np.einsum("ijkb,ka->ijab", w_ov_ab, t1)
    )
    r2aa_uhf = (
        c_aa
        + w_vv_aa
        - np.einsum("ijak,kb->ijab", w_vo_aa, t1)
        + np.einsum("ijbk,ka->ijab", w_vo_aa, t1)
    )
    tau_aa = t2_aa + np.einsum("ia,jb->ijab", t1, t1) - np.einsum("ib,ja->ijab", t1, t1)
    e_uhf = float(
        0.5 * np.sum(c_aa * t2_aa)
        + np.sum(c_ab * t2)
        + 0.5 * np.sum(w_vv_aa * tau_aa)
        + np.sum(w_vv_ab * tau)
        + np.sum(r1a_uhf * t1)
        + np.sum(r1b_uhf * t1)
    )

    np.testing.assert_allclose(r1a_uhf, r1_rhf, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r1b_uhf, r1_rhf, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r2ab_uhf, r2_rhf, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        r2aa_uhf, r2_rhf - r2_rhf.transpose(0, 1, 3, 2), rtol=0.0, atol=1e-14
    )
    assert abs(e_uhf - e_rhf) < 1e-14
