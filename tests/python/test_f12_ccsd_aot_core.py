"""Compiler-level oracle, VJP FD, and AOT emission tests for #3588 DF-CCSD & F12b kernels."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from generativeqc_compiler.cc.df_lambda import (
    RETAINED_PARAMETERS,
    emit_df_rccsd_core_aot_cpu,
    emit_df_rccsd_core_aot_cuda,
    retained_response_programs,
)
from generativeqc_compiler.cc.doubles import build_ccsd_program
from generativeqc_compiler.cc.uccsd_df_core import (
    build_df_uccsd_core_program,
    build_df_uccsd_ovvv_tile_program,
    emit_df_uccsd_core_aot_cpu,
    emit_df_uccsd_core_aot_cuda,
)
from generativeqc_compiler.cc.uccsd_equations import (
    build_program as build_full_uccsd_program,
)
from generativeqc_compiler.cc.uccsd_f12_residual import (
    emit_uccsd_f12_ab_aot_cpu,
    emit_uccsd_f12_ab_aot_cuda,
    emit_uccsd_f12_ss_aot_cpu,
    emit_uccsd_f12_ss_aot_cuda,
    uccsd_f12_opp_spin_energy,
    uccsd_f12_opp_spin_residual,
    uccsd_f12_same_spin_energy,
    uccsd_f12_same_spin_residual,
)
from generativeqc_compiler.tensor import execute, transpose_program


def _asym4_oovv(arr: np.ndarray) -> np.ndarray:
    a = 0.5 * (arr - arr.transpose(1, 0, 2, 3))
    return 0.5 * (a - a.transpose(0, 1, 3, 2))


def _asym4_oo(arr: np.ndarray) -> np.ndarray:
    return 0.5 * (arr - arr.transpose(1, 0, 2, 3))


def _asym4_vv(arr: np.ndarray) -> np.ndarray:
    return 0.5 * (arr - arr.transpose(0, 1, 3, 2))


def test_df_uccsd_core_matches_full_uccsd_oracle_and_fd_vjp() -> None:
    """Verify O(O^2 V^2)-bounded DF-UCCSD core + ovvv tile match full oracle and pass FD VJP."""
    oa, ob, va, vb, naux = 2, 3, 5, 4, 6
    rng = np.random.default_rng(3588)

    t1a = rng.normal(size=(oa, va)) * 0.1
    t1b = rng.normal(size=(ob, vb)) * 0.1
    t2aa = _asym4_oovv(rng.normal(size=(oa, oa, va, va)) * 0.1)
    t2bb = _asym4_oovv(rng.normal(size=(ob, ob, vb, vb)) * 0.1)
    t2ab = rng.normal(size=(oa, ob, va, vb)) * 0.1

    def sym2(x: np.ndarray) -> np.ndarray:
        return 0.5 * (x + x.T)

    # DF factors for auxiliary-tiled ovvv terms (zero O(OV^3) allocation).
    ba_ov = rng.normal(size=(naux, oa, va))
    bb_ov = rng.normal(size=(naux, ob, vb))
    ba_vv = rng.normal(size=(naux, va, va))
    ba_vv = 0.5 * (ba_vv + ba_vv.transpose(0, 2, 1))
    bb_vv = rng.normal(size=(naux, vb, vb))
    bb_vv = 0.5 * (bb_vv + bb_vv.transpose(0, 2, 1))

    govvv_aa = _asym4_vv(2.0 * np.einsum("Pme,Pbf->mbef", ba_ov, ba_vv))
    govvv_bb = _asym4_vv(2.0 * np.einsum("Pme,Pbf->mbef", bb_ov, bb_vv))
    govvv_ab = np.einsum("Pme,Pbf->mbef", ba_ov, bb_vv)
    govvv_ba = np.einsum("Pme,Pbf->mbef", bb_ov, ba_vv)

    # Canonical spin-blocks consumed by build_df_uccsd_core_program (ZERO govvv).
    canonical = {
        "t1a": t1a,
        "t1b": t1b,
        "t2aa": t2aa,
        "t2bb": t2bb,
        "t2ab": t2ab,
        "foo_a": sym2(rng.normal(size=(oa, oa))),
        "fov_a": rng.normal(size=(oa, va)),
        "fvv_a": sym2(rng.normal(size=(va, va))),
        "foo_b": sym2(rng.normal(size=(ob, ob))),
        "fov_b": rng.normal(size=(ob, vb)),
        "fvv_b": sym2(rng.normal(size=(vb, vb))),
        "goooo_aa": _asym4_oovv(rng.normal(size=(oa, oa, oa, oa))),
        "goooo_bb": _asym4_oovv(rng.normal(size=(ob, ob, ob, ob))),
        "goooo_ab": rng.normal(size=(oa, ob, oa, ob)),
        "gooov_aa": _asym4_oo(rng.normal(size=(oa, oa, oa, va))),
        "gooov_bb": _asym4_oo(rng.normal(size=(ob, ob, ob, vb))),
        "gooov_ab": rng.normal(size=(oa, ob, oa, vb)),
        "gooov_ba": rng.normal(size=(ob, oa, ob, va)),
        "goovv_aa": _asym4_oovv(rng.normal(size=(oa, oa, va, va))),
        "goovv_bb": _asym4_oovv(rng.normal(size=(ob, ob, vb, vb))),
        "goovv_ab": rng.normal(size=(oa, ob, va, vb)),
        "govov_aa": rng.normal(size=(oa, va, oa, va)),
        "govov_bb": rng.normal(size=(ob, vb, ob, vb)),
        "govov_ab": rng.normal(size=(oa, vb, oa, vb)),
        "govov_ba": rng.normal(size=(ob, va, ob, va)),
    }

    df_prog = build_df_uccsd_core_program(oa, ob, va, vb)
    # Audit memory-bounded invariant: no 3-virtual or 4-virtual node anywhere in DF-UCCSD core.
    for node in df_prog.live_nodes:
        vir_axes = sum(idx.space.kind == "virtual" for idx in node.spec.indices)
        assert vir_axes <= 2, f"unexpected {vir_axes}-virtual node in DF-UCCSD core"

    df_out = execute(df_prog, canonical).outputs

    # Accumulate DF-factorized ovvv terms across two auxiliary tiles.
    tile_sum = {
        k: np.zeros_like(df_out[k]) for k in ("r1a", "r1b", "r2aa", "r2ab", "r2bb")
    }
    for s, e in ((0, 2), (2, naux)):
        ovvv_prog = build_df_uccsd_ovvv_tile_program(oa, ob, va, vb, e - s)
        for node in ovvv_prog.live_nodes:
            vir_axes = sum(idx.space.kind == "virtual" for idx in node.spec.indices)
            assert vir_axes <= 2, f"unexpected {vir_axes}-virtual node in ovvv tile"
        tout = execute(
            ovvv_prog,
            {
                "t1a": t1a,
                "t1b": t1b,
                "t2aa": t2aa,
                "t2ab": t2ab,
                "t2bb": t2bb,
                "ba_ov": ba_ov[s:e],
                "ba_vv": ba_vv[s:e],
                "bb_ov": bb_ov[s:e],
                "bb_vv": bb_vv[s:e],
            },
        ).outputs
        for k in tile_sum:
            tile_sum[k] += tout[k]

    # Build full uccsd_equations oracle inputs with gvvvv = 0.
    full_prog = build_full_uccsd_program(oa, ob, va, vb)
    full_inputs = {
        "t1a": t1a,
        "t1b": t1b,
        "t2aa": t2aa,
        "t2bb": t2bb,
        "t2ab": t2ab,
        "foo_aa": canonical["foo_a"],
        "fov_aa": canonical["fov_a"],
        "fvv_aa": canonical["fvv_a"],
        "foo_bb": canonical["foo_b"],
        "fov_bb": canonical["fov_b"],
        "fvv_bb": canonical["fvv_b"],
        "goooo_aaaa": canonical["goooo_aa"],
        "goooo_bbbb": canonical["goooo_bb"],
        "goooo_abab": canonical["goooo_ab"],
        "goooo_abba": -canonical["goooo_ab"].transpose(0, 1, 3, 2),
        "goooo_baab": -canonical["goooo_ab"].transpose(1, 0, 2, 3),
        "goooo_baba": canonical["goooo_ab"].transpose(1, 0, 3, 2),
        "gooov_aaaa": canonical["gooov_aa"],
        "gooov_bbbb": canonical["gooov_bb"],
        "gooov_abab": canonical["gooov_ab"],
        "gooov_baab": -canonical["gooov_ab"].transpose(1, 0, 2, 3),
        "gooov_baba": canonical["gooov_ba"],
        "gooov_abba": -canonical["gooov_ba"].transpose(1, 0, 2, 3),
        "goovv_aaaa": canonical["goovv_aa"],
        "goovv_bbbb": canonical["goovv_bb"],
        "goovv_abab": canonical["goovv_ab"],
        "goovv_abba": -canonical["goovv_ab"].transpose(0, 1, 3, 2),
        "goovv_baab": -canonical["goovv_ab"].transpose(1, 0, 2, 3),
        "goovv_baba": canonical["goovv_ab"].transpose(1, 0, 3, 2),
        "govov_aaaa": canonical["govov_aa"],
        "govov_bbbb": canonical["govov_bb"],
        "govov_abab": canonical["govov_ab"],
        "govov_baba": canonical["govov_ba"],
        "govov_abba": -canonical["goovv_ab"].transpose(0, 3, 1, 2),
        "govov_baab": -canonical["goovv_ab"].transpose(1, 2, 0, 3),
        "govvv_aaaa": govvv_aa,
        "govvv_bbbb": govvv_bb,
        "govvv_abab": govvv_ab,
        "govvv_abba": -govvv_ab.transpose(0, 1, 3, 2),
        "govvv_baba": govvv_ba,
        "govvv_baab": -govvv_ba.transpose(0, 1, 3, 2),
        "gvvvv_aaaa": np.zeros((va, va, va, va)),
        "gvvvv_bbbb": np.zeros((vb, vb, vb, vb)),
        "gvvvv_abab": np.zeros((va, vb, va, vb)),
        "gvvvv_abba": np.zeros((va, vb, vb, va)),
        "gvvvv_baab": np.zeros((vb, va, va, vb)),
        "gvvvv_baba": np.zeros((vb, va, vb, va)),
    }
    full_out = execute(full_prog, full_inputs).outputs
    assert (
        abs(float(df_out["correlation_energy"] - full_out["correlation_energy"]))
        < 1.0e-14
    )
    for key in ("r1a", "r1b", "r2aa", "r2bb", "r2ab"):
        max_err = float(np.max(np.abs((df_out[key] + tile_sum[key]) - full_out[key])))
        assert max_err < 1.0e-13, (
            f"DF-UCCSD core + ovvv tile mismatch vs full oracle on {key}: {max_err}"
        )

    # Verify transpose_program VJP (amplitudes + parameters) against central FD.
    cot = {
        "bar_correlation_energy": np.array(1.0),
        "bar_r1a": rng.normal(size=(oa, va)),
        "bar_r1b": rng.normal(size=(ob, vb)),
        "bar_r2aa": _asym4_oovv(rng.normal(size=(oa, oa, va, va))),
        "bar_r2bb": _asym4_oovv(rng.normal(size=(ob, ob, vb, vb))),
        "bar_r2ab": rng.normal(size=(oa, ob, va, vb)),
    }
    vjp = transpose_program(df_prog, tuple(df_prog.outputs)).program
    vjp_in = {
        k: ({**canonical, **cot}[k])
        for k in (n.attrs["name"] for n in vjp.live_nodes if n.op == "input")
    }
    vjp_out = execute(vjp, vjp_in).outputs

    def scalar_loss(inp: dict[str, np.ndarray]) -> float:
        out = execute(df_prog, inp).outputs
        return float(
            out["correlation_energy"]
            + np.sum(cot["bar_r1a"] * out["r1a"])
            + np.sum(cot["bar_r1b"] * out["r1b"])
            + np.sum(cot["bar_r2aa"] * out["r2aa"])
            + np.sum(cot["bar_r2bb"] * out["r2bb"])
            + np.sum(cot["bar_r2ab"] * out["r2ab"])
        )

    eps = 1.0e-6
    for name in ("t1a", "t2aa", "t2ab", "fov_a", "goovv_aa", "govov_ab"):
        d = rng.normal(size=canonical[name].shape)
        if name in ("t2aa", "goovv_aa"):
            d = _asym4_oovv(d)
        p_in = dict(canonical, **{name: canonical[name] + eps * d})
        m_in = dict(canonical, **{name: canonical[name] - eps * d})
        fd = (scalar_loss(p_in) - scalar_loss(m_in)) / (2.0 * eps)
        ana = float(np.sum(vjp_out["bar_" + name] * d))
        assert abs(fd - ana) < 1.0e-8 * (1.0 + abs(fd)), (
            f"FD mismatch on {name}: {fd} vs {ana}"
        )

    # Also verify ovvv tile VJP (amplitudes + DF factors) against central FD.
    ovvv_prog = build_df_uccsd_ovvv_tile_program(oa, ob, va, vb, naux)
    ovvv_vjp = transpose_program(ovvv_prog, tuple(ovvv_prog.outputs)).program
    ovvv_in = {
        "t1a": t1a,
        "t1b": t1b,
        "t2aa": t2aa,
        "t2ab": t2ab,
        "t2bb": t2bb,
        "ba_ov": ba_ov,
        "ba_vv": ba_vv,
        "bb_ov": bb_ov,
        "bb_vv": bb_vv,
    }
    ovvv_vjp_out = execute(
        ovvv_vjp,
        {
            k: {**ovvv_in, **cot}[k]
            for k in (n.attrs["name"] for n in ovvv_vjp.live_nodes if n.op == "input")
        },
    ).outputs

    def ovvv_loss(inp: dict[str, np.ndarray]) -> float:
        out = execute(ovvv_prog, inp).outputs
        return float(sum(np.sum(cot[f"bar_{k}"] * out[k]) for k in ovvv_prog.outputs))

    for name in ("t1a", "t2aa", "t2ab", "ba_ov", "ba_vv", "bb_ov", "bb_vv"):
        d = rng.normal(size=ovvv_in[name].shape)
        p_in = dict(ovvv_in, **{name: ovvv_in[name] + eps * d})
        m_in = dict(ovvv_in, **{name: ovvv_in[name] - eps * d})
        fd = (ovvv_loss(p_in) - ovvv_loss(m_in)) / (2.0 * eps)
        ana = float(np.sum(ovvv_vjp_out["bar_" + name] * d))
        assert abs(fd - ana) < 1.0e-8 * (1.0 + abs(fd)), (
            f"ovvv tile FD mismatch on {name}: {fd} vs {ana}"
        )


def test_uccsd_f12_residual_and_energy_vjp_fd() -> None:
    """Verify UHF same-spin and opposite-spin CCSD-F12b TensorIR VJPs via central FD."""
    rng = np.random.default_rng(35882)
    oa, ob, va, vb = 2, 3, 4, 3
    eps = 1.0e-6

    # Same-spin residual + energy
    ss_res = uccsd_f12_same_spin_residual(oa, va)
    ss_ene = uccsd_f12_same_spin_energy(oa, va)
    ss_in = {
        "t1": rng.normal(size=(oa, va)) * 0.1,
        "t2": _asym4_oovv(rng.normal(size=(oa, oa, va, va)) * 0.1),
        "c_ss": _asym4_oovv(rng.normal(size=(oa, oa, va, va))),
        "v_ss": _asym4_oovv(rng.normal(size=(oa, oa, va, va))),
        "v_vo_ss": _asym4_oo(rng.normal(size=(oa, oa, va, oa))),
    }
    for prog, out_keys in (
        (ss_res, ("r1_f12", "r2_f12")),
        (ss_ene, ("e_c", "e_v", "e_s")),
    ):
        vjp = transpose_program(prog, out_keys).program
        primal_out = execute(
            prog,
            {
                k: ss_in[k]
                for k in (n.attrs["name"] for n in prog.live_nodes if n.op == "input")
            },
        ).outputs
        bars = {f"bar_{k}": rng.normal(size=primal_out[k].shape) for k in out_keys}
        vjp_out = execute(
            vjp,
            {
                k: {**ss_in, **bars}[k]
                for k in (n.attrs["name"] for n in vjp.live_nodes if n.op == "input")
            },
        ).outputs
        for name in (n.attrs["name"] for n in prog.live_nodes if n.op == "input"):
            d = rng.normal(size=ss_in[name].shape)
            p_in = {k: (ss_in[k] + eps * d if k == name else ss_in[k]) for k in ss_in}
            m_in = {k: (ss_in[k] - eps * d if k == name else ss_in[k]) for k in ss_in}
            p_out = execute(
                prog,
                {
                    k: p_in[k]
                    for k in (
                        n.attrs["name"] for n in prog.live_nodes if n.op == "input"
                    )
                },
            ).outputs
            m_out = execute(
                prog,
                {
                    k: m_in[k]
                    for k in (
                        n.attrs["name"] for n in prog.live_nodes if n.op == "input"
                    )
                },
            ).outputs
            fd = sum(
                float(np.sum(bars[f"bar_{k}"] * (p_out[k] - m_out[k])))
                for k in out_keys
            ) / (2 * eps)
            ana = float(np.sum(vjp_out[f"bar_{name}"] * d))
            assert abs(fd - ana) < 1.0e-8 * (1.0 + abs(fd))

    # Opposite-spin residual + energy
    ab_res = uccsd_f12_opp_spin_residual(oa, ob, va, vb)
    ab_ene = uccsd_f12_opp_spin_energy(oa, ob, va, vb)
    ab_in = {
        "t1a": rng.normal(size=(oa, va)) * 0.1,
        "t1b": rng.normal(size=(ob, vb)) * 0.1,
        "t2ab": rng.normal(size=(oa, ob, va, vb)) * 0.1,
        "c_ab": rng.normal(size=(oa, ob, va, vb)),
        "v_ab": rng.normal(size=(oa, ob, va, vb)),
        "v_vo_ab": rng.normal(size=(oa, ob, va, ob)),
        "v_ov_ab": rng.normal(size=(oa, ob, oa, vb)),
    }
    for prog, out_keys in (
        (ab_res, ("r1a_f12", "r1b_f12", "r2ab_f12")),
        (ab_ene, ("e_c", "e_v", "e_s")),
    ):
        vjp = transpose_program(prog, out_keys).program
        primal_out = execute(
            prog,
            {
                k: ab_in[k]
                for k in (n.attrs["name"] for n in prog.live_nodes if n.op == "input")
            },
        ).outputs
        bars = {f"bar_{k}": rng.normal(size=primal_out[k].shape) for k in out_keys}
        vjp_out = execute(
            vjp,
            {
                k: {**ab_in, **bars}[k]
                for k in (n.attrs["name"] for n in vjp.live_nodes if n.op == "input")
            },
        ).outputs
        for name in (n.attrs["name"] for n in prog.live_nodes if n.op == "input"):
            d = rng.normal(size=ab_in[name].shape)
            p_in = {k: (ab_in[k] + eps * d if k == name else ab_in[k]) for k in ab_in}
            m_in = {k: (ab_in[k] - eps * d if k == name else ab_in[k]) for k in ab_in}
            p_out = execute(
                prog,
                {
                    k: p_in[k]
                    for k in (
                        n.attrs["name"] for n in prog.live_nodes if n.op == "input"
                    )
                },
            ).outputs
            m_out = execute(
                prog,
                {
                    k: m_in[k]
                    for k in (
                        n.attrs["name"] for n in prog.live_nodes if n.op == "input"
                    )
                },
            ).outputs
            fd = sum(
                float(np.sum(bars[f"bar_{k}"] * (p_out[k] - m_out[k])))
                for k in out_keys
            ) / (2 * eps)
            ana = float(np.sum(vjp_out[f"bar_{name}"] * d))
            assert abs(fd - ana) < 1.0e-8 * (1.0 + abs(fd))


def test_aot_emitters_and_standalone_compiler_import() -> None:
    """Verify AOT emitters produce expected symbols and run cleanly under python3 -S."""
    rcc_hdr = emit_df_rccsd_core_aot_cpu()
    assert "run_df_rccsd_core_primal_cpu" in rcc_hdr
    assert "run_df_rccsd_core_transpose_cpu" in rcc_hdr
    assert "run_df_rccsd_virtual_primal_cpu" in rcc_hdr
    assert "run_df_rccsd_virtual_amplitude_vjp_cpu" in rcc_hdr
    assert "run_df_rccsd_virtual_factor_vjp_cpu" in rcc_hdr
    assert "run_row_major_gemm(" in rcc_hdr
    assert "flat %" not in rcc_hdr
    for name in RETAINED_PARAMETERS:
        assert f"run_df_rccsd_core_parameter_{name}_cpu" in rcc_hdr

    rcc_cuda_hdr = emit_df_rccsd_core_aot_cuda()
    assert "run_df_rccsd_core_primal_cuda" in rcc_cuda_hdr
    assert "run_df_rccsd_core_transpose_cuda" in rcc_cuda_hdr
    assert "run_df_rccsd_virtual_primal_cuda" in rcc_cuda_hdr
    assert "run_df_rccsd_virtual_amplitude_vjp_cuda" in rcc_cuda_hdr
    assert "run_df_rccsd_virtual_factor_vjp_cuda" in rcc_cuda_hdr
    assert "flat %" not in rcc_cuda_hdr
    for name in RETAINED_PARAMETERS:
        assert f"run_df_rccsd_core_parameter_{name}_cuda" in rcc_cuda_hdr

    ucc_hdr = emit_df_uccsd_core_aot_cpu()
    assert "run_df_uccsd_core_primal_cpu" in ucc_hdr
    assert "run_df_uccsd_core_amp_vjp_cpu" in ucc_hdr
    assert "run_df_uccsd_core_param_vjp_cpu" in ucc_hdr
    assert "run_df_uccsd_ovvv_tile_primal_cpu" in ucc_hdr
    assert "run_df_uccsd_ovvv_tile_amp_vjp_cpu" in ucc_hdr
    assert "run_df_uccsd_ovvv_tile_factor_vjp_cpu" in ucc_hdr
    assert "flat %" not in ucc_hdr
    ucc_cuda_hdr = emit_df_uccsd_core_aot_cuda()
    assert "run_df_uccsd_core_primal_cuda" in ucc_cuda_hdr
    assert "run_df_uccsd_ovvv_tile_primal_cuda" in ucc_cuda_hdr
    assert "flat %" not in ucc_cuda_hdr

    assert "run_ucc_f12_ss_res_cpu" in emit_uccsd_f12_ss_aot_cpu()
    assert "run_ucc_f12_ss_res_cuda" in emit_uccsd_f12_ss_aot_cuda()
    assert "run_ucc_f12_ab_res_cpu" in emit_uccsd_f12_ab_aot_cpu()
    assert "run_ucc_f12_ab_res_cuda" in emit_uccsd_f12_ab_aot_cuda()

    # Verify zero O(V^4) virtual rank in DF-RCCSD core primal + retained actions.
    primal = build_ccsd_program(
        2, 3, form="shared", diagnostics=False, external_virtual_correction=True
    )
    for prog in (primal, *retained_response_programs(2, 3).values()):
        for node in prog.live_nodes:
            assert sum(idx.space.kind == "virtual" for idx in node.spec.indices) <= 2

    # Standalone compiler boundary audit under python3 -S (no site-packages/runtime).
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys; sys.path.insert(0, 'python'); "
                "from generativeqc_compiler.cc.uccsd_df_core import build_df_uccsd_core_program; "
                "from generativeqc_compiler.cc.uccsd_f12_residual import uccsd_f12_same_spin_residual; "
                "assert build_df_uccsd_core_program(2, 2, 3, 3) is not None; "
                "assert uccsd_f12_same_spin_residual(2, 3) is not None"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sharded_runtime_aot_cpu_and_cuda_emitters(tmp_path: Path) -> None:
    """Verify sharded AOT headers and implementation TUs partition every entry point cleanly."""
    import re

    from generativeqc_compiler.cc.df_lambda import (
        emit_df_rccsd_core_aot_cpu_split,
        emit_df_rccsd_core_aot_cuda_split,
    )
    from generativeqc_compiler.cc.uccsd_df_core import (
        emit_df_uccsd_core_aot_cpu_split,
        emit_df_uccsd_core_aot_cuda_split,
    )

    rcc_expected = [
        "run_df_rccsd_core_primal",
        "run_df_rccsd_core_transpose",
        "run_df_rccsd_virtual_primal",
        "run_df_rccsd_virtual_amplitude_vjp",
        "run_df_rccsd_virtual_factor_vjp",
        *(f"run_df_rccsd_core_parameter_{name}" for name in RETAINED_PARAMETERS),
    ]
    for suffix, emitter, header_name in (
        ("cpu", emit_df_rccsd_core_aot_cpu_split, "generated_df_rccsd_core_aot.hpp"),
        (
            "cuda",
            emit_df_rccsd_core_aot_cuda_split,
            "generated_df_rccsd_core_aot_cuda.cuh",
        ),
    ):
        hdr, shards = emitter(header_include=header_name, shard_count=3)
        assert len(shards) == 3
        assert "inline " not in "\n".join(
            line
            for line in hdr.splitlines()
            if f"run_df_rccsd_core_primal_{suffix}(" in line
        )
        assert "df_rccsd_core_primal_arena_elements(" in hdr
        assert "k_df_rccsd_core_primal_equation_hash" in hdr
        for shard in shards:
            assert f'#include "{header_name}"' in shard
            assert "flat %" not in shard
        for fn in rcc_expected:
            sym = f"{fn}_{suffix}("
            assert sym in hdr
            def_pat = re.compile(rf"^[A-Za-z0-9_]+\s+{re.escape(sym)}", re.MULTILINE)
            def_hits = sum(len(def_pat.findall(shard)) for shard in shards)
            assert def_hits == 1, f"{sym} defined {def_hits} times across shards"

    ucc_expected = [
        "run_df_uccsd_core_primal",
        "run_df_uccsd_core_amp_vjp",
        "run_df_uccsd_core_param_vjp",
        "run_df_uccsd_ovvv_tile_primal",
        "run_df_uccsd_ovvv_tile_amp_vjp",
        "run_df_uccsd_ovvv_tile_factor_vjp",
    ]
    for suffix, emitter, header_name, n_shards in (
        ("cpu", emit_df_uccsd_core_aot_cpu_split, "generated_df_uccsd_core_aot.hpp", 4),
        (
            "cuda",
            emit_df_uccsd_core_aot_cuda_split,
            "generated_df_uccsd_core_aot_cuda.cuh",
            5,
        ),
    ):
        hdr, shards = emitter(header_include=header_name, shard_count=n_shards)
        assert len(shards) == n_shards
        assert "inline " not in "\n".join(
            line
            for line in hdr.splitlines()
            if f"run_df_uccsd_core_primal_{suffix}(" in line
        )
        for shard in shards:
            assert f'#include "{header_name}"' in shard
            assert "flat %" not in shard
        for fn in ucc_expected:
            sym = f"{fn}_{suffix}("
            assert sym in hdr
            def_pat = re.compile(rf"^[A-Za-z0-9_]+\s+{re.escape(sym)}", re.MULTILINE)
            def_hits = sum(len(def_pat.findall(shard)) for shard in shards)
            assert def_hits == 1, f"{sym} defined {def_hits} times across shards"
        if suffix == "cuda":
            # No single shard may carry >600 __global__ kernels; if
            # df_uccsd_core_amp_vjp exceeds the split threshold, its stage0
            # helper must be defined in exactly one shard.
            stage0_present = any(
                "void _run_df_uccsd_core_amp_vjp_stage0_cuda(" in s for s in shards
            )
            if stage0_present:
                stage0_defs = sum(
                    "void _run_df_uccsd_core_amp_vjp_stage0_cuda(" in s
                    and "{"
                    in s.split("void _run_df_uccsd_core_amp_vjp_stage0_cuda(")[
                        1
                    ].splitlines()[2]
                    for s in shards
                )
                assert stage0_defs == 1
            assert max(s.count("__global__ void") for s in shards) <= 600

    # End-to-end CLI smoke check for sharded F12 AOT generation.
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = tmp_path / "f12_sharded"
    proc = subprocess.run(
        [
            sys.executable,
            "tools/generate_f12_aot.py",
            "--output-dir",
            str(out_dir),
            "--backend",
            "all",
            "--sharded",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(list(out_dir.glob("*_part*.cpp"))) == 12
    assert len(list(out_dir.glob("*_part*.cu"))) == 13
    assert (out_dir / "generated_f12_df_uccsd_core_cuda.cuh").is_file()
