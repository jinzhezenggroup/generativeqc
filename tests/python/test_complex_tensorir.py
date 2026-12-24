"""Tests for P4.2 complex TensorIR types, Hermitian symmetries, Bloch k-spaces, and real-split lowering."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    Symmetry,
    TensorSpec,
    add,
    broadcast,
    cast,
    combine_complex_outputs,
    compare,
    complex_compose,
    conjugate,
    divide,
    einsum,
    execute,
    exp,
    imag_part,
    input_tensor,
    lower_complex_to_real,
    multiply,
    real_part,
    reduce_sum,
    split_complex_feeds,
    transpose,
)
from generativeqc_compiler.tensor.cpu_emit import emit_cpu
from generativeqc_compiler.tensor.ir import concat, constant, indexed_gather


def test_complex_tensor_spec_hermitian_symmetry_and_kpoint_spaces() -> None:
    k_space = IndexSpace("kmesh", "kpoint", 4)
    q_space = IndexSpace("qmesh", "qpoint", 2)
    ao_space = IndexSpace("ao", "ao", 3)

    k_idx = Index("k", k_space)
    mu_idx = Index("mu", ao_space)
    nu_idx = Index("nu", ao_space)

    herm_sym = Symmetry((0, 2, 1), sign=1, conjugate=True)
    spec_128 = TensorSpec(
        (k_idx, mu_idx, nu_idx),
        dtype="complex128",
        symmetries=(herm_sym,),
        role="input",
    )
    assert spec_128.is_complex
    assert spec_128.real_dtype == "float64"
    assert spec_128.itemsize == 16

    spec_64 = TensorSpec((Index("q", q_space),), dtype="complex64", role="input")
    assert spec_64.is_complex
    assert spec_64.real_dtype == "float32"
    assert spec_64.itemsize == 8

    # Conjugated symmetry is rejected on real tensors.
    with pytest.raises(ValueError, match="complex dtype"):
        TensorSpec(
            (mu_idx, nu_idx),
            dtype="float64",
            symmetries=(Symmetry((1, 0), sign=1, conjugate=True),),
        )


def test_complex_bloch_fock_contraction_and_real_split_lowering_parity() -> None:
    """Bloch phase Fourier transform + Hermitian Tr[D(k)^H F(k)] executes identically directly and real-lowered."""
    rng = np.random.default_rng(42)
    nk, nr, nbf = 4, 3, 5
    k_space = IndexSpace("k", "kpoint", nk)
    r_space = IndexSpace("r", "pair", nr)
    ao_space = IndexSpace("ao", "ao", nbf)

    k = Index("k", k_space)
    r = Index("r", r_space)
    mu = Index("mu", ao_space)
    nu = Index("nu", ao_space)

    # Inputs: real lattice Fock F(R, mu, nu), real phase angle theta(k, R), Hermitian density D(k, mu, nu), k weights w(k).
    f_r = input_tensor("f_r", TensorSpec((r, mu, nu), dtype="float64", role="input"))
    theta = input_tensor("theta", TensorSpec((k, r), dtype="float64", role="input"))
    zero_kr = add(theta, theta, coefficients=(1, -1))
    d_k = input_tensor(
        "d_k",
        TensorSpec(
            (k, mu, nu),
            dtype="complex128",
            symmetries=(Symmetry((0, 2, 1), sign=1, conjugate=True),),
            role="input",
        ),
    )
    w_k = input_tensor("w_k", TensorSpec((k,), dtype="float64", role="input"))

    # Bloch phase exp(i * theta(k, R)) via complex_compose + exp.
    phase_kr = exp(complex_compose(zero_kr, theta))
    f_r_c = cast(f_r, "complex128")
    f_k = einsum("kr,rmn->kmn", phase_kr, f_r_c)
    # Hermitian Fock symmetrization: 0.5 * (F_k + F_k^H).
    f_k_herm = add(
        f_k,
        conjugate(transpose(f_k, (0, 2, 1))),
        coefficients=("1/2", "1/2"),
    )
    # Per-k trace Tr[D(k)^H F(k)] = sum_{mu, nu} conj(D_{mu,nu}) * F_{mu,nu}.
    tr_k = einsum("kmn,kmn->k", conjugate(d_k), f_k_herm)
    energy = reduce_sum(multiply(w_k, real_part(tr_k)), (0,))
    imag_res = reduce_sum(imag_part(tr_k), (0,))

    prog = Program({"f_k": f_k_herm, "energy": energy, "imag_res": imag_res})

    # Verify JSON payload round-trip preserves complex dtype, kpoint space, and Hermitian symmetry.
    reloaded = Program.from_payload(prog.to_payload())
    assert reloaded.logical_hash == prog.logical_hash

    # Build Hermitian random density D(k) and lattice matrices F(R).
    raw_d = rng.standard_normal((nk, nbf, nbf)) + 1j * rng.standard_normal(
        (nk, nbf, nbf)
    )
    d_herm = 0.5 * (raw_d + np.conj(np.swapaxes(raw_d, 1, 2)))
    feeds = {
        "f_r": rng.standard_normal((nr, nbf, nbf)),
        "theta": rng.uniform(-np.pi, np.pi, size=(nk, nr)),
        "d_k": d_herm,
        "w_k": np.full((nk,), 1.0 / nk, dtype=np.float64),
    }

    # 1. Direct complex interpreter execution.
    direct = execute(prog, feeds)
    assert direct.outputs["f_k"].dtype == np.complex128
    assert direct.outputs["energy"].dtype == np.float64
    assert abs(float(direct.outputs["imag_res"])) < 1.0e-12

    # Independent NumPy reference check.
    ref_phase = np.exp(1j * feeds["theta"])
    ref_fk = np.einsum("kr,rmn->kmn", ref_phase, feeds["f_r"])
    ref_fk = 0.5 * (ref_fk + np.conj(np.swapaxes(ref_fk, 1, 2)))
    ref_e = float(
        np.sum(feeds["w_k"] * np.real(np.einsum("kmn,kmn->k", np.conj(d_herm), ref_fk)))
    )
    np.testing.assert_allclose(direct.outputs["f_k"], ref_fk, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(direct.outputs["energy"], ref_e, atol=1e-13, rtol=1e-13)

    # 2. Lower complex TensorIR -> real TensorIR and execute through real interpreter.
    real_prog = lower_complex_to_real(prog)
    assert all(not node.spec.is_complex for node in real_prog.live_nodes)
    real_res = execute(real_prog, split_complex_feeds(prog, feeds))
    recombined = combine_complex_outputs(prog, real_res.outputs)
    np.testing.assert_allclose(
        recombined["f_k"], direct.outputs["f_k"], atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(
        recombined["energy"], direct.outputs["energy"], atol=1e-13, rtol=1e-13
    )

    # 3. Non-Hermitian feed for Hermitian-declared input fails closed.
    bad_feeds = dict(feeds, d_k=raw_d)
    with pytest.raises(ValueError, match="declared symmetry"):
        execute(prog, bad_feeds)


def test_complex_elementwise_lowering_to_native_cpu_code_and_fail_closed_guards() -> (
    None
):
    k = Index("k", IndexSpace("k", "kpoint", 3))
    a = input_tensor("a", TensorSpec((k,), dtype="complex128", role="input"))
    b = input_tensor("b", TensorSpec((k,), dtype="complex128", role="input"))
    q = divide(multiply(a, conjugate(b)), b)
    s = reduce_sum(real_part(q), (0,))
    prog = Program({"s": s, "q": q})

    lowered = lower_complex_to_real(prog)
    cpp_src = emit_cpu(lowered, function_name="eval_complex_elem")
    assert "inline void eval_complex_elem(" in cpp_src

    feeds = {
        "a": np.array([1.0 + 2.0j, -0.5 + 1.5j, 3.0 - 0.25j], dtype=np.complex128),
        "b": np.array([2.0 - 1.0j, 1.0 + 0.5j, -0.5 + 2.0j], dtype=np.complex128),
    }
    direct = execute(prog, feeds)
    recombined = combine_complex_outputs(
        prog, execute(lowered, split_complex_feeds(prog, feeds)).outputs
    )
    np.testing.assert_allclose(recombined["q"], direct.outputs["q"], atol=1e-13)
    np.testing.assert_allclose(recombined["s"], direct.outputs["s"], atol=1e-13)

    # Fail-closed guards: complex->real cast and ordering comparisons are rejected.
    with pytest.raises(ValueError, match="real_part"):
        cast(a, "float64")
    with pytest.raises(ValueError, match="real float"):
        compare("less", a, b)
    # Broadcast on complex tensors works and preserves real-split lowering parity.
    m = Index("m", IndexSpace("m", "ao", 2))
    bcast = broadcast(a, (k, m), (0,))
    bp = Program({"bcast": bcast})
    br_direct = execute(bp, {"a": feeds["a"]}).outputs["bcast"]
    br_real = combine_complex_outputs(
        bp,
        execute(
            lower_complex_to_real(bp), split_complex_feeds(bp, {"a": feeds["a"]})
        ).outputs,
    )["bcast"]
    np.testing.assert_allclose(br_real, br_direct, atol=1e-14)


def test_complex_constant_indexed_gather_and_concat_lowering() -> None:
    g = Index("g", IndexSpace("_array_extent_3", "matrix", 3))
    g_sub = Index("g_sub", IndexSpace("_array_extent_2", "matrix", 2))
    g_cat = Index("g_cat", IndexSpace("_array_extent_5", "matrix", 5))
    a = input_tensor("a", TensorSpec((g,), dtype="complex128", role="input"))
    c = constant(
        (1, 2, 3),
        TensorSpec((g,), dtype="complex128", role="constant"),
    )
    shifted = add(a, c)
    gathered = indexed_gather(shifted, 0, (2, 0), g_sub)
    joined = concat((shifted, gathered), 0, g_cat)
    prog = Program({"joined": joined})

    feeds = {"a": np.array([1.0 + 0.5j, -2.0 + 1.5j, 0.25 - 3.0j], dtype=np.complex128)}
    direct = execute(prog, feeds).outputs["joined"]
    lowered = lower_complex_to_real(prog)
    recombined = combine_complex_outputs(
        prog, execute(lowered, split_complex_feeds(prog, feeds)).outputs
    )["joined"]
    np.testing.assert_allclose(recombined, direct, atol=1e-14)


def test_complex_lowering_overflow_safe_division_exp_and_differentiability() -> None:
    """Verify overflow-safe complex division/exp, mixed differentiability, and guardrails."""
    from generativeqc_compiler.tensor.optimize import optimize
    from generativeqc_compiler.tensor.packing import PackedLayout

    k = Index("k", IndexSpace("k", "kpoint", 2))
    # 1. Mixed differentiability: differentiable real part + non-differentiable imag part.
    r_in = input_tensor(
        "r", TensorSpec((k,), dtype="float64", role="input", differentiable=True)
    )
    i_in = input_tensor(
        "i", TensorSpec((k,), dtype="float64", role="input", differentiable=False)
    )
    z = complex_compose(r_in, i_in)
    c_const = constant((1, 2), TensorSpec((k,), dtype="complex128", role="constant"))
    imag_doubled = add(imag_part(z), imag_part(z))
    prod_z = einsum("k,k->k", z, c_const)
    mixed_prog = Program({"imag_doubled": imag_doubled, "prod_z": prod_z})
    lowered_mixed = lower_complex_to_real(mixed_prog)
    mixed_feeds = {
        "r": np.array([1.5, -2.0], dtype=np.float64),
        "i": np.array([0.25, 3.0], dtype=np.float64),
    }
    direct_m = execute(mixed_prog, mixed_feeds).outputs
    recomb_m = combine_complex_outputs(
        mixed_prog,
        execute(lowered_mixed, split_complex_feeds(mixed_prog, mixed_feeds)).outputs,
    )
    np.testing.assert_allclose(
        recomb_m["imag_doubled"], direct_m["imag_doubled"], atol=1e-14
    )
    np.testing.assert_allclose(recomb_m["prod_z"], direct_m["prod_z"], atol=1e-14)

    # 2. Overflow/underflow-safe complex division in both complex128 and complex64,
    #    including near-limit numerators divided by |b| < 1 and |b| > dtype max.
    for dt, huge, tiny, near_lim, b_over in (
        ("complex128", 1.0e200, 1.0e-200, 1.79e308, 1.5e308),
        ("complex64", 1.0e30, 1.0e-30, 3.4e38, 3.0e38),
    ):
        a = input_tensor("a", TensorSpec((k,), dtype=dt, role="input"))
        b = input_tensor("b", TensorSpec((k,), dtype=dt, role="input"))
        div_prog = Program({"q": divide(a, b)})
        div_low = lower_complex_to_real(div_prog)
        vals = np.array([huge + 0j, tiny + 0j], dtype=dt)
        res = combine_complex_outputs(
            div_prog,
            execute(
                div_low, split_complex_feeds(div_prog, {"a": vals, "b": vals})
            ).outputs,
        )["q"]
        np.testing.assert_allclose(
            res, np.array([1.0 + 0j, 1.0 + 0j], dtype=dt), rtol=1e-6
        )
        a_lim = np.array([near_lim + 0j, -near_lim + 0j], dtype=dt)
        b_small = np.array([0.6 + 0.6j, 0.6 - 0.6j], dtype=dt)
        res_lim = combine_complex_outputs(
            div_prog,
            execute(
                div_low, split_complex_feeds(div_prog, {"a": a_lim, "b": b_small})
            ).outputs,
        )["q"]
        assert np.all(np.isfinite(res_lim))
        np.testing.assert_allclose(
            res_lim.real, (a_lim / b_small).real, rtol=1e-5, atol=0.0
        )
        np.testing.assert_allclose(
            res_lim.imag, (a_lim / b_small).imag, rtol=1e-5, atol=0.0
        )
        a_unit = np.array([1.0 + 0j, b_over + 1j * b_over], dtype=dt)
        b_big = np.array([b_over + 1j * b_over, b_over + 1j * b_over], dtype=dt)
        res_big = combine_complex_outputs(
            div_prog,
            execute(
                div_low, split_complex_feeds(div_prog, {"a": a_unit, "b": b_big})
            ).outputs,
        )["q"]
        assert np.all(np.isfinite(res_big))
        exp_small = 0.5 / b_over
        np.testing.assert_allclose(
            res_big.real,
            np.array([exp_small, 1.0], dtype=res_big.real.dtype),
            rtol=1e-5,
            atol=0.0,
        )
        np.testing.assert_allclose(
            res_big.imag,
            np.array([-exp_small, 0.0], dtype=res_big.imag.dtype),
            rtol=1e-5,
            atol=1e-6,
        )
        # Smallest positive subnormal divided by 1 and i stays exact.
        sub_val = np.nextafter(
            res_big.real.dtype.type(0.0), res_big.real.dtype.type(1.0)
        )
        a_sub = np.array([sub_val + 0j, sub_val + 0j], dtype=dt)
        b_one = np.array([1.0 + 0j, 1.0j], dtype=dt)
        res_sub = combine_complex_outputs(
            div_prog,
            execute(
                div_low, split_complex_feeds(div_prog, {"a": a_sub, "b": b_one})
            ).outputs,
        )["q"]
        np.testing.assert_array_equal(res_sub.real, (a_sub / b_one).real)
        np.testing.assert_array_equal(res_sub.imag, (a_sub / b_one).imag)

    # 3. Overflow-safe complex exp near real-exp overflow boundary (710 + i*pi/4).
    z_in = input_tensor("z", TensorSpec((k,), dtype="complex128", role="input"))
    exp_prog = Program({"e": exp(z_in)})
    z_val = np.array([710.0 + 1j * (np.pi / 4.0), -1.0 + 2.0j], dtype=np.complex128)
    exp_low = lower_complex_to_real(exp_prog)
    exp_res = combine_complex_outputs(
        exp_prog, execute(exp_low, split_complex_feeds(exp_prog, {"z": z_val})).outputs
    )["e"]
    np.testing.assert_allclose(exp_res, np.exp(z_val), rtol=1e-12, atol=1e-12)

    # 4. Bounded complex einsum operand expansion guard.
    s = Index("s", IndexSpace("s", "kpoint", 1))
    xs = [
        input_tensor(f"x{idx}", TensorSpec((s,), dtype="complex128", role="input"))
        for idx in range(12)
    ]
    big_ein = einsum(",".join(["s"] * 12) + "->s", *xs)
    with pytest.raises(ValueError, match="at most"):
        lower_complex_to_real(Program({"out": big_ein}))

    # 5. Name collision checks on both inputs and outputs.
    c_in = input_tensor("y", TensorSpec((k,), dtype="complex128", role="input"))
    r_col = input_tensor("y__re", TensorSpec((k,), dtype="float64", role="input"))
    with pytest.raises(ValueError, match="input name collision"):
        lower_complex_to_real(Program({"a": c_in, "b": r_col}))
    with pytest.raises(ValueError, match="output name collision"):
        lower_complex_to_real(Program({"y": c_in, "y__re": real_part(c_in)}))

    # 6. precision_execution provenance: preserved on real-only, rejected on complex.
    p_real = Program(
        {"r": r_in}, provenance={"precision_execution": {"policy": "fp64"}}
    )
    assert lower_complex_to_real(p_real).provenance == p_real.provenance
    p_cplx = Program({"z": z}, provenance={"precision_execution": {"policy": "fp64"}})
    with pytest.raises(ValueError, match="precision_execution"):
        lower_complex_to_real(p_cplx)

    # 7. Optimizer must NOT replace transpose(H) with H for Hermitian (conjugating) symmetry.
    ao = IndexSpace("ao", "ao", 2)
    h_spec = TensorSpec(
        (Index("p", ao), Index("q", ao)),
        dtype="complex128",
        symmetries=(Symmetry((1, 0), 1, conjugate=True),),
        role="input",
    )
    h_in = input_tensor("h", h_spec)
    h_prog = Program({"ht": transpose(h_in, (1, 0))})
    opt_prog = optimize(h_prog, allow_algebraic_contraction_rewrites=True)
    h_mat = np.array([[1.0 + 0j, 1.0j], [-1.0j, 2.0 + 0j]], dtype=np.complex128)
    np.testing.assert_allclose(execute(opt_prog, {"h": h_mat}).outputs["ht"], h_mat.T)

    # 8. PackedLayout fails closed on conjugated (Hermitian) symmetries and complex dtypes.
    with pytest.raises(ValueError, match="conjugated"):
        PackedLayout(h_spec)
    with pytest.raises(ValueError, match="complex dtypes"):
        PackedLayout(TensorSpec((k,), dtype="complex128", role="input"))

    # 9. Repeated logical inputs and non-differentiable real ops (runtime_indexed_max).
    from generativeqc_compiler.tensor.ir import runtime_indexed_max

    x1 = input_tensor("dup", TensorSpec((k,), dtype="complex128", role="input"))
    x2 = input_tensor("dup", TensorSpec((k,), dtype="complex128", role="input"))
    dup_prog = Program({"sum": add(x1, x2)})
    dup_feed = {"dup": np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)}
    dup_res = combine_complex_outputs(
        dup_prog,
        execute(
            lower_complex_to_real(dup_prog), split_complex_feeds(dup_prog, dup_feed)
        ).outputs,
    )["sum"]
    np.testing.assert_allclose(dup_res, 2.0 * dup_feed["dup"], atol=1e-14)

    g = Index("g", IndexSpace("_array_extent_2", "matrix", 2))
    out_idx = Index("o", IndexSpace("_array_extent_2", "matrix", 2))
    idx_in = input_tensor(
        "idx", TensorSpec((g,), dtype="int64", role="input", differentiable=False)
    )
    init_in = input_tensor(
        "init",
        TensorSpec((out_idx,), dtype="float64", role="input", differentiable=True),
    )
    z_g = input_tensor(
        "zg", TensorSpec((g,), dtype="complex128", role="input", differentiable=True)
    )
    rmax_prog = Program(
        {"m": runtime_indexed_max(init_in, real_part(z_g), [(0, idx_in)])}
    )
    rmax_lowered = lower_complex_to_real(rmax_prog)
    assert rmax_lowered.outputs["m"].spec.differentiable is False

    # 10. Complex division edge cases: subnormal numerators, negative real axis cancellation,
    #     and scientific orbital representations (spin_orbital, restricted_spatial).
    a_c128 = input_tensor("a", TensorSpec((k,), dtype="complex128", role="input"))
    b_c128 = input_tensor("b", TensorSpec((k,), dtype="complex128", role="input"))
    edge_div_prog = Program({"q": divide(a_c128, b_c128)})
    edge_div_low = lower_complex_to_real(edge_div_prog)
    a_edge = np.array([5.0e-324 + 0.0j, 1.0e20 + 0.0j], dtype=np.complex128)
    b_edge = np.array([1.0e-200 + 1.0e-200j, -1.0 + 1.0e-20j], dtype=np.complex128)
    edge_res = combine_complex_outputs(
        edge_div_prog,
        execute(
            edge_div_low,
            split_complex_feeds(edge_div_prog, {"a": a_edge, "b": b_edge}),
        ).outputs,
    )["q"]
    edge_ref = a_edge / b_edge
    np.testing.assert_allclose(edge_res.real, edge_ref.real, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(edge_res.imag, edge_ref.imag, rtol=1e-13, atol=0.0)

    for rep in ("spin_orbital", "restricted_spatial"):
        p_idx = Index("p", IndexSpace("p", "ao", 2))
        a_rep = input_tensor(
            "a",
            TensorSpec((p_idx,), dtype="complex128", representation=rep, role="input"),
        )
        b_rep = input_tensor(
            "b",
            TensorSpec((p_idx,), dtype="complex128", representation=rep, role="input"),
        )
        rep_prog = Program({"q": divide(a_rep, b_rep)})
        rep_low = lower_complex_to_real(rep_prog)
        av = np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)
        bv = np.array([2.0 - 1.0j, 0.5 + 1.5j], dtype=np.complex128)
        rep_res = combine_complex_outputs(
            rep_prog,
            execute(rep_low, split_complex_feeds(rep_prog, {"a": av, "b": bv})).outputs,
        )["q"]
        np.testing.assert_allclose(rep_res, av / bv, rtol=1e-13, atol=1e-13)

    # 11. split_complex_feeds rejects complex dtype mismatches and non-finite feeds fail-closed.
    a_c64 = input_tensor("a", TensorSpec((k,), dtype="complex64", role="input"))
    with pytest.raises(ValueError, match="expects dtype complex64"):
        split_complex_feeds(
            Program({"a": a_c64}),
            {"a": np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex128)},
        )
    with pytest.raises(ValueError, match="expects dtype complex128"):
        split_complex_feeds(
            Program({"a": a_c128}),
            {"a": np.array([1.0, 2.0], dtype=np.float64)},
        )
    re_only_prog = Program({"re": real_part(a_c128)})
    with pytest.raises(ValueError, match="non-finite"):
        split_complex_feeds(
            re_only_prog,
            {"a": np.array([1.0 + 1j * np.nan, 2.0 + 0.0j], dtype=np.complex128)},
        )
    with pytest.raises(ValueError, match="non-finite"):
        split_complex_feeds(
            re_only_prog,
            {"a": np.array([1.0 + 1j * np.inf, 2.0 + 0.0j], dtype=np.complex128)},
        )


def test_complex_tensorir_real_ad_fails_closed_and_lowered_ad_works() -> None:
    """Real AD entry points must fail closed on unlowered complex TensorIR programs."""
    from fractions import Fraction

    from generativeqc_compiler.tensor.ad_program import linearize, transpose_program
    from generativeqc_compiler.tensor.autodiff import dot_test, jvp, vjp
    from generativeqc_compiler.tensor.ir import cast, multiply
    from generativeqc_compiler.tensor.optimize import _is_representable_fraction

    k = Index("k", IndexSpace("k", "kpoint", 2))
    r_f64 = input_tensor(
        "r", TensorSpec((k,), dtype="float64", role="input", differentiable=True)
    )
    a_c128 = input_tensor(
        "a", TensorSpec((k,), dtype="complex128", role="input", differentiable=True)
    )
    b_c128 = input_tensor(
        "b", TensorSpec((k,), dtype="complex128", role="input", differentiable=True)
    )

    cast_prog = Program({"z": cast(r_f64, "complex128")})
    mul_prog = Program({"m": multiply(a_c128, b_c128)})

    r_val = np.array([1.0, -2.0], dtype=np.float64)
    dr_val = np.array([0.5, 0.25], dtype=np.float64)
    dz_val = np.array([1.0 + 2.0j, -0.5 + 1.5j], dtype=np.complex128)
    a_val = np.array([1.0 + 0.5j, -0.5 + 1.0j], dtype=np.complex128)
    b_val = np.array([2.0 - 1.0j, 0.25 + 0.75j], dtype=np.complex128)
    da_val = np.array([0.1 - 0.2j, 0.3 + 0.4j], dtype=np.complex128)

    for prog, feeds, tangents, cotangents in (
        (cast_prog, {"r": r_val}, {"r": dr_val}, {"z": dz_val}),
        (mul_prog, {"a": a_val, "b": b_val}, {"a": da_val}, {"m": dz_val}),
    ):
        with pytest.raises(ValueError, match="lower_complex_to_real"):
            jvp(prog, feeds, tangents)
        with pytest.raises(ValueError, match="lower_complex_to_real"):
            vjp(prog, feeds, cotangents)
        with pytest.raises(ValueError, match="lower_complex_to_real"):
            dot_test(prog, feeds, tangents, cotangents)
        with pytest.raises(ValueError, match="lower_complex_to_real"):
            linearize(prog, tuple(tangents))
        with pytest.raises(ValueError, match="lower_complex_to_real"):
            transpose_program(prog, tuple(cotangents))

    # Lowering to real pairs makes all real AD entry points succeed cleanly.
    mul_lowered = lower_complex_to_real(mul_prog)
    low_feeds = split_complex_feeds(mul_prog, {"a": a_val, "b": b_val})
    low_tangents = {"a__re": da_val.real, "a__im": da_val.imag}
    low_cotangents = {"m__re": dz_val.real, "m__im": dz_val.imag}
    assert dot_test(mul_lowered, low_feeds, low_tangents, low_cotangents).passed
    assert (
        linearize(mul_lowered, tuple(low_tangents)).primal_logical_hash
        == mul_lowered.logical_hash
    )
    assert (
        transpose_program(mul_lowered, tuple(low_cotangents)).primal_logical_hash
        == mul_lowered.logical_hash
    )

    # complex64 rational lifting uses single-precision range checks like float32.
    assert not _is_representable_fraction(Fraction(10**40), "complex64")
    assert _is_representable_fraction(Fraction(1, 4), "complex64")
