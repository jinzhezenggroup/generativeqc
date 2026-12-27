"""IEEE-safe TensorIR canonicalization for the shared compiler optimizer."""

from fractions import Fraction

import numpy as np
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    constant,
    divide,
    execute,
    gather,
    input_tensor,
    multiply,
    reshape,
    rewrite,
    slice_tensor,
    transpose,
)
from generativeqc_compiler.tensor.ir import Node


def _matrix_input() -> Node:
    rows = Index("i", IndexSpace("rows", "batch", 2))
    cols = Index("j", IndexSpace("cols", "batch", 3))
    return input_tensor(
        "x", TensorSpec((rows, cols), role="parameter", differentiable=True)
    )


def test_view_canonicalization_collapses_lossless_chains_bitwise() -> None:
    x = _matrix_input()
    restored = transpose(transpose(x, (1, 0)), (1, 0))
    flat = Index("flat", IndexSpace("flat", "batch", 6))
    reshaped = reshape(reshape(restored, (flat,)), x.spec.indices)
    same_dtype = cast(reshaped, "float64")
    full_slice = slice_tensor(same_dtype, ((0, 2), (0, 3)))
    identity_broadcast = broadcast(full_slice, full_slice.spec.indices, (0, 1))
    program = Program({"out": identity_broadcast})

    rewritten = rewrite(program, "view_canonicalization")
    values = np.array([[0.0, -0.0, 1.25], [-3.5, 9.0, 7.25]], dtype=np.float64)
    before = execute(program, {"x": values}).outputs["out"]
    after = execute(rewritten, {"x": values}).outputs["out"]

    assert rewritten.outputs["out"] is x
    np.testing.assert_array_equal(before.view(np.uint64), after.view(np.uint64))


def test_view_canonicalization_composes_nontrivial_transposes() -> None:
    a = Index("a", IndexSpace("a", "batch", 2))
    b = Index("b", IndexSpace("b", "batch", 3))
    c = Index("c", IndexSpace("c", "batch", 4))
    x = input_tensor("x", TensorSpec((a, b, c), role="parameter"))
    first = transpose(x, (2, 0, 1))
    second = transpose(first, (2, 1, 0))

    rewritten = rewrite(Program({"out": second}), "view_canonicalization")
    out = rewritten.outputs["out"]

    assert out.op == "transpose"
    assert out.inputs == (x,)
    assert out.attrs["axes"] == (1, 0, 2)
    values = np.arange(24.0, dtype=np.float64).reshape(2, 3, 4)
    np.testing.assert_array_equal(
        execute(rewritten, {"x": values}).outputs["out"],
        values.transpose(1, 0, 2),
    )


def test_view_canonicalization_collapses_nested_reshape_to_one_view() -> None:
    x = _matrix_input()
    flat = Index("flat", IndexSpace("flat2", "batch", 6))
    rows = Index("r", IndexSpace("reshaped_rows", "batch", 3))
    cols = Index("c", IndexSpace("reshaped_cols", "batch", 2))
    nested = reshape(reshape(x, (flat,)), (rows, cols))

    rewritten = rewrite(Program({"out": nested}), "view_canonicalization")
    out = rewritten.outputs["out"]

    assert out.op == "reshape"
    assert out.inputs == (x,)
    values = np.arange(6.0, dtype=np.float64).reshape(2, 3)
    np.testing.assert_array_equal(
        execute(rewritten, {"x": values}).outputs["out"], values.reshape(3, 2)
    )


def test_view_canonicalization_keeps_precision_roundtrip() -> None:
    x = _matrix_input()
    roundtrip = cast(cast(x, "float32"), "float64")
    rewritten = rewrite(Program({"out": roundtrip}), "view_canonicalization")
    casts = [node for node in rewritten.nodes if node.op == "cast"]

    assert len(casts) == 2
    assert rewritten.outputs["out"].op == "cast"


def test_view_canonicalization_does_not_apply_ieee_sensitive_arithmetic() -> None:
    x = input_tensor("x", TensorSpec(role="parameter"))
    product = multiply(x, constant(0))
    rewritten = rewrite(Program({"out": product}), "view_canonicalization")

    assert rewritten.outputs["out"] is product
    result = execute(rewritten, {"x": np.array(-0.0)}).outputs["out"]
    assert np.signbit(result)


def _vector_input(name: str = "v", size: int = 5) -> Node:
    space = IndexSpace("vector", "batch", size)
    index = Index("p", space)
    return input_tensor(name, TensorSpec((index,), role="input"))


def _literal(values: tuple[int, ...], like: Node) -> Node:
    return constant(values, TensorSpec(like.spec.indices, role="constant"))


def test_constant_tensor_arithmetic_folds_only_after_bitwise_check() -> None:
    x = _literal((1, 2, 3), _vector_input(size=3))
    y = _literal((4, 5, 6), _vector_input(size=3))
    program = Program({"out": add(multiply(x, y), x, coefficients=(1, -1))})

    rewritten = rewrite(program, "scalar_constants")

    assert rewritten.outputs["out"].op == "constant"
    np.testing.assert_array_equal(
        execute(rewritten, {}).outputs["out"],
        execute(program, {}).outputs["out"],
    )


def test_algebraic_canonicalization_removes_exact_one_without_reassociation() -> None:
    x = _vector_input(size=3)
    one = _literal((1, 1, 1), x)
    program = Program({"mul": multiply(one, x), "div": divide(x, one)})

    rewritten = rewrite(program, "algebraic_canonicalization")

    assert rewritten.outputs["mul"] is rewritten.outputs["div"]
    values = np.array([-0.0, 2.0, -3.0])
    before = execute(program, {"v": values}).outputs
    after = execute(rewritten, {"v": values}).outputs
    assert before["mul"].tobytes() == after["mul"].tobytes()
    assert before["div"].tobytes() == after["div"].tobytes()


def test_algebraic_canonicalization_keeps_signed_zero_sensitive_add() -> None:
    x = _vector_input(size=2)
    program = Program({"out": add(x, coefficients=(Fraction(1),))})

    rewritten = rewrite(program, "algebraic_canonicalization")

    assert rewritten.outputs["out"].op == "add"
    values = np.array([-0.0, 1.0])
    before = execute(program, {"v": values}).outputs["out"]
    after = execute(rewritten, {"v": values}).outputs["out"]
    assert before.tobytes() == after.tobytes()


def test_view_canonicalization_composes_nested_slice_ranges() -> None:
    x = _vector_input(size=6)
    nested = slice_tensor(slice_tensor(x, ((1, 5),)), ((1, 3),))

    rewritten = rewrite(Program({"out": nested}), "view_canonicalization")
    out = rewritten.outputs["out"]

    assert out.op == "slice"
    assert out.inputs == (x,)
    assert out.attrs["ranges"] == ((2, 4),)
    values = np.arange(6, dtype=np.float64)
    np.testing.assert_array_equal(
        execute(rewritten, {"v": values}).outputs["out"], values[2:4]
    )


def test_view_canonicalization_composes_nested_gather_maps() -> None:
    x = _vector_input(size=5)
    inner = gather(x, 0, (4, 2, 1, 3))
    nested = gather(inner, 0, (2, 0))

    rewritten = rewrite(Program({"out": nested}), "view_canonicalization")
    out = rewritten.outputs["out"]

    assert out.op == "gather"
    assert out.inputs == (x,)
    assert out.attrs["positions"] == (1, 4)
    values = np.arange(5, dtype=np.float64)
    np.testing.assert_array_equal(
        execute(rewritten, {"v": values}).outputs["out"], values[[1, 4]]
    )


def test_view_canonicalization_lowers_unit_unary_einsums() -> None:
    """Identity and pure-permutation unit unary einsums lower to identity/reshape/transpose."""
    from generativeqc_compiler.tensor import einsum, lower_precision, optimize
    from generativeqc_compiler.tensor.precision import PrecisionDirective

    sa = IndexSpace("sa", "orbital", 3)
    sb = IndexSpace("sb", "orbital", 4)
    i, j = Index("i", sa), Index("j", sb)
    i2, j2 = Index("i2", sa), Index("j2", sb)
    x = input_tensor("x", TensorSpec((i, j), role="input"))

    # 1. Exact identity unary einsum collapses directly to x.
    id_same = einsum("ij->ij", x)
    rw_id = rewrite(Program({"out": id_same}), "view_canonicalization")
    assert rw_id.outputs["out"] is x

    # 2. Index-renaming identity unary einsum is preserved rather than wrapped
    # in a spurious reshape view (preserving explicit reference-input boundaries).
    id_rename = Node(
        "einsum",
        (x,),
        TensorSpec((i2, j2), role="intermediate"),
        (("labels", ((0, 1),)), ("output", (0, 1)), ("coefficient", (1, 1))),
    )
    rw_ren = rewrite(Program({"out": id_rename}), "view_canonicalization")
    assert rw_ren.outputs["out"].op == "einsum"
    assert rw_ren.outputs["out"].inputs == (x,)

    # 3. Pure-permutation unary einsum lowers to transpose and cancels with another transpose.
    perm_ein = einsum("ij->ji", x)
    rw_perm = rewrite(Program({"out": perm_ein}), "view_canonicalization")
    assert rw_perm.outputs["out"].op == "transpose"
    assert rw_perm.outputs["out"].attrs["axes"] == (1, 0)
    dbl = einsum("ji->ij", perm_ein)
    rw_dbl = rewrite(Program({"out": dbl}), "view_canonicalization")
    assert rw_dbl.outputs["out"] is x

    # 4. Non-unit scaled unary einsum and precision-annotated unary einsum stay intact.
    scaled = einsum("ij->ij", x, coefficient=2)
    rw_sc = rewrite(Program({"out": scaled}), "view_canonicalization")
    assert rw_sc.outputs["out"].op == "einsum"

    p_src = Program({"out": einsum("ij->ji", x)})
    p_dir = PrecisionDirective("float32", "float32", "float64", qualification="unit/ue")
    p_prec = lower_precision(p_src, {p_src.debug_names[p_src.outputs["out"]]: p_dir})
    rw_prec = rewrite(p_prec, "view_canonicalization")
    assert any(n.op == "einsum" for n in rw_prec.live_nodes)
    # Exact CSE and full optimize() must also preserve precision-annotated unary einsum.
    cse_prec = rewrite(p_prec, "exact_cse")
    opt_prec = optimize(p_prec)
    assert any(n.op == "einsum" for n in cse_prec.live_nodes)
    assert any(n.op == "einsum" for n in opt_prec.live_nodes)

    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    np.testing.assert_array_equal(execute(rw_perm, {"x": arr}).outputs["out"], arr.T)
    np.testing.assert_allclose(
        execute(opt_prec, {"x": arr}).outputs["out"], arr.T.astype(np.float32)
    )
