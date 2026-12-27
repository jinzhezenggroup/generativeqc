"""Shared rational-power lowering for TensorIR C++ and CUDA scalar emitters.

TensorIR ``power`` nodes carry a static exact rational exponent and require a
strictly positive real base (already checked by the caller before evaluating
the lowered expression).  Decomposing ``p / q`` into ``whole + rem / q`` with
``q in {1, 2, 3, 4, 6}`` replaces transcendental ``pow()`` calls with optimal
``sqrt``/``rsqrt``/``cbrt`` and binary-exponentiation multiply chains without
computing higher intermediate powers than the final result.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

SUPPORTED_RATIONAL_DENOMINATORS = frozenset({1, 2, 3, 4, 6})


def emit_rational_power_statements(
    base_var: str,
    exponent: Fraction | tuple[int, int],
    *,
    ctype: str,
    one_literal: str,
    mul: Callable[[str, str], str],
    div: Callable[[str, str], str],
    sqrt: Callable[[str], str],
    cbrt: Callable[[str], str] | None = None,
    rsqrt: Callable[[str], str] | None = None,
    decl_stmt: Callable[[str, str], str] | None = None,
    prefix: str = "pw",
    max_numerator: int = 12,
) -> tuple[list[str], str] | None:
    """Lower ``base_var ** exponent`` for ``base_var > 0`` to algebraic ops.

    Returns ``(setup_statements, result_expression)`` when ``exponent`` has a
    supported denominator ``q in {1, 2, 3, 4, 6}`` (restricted to ``{1, 2, 4}``
    when ``cbrt is None``, e.g., WGSL) and ``|p| <= max_numerator``, or ``None``
    to indicate callers should fall back to ``pow``.
    """
    frac = (
        exponent
        if isinstance(exponent, Fraction)
        else Fraction(exponent[0], exponent[1])
    )
    p = frac.numerator
    q = frac.denominator
    if q not in SUPPORTED_RATIONAL_DENOMINATORS or abs(p) > max_numerator:
        return None
    if cbrt is None and q in (3, 6):
        return None
    if p == 0:
        return [], one_literal
    if p == 1 and q == 1:
        return [], base_var

    lines: list[str] = []
    counter = 0

    def bind(expr: str) -> str:
        nonlocal counter
        counter += 1
        var = f"{prefix}_{counter}"
        if decl_stmt is not None:
            lines.append(decl_stmt(var, expr))
        else:
            lines.append(f"const {ctype} {var} = {expr};")
        return var

    def int_power(var: str, n: int) -> str:
        """Emit minimal-multiply binary exponentiation for ``n >= 1``."""
        assert n >= 1
        if n == 1:
            return var
        if n == 2:
            return mul(var, var)
        if n == 3:
            v2 = bind(mul(var, var))
            return mul(v2, var)
        if n == 4:
            v2 = bind(mul(var, var))
            return mul(v2, v2)
        result_var: str | None = None
        cur = var
        rem_n = n
        while rem_n > 0:
            if rem_n & 1:
                if result_var is None:
                    result_var = cur
                else:
                    expr = mul(result_var, cur)
                    result_var = bind(expr) if rem_n > 1 else expr
            rem_n >>= 1
            if rem_n > 0:
                cur = bind(mul(cur, cur))
        assert result_var is not None
        return result_var

    negative = p < 0
    ap = abs(p)
    whole, rem = divmod(ap, q)

    whole_expr: str | None = None
    if whole > 0:
        unit_base = bind(div(one_literal, base_var)) if negative else base_var
        whole_expr = int_power(unit_base, whole)

    root_expr: str | None = None
    if rem > 0:
        # Compute the q-th root (or its reciprocal directly via rsqrt/div for
        # negative exponents) before raising to ``rem < q`` so intermediate
        # values never exceed the magnitude of the final result.
        if negative:
            if q == 2:
                root_val = (
                    rsqrt(base_var)
                    if rsqrt is not None
                    else div(one_literal, sqrt(base_var))
                )
            elif q == 3:
                assert cbrt is not None
                root_val = div(one_literal, cbrt(base_var))
            elif q == 4:
                s = bind(sqrt(base_var))
                root_val = rsqrt(s) if rsqrt is not None else div(one_literal, sqrt(s))
            else:  # q == 6
                assert cbrt is not None
                c = bind(cbrt(base_var))
                root_val = rsqrt(c) if rsqrt is not None else div(one_literal, sqrt(c))
        else:
            if q == 2:
                root_val = sqrt(base_var)
            elif q == 3:
                assert cbrt is not None
                root_val = cbrt(base_var)
            elif q == 4:
                root_val = sqrt(sqrt(base_var))
            else:  # q == 6
                assert cbrt is not None
                root_val = sqrt(cbrt(base_var))

        if rem == 1:
            root_expr = root_val
        else:
            root_var = bind(root_val)
            root_expr = int_power(root_var, rem)

    if whole_expr is not None and root_expr is not None:
        return lines, mul(whole_expr, root_expr)
    if whole_expr is not None:
        return lines, whole_expr
    assert root_expr is not None
    return lines, root_expr
