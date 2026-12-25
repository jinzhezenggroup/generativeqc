"""Overflow-safe pure-Python special functions shared by scalar graphs and array evaluation."""

from __future__ import annotations

import math

_EULER_GAMMA = 0.577215664901532860606512090082402431
_SQRT_PI = math.sqrt(math.pi)


def eval_erfcx(x: float) -> float:
    """Overflow-safe scaled complementary error function exp(x^2) * erfc(x)."""
    x = float(x)
    if x <= 25.0:
        return math.exp(x * x) * math.erfc(x)
    inv_2x2 = 0.5 / (x * x)
    sum_tail = 0.0
    term = 1.0
    for k in range(1, 13):
        term *= -(2 * k - 1) * inv_2x2
        sum_tail += term
        if abs(term) <= 1.0e-17 * abs(1.0 + sum_tail):
            break
    return (1.0 / (_SQRT_PI * x)) * (1.0 + sum_tail)


def eval_e1_scaled(x: float) -> float:
    """Overflow-safe scaled exponential integral exp(x) * E_1(x) for x > 0."""
    x = float(x)
    if not (x > 0.0):
        raise ValueError(f"e1_scaled requires positive argument, got {x!r}")
    if x <= 1.0:
        series = 0.0
        term = 1.0
        for k in range(1, 31):
            term *= -x / k
            add = term / k
            series += add
            if abs(add) <= 1.0e-17 * (1.0 + abs(series)):
                break
        return math.exp(x) * (-_EULER_GAMMA - math.log(x) - series)
    tiny = 1.0e-30
    g = 1.0
    c = 1.0
    d = 0.0
    for m in range(1, 201):
        am = -float(m * m)
        bm = x + float(2 * m + 1)
        d = bm + am * d
        if abs(d) < tiny:
            d = tiny
        c = bm + am / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        g *= delta
        if abs(delta - 1.0) < 1.0e-16:
            break
    return 1.0 / (x + g)
