"""Runtime-owned buffers, FFI lifetime and publication for bounded XC programs."""

from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

import numpy as np
from generativeqc_compiler.xc.user_expression_program import (
    MAX_POINTS,
    UserExpressionProgram,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter


def _validate_inputs(features: np.ndarray, count: int = 2) -> np.ndarray:
    """Own a bounded FP64 snapshot, including unused declared features."""
    if not isinstance(features, np.ndarray) or features.dtype != np.float64:
        raise TypeError("expression features require a float64 ndarray")
    if features.ndim != 2 or features.shape[0] != count:
        raise ValueError(f"expression features require shape [{count}, point]")
    if features.shape[1] > MAX_POINTS:
        raise ValueError("expression batch exceeds point budget")
    x = np.array(features, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(x)) or np.any(x[:2] < 0):
        raise ValueError("expression requires finite features and nonnegative rho")
    if count >= 5:
        if np.any(x[2] < 0) or np.any(x[4:] < 0):
            raise ValueError("expression requires nonnegative diagonal sigma and tau")
        with np.errstate(over="ignore", under="ignore"):
            gram_bound = np.sqrt(x[2]) * np.sqrt(x[4])
            too_large = np.abs(x[3]) > gram_bound * (1 + 8 * np.finfo(np.float64).eps)
        if np.any(too_large):
            raise ValueError("sigma_ab violates the density-gradient Gram bound")
    return x


class NativeUserExpression:
    """Runtime owner of an explicitly compiled CPU semilocal artifact.

    The native ABI fills private scratch. Only successful, finite results become
    immutable detached byte storage; no caller output/donation API is provided.
    Compilation and calls confer no SCF, force, response or CUDA admission.
    """

    def __init__(
        self,
        program: UserExpressionProgram,
        *,
        compiler: CppCompilerAdapter,
        cache: str | Path,
    ) -> None:
        """Compile the sealed program and retain the loaded CPU ABI lifetime."""
        if type(program) is not UserExpressionProgram:
            raise TypeError("native expression requires UserExpressionProgram")
        self._program = program
        self.artifact = program.compile(compiler=compiler, cache=cache)
        self._library = ct.CDLL(str(self.artifact.library))
        self._function = self._library.xc_user_expression
        self._function.argtypes = [
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.c_size_t,
        ]
        self._function.restype = ct.c_int

    @property
    def program(self) -> UserExpressionProgram:
        """Return the immutable mathematical recipe used by this runtime."""
        return self._program

    def evaluate(self, features: np.ndarray) -> np.ndarray:
        """Execute [feature, point] float64 inputs and publish [output, point].

        All declared rows must be finite and physical, including constant formulas.
        Vacuum and empty batches are allowed. Excessive size or invalid dtype/
        shape fails before execution; nonfinite native results raise without
        publishing scratch. Successful results own immutable detached storage.
        """
        x = _validate_inputs(features, len(self.program.features))
        result = np.empty((len(self.program.outputs), x.shape[1]), dtype=np.float64)
        status = self._function(
            x.ctypes.data_as(ct.POINTER(ct.c_double)),
            x.size,
            result.ctypes.data_as(ct.POINTER(ct.c_double)),
            result.size,
            x.shape[1],
        )
        if status:
            raise ArithmeticError(
                f"native expression failed (status {status}); no result published"
            )
        return np.frombuffer(result.tobytes(), dtype=np.float64).reshape(result.shape)

    def point(self, **features: float) -> np.ndarray:
        """Execute one point using the program's exact named feature signature.

        Return one immutable vector in program output order. Invalid inputs and
        nonfinite outputs fail under the same atomic-publication policy as batch
        evaluation. This is a feature endpoint, not SCF or nuclear-force access.
        """
        names = self.program.features
        if features.keys() != set(names):
            raise TypeError(f"point requires precisely the declared features {names}")
        if any(type(v) not in (int, float) for v in features.values()):
            raise TypeError("point inputs require Python FP64 floats or integers")
        try:
            x = np.array([[features[name]] for name in names], dtype=np.float64)
        except OverflowError as exc:
            raise ValueError("feature inputs exceed FP64") from exc
        return self.evaluate(x)[:, 0]
