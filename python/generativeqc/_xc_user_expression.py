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


def _validate_layout(features: np.ndarray, count: int) -> None:
    """Reject unsupported layouts before allocating an output."""
    if not isinstance(features, np.ndarray) or features.dtype != np.float64:
        raise TypeError("expression features require a float64 ndarray")
    if features.ndim != 2 or features.shape[0] != count:
        raise ValueError(f"expression features require shape [{count}, point]")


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

    def _evaluate_tile(self, features: np.ndarray, output: np.ndarray) -> None:
        """Snapshot one ABI-sized input tile and fill private, packed output."""
        tile = np.array(features, dtype=np.float64, order="C", copy=True)
        if not np.all(np.isfinite(tile)) or np.any(tile[:2] < 0):
            raise ValueError("expression requires finite features and nonnegative rho")
        if tile.shape[0] >= 5:
            if np.any(tile[2] < 0) or np.any(tile[4:] < 0):
                raise ValueError(
                    "expression requires nonnegative diagonal sigma and tau"
                )
            with np.errstate(over="ignore", under="ignore"):
                gram_bound = np.sqrt(tile[2]) * np.sqrt(tile[4])
                too_large = np.abs(tile[3]) > gram_bound * (
                    1 + 8 * np.finfo(np.float64).eps
                )
            if np.any(too_large):
                raise ValueError("sigma_ab violates the density-gradient Gram bound")

        status = self._function(
            tile.ctypes.data_as(ct.POINTER(ct.c_double)),
            tile.size,
            output.ctypes.data_as(ct.POINTER(ct.c_double)),
            output.size,
            tile.shape[1],
        )
        if status:
            raise ArithmeticError(
                f"native expression failed (status {status}); no result published"
            )

    def evaluate(self, features: np.ndarray) -> np.ndarray:
        """Execute [feature, point] float64 inputs and publish [output, point].

        All declared rows must be finite and physical, including constant formulas.
        Vacuum and empty batches are allowed. Larger batches use bounded native
        tiles; failure in any tile prevents publication of the entire result.
        Successful results own immutable detached storage.
        """
        _validate_layout(features, len(self.program.features))
        features = np.asarray(features)
        rows, points = len(self.program.outputs), features.shape[1]
        result = np.empty((rows, points), dtype=np.float64)
        if points <= MAX_POINTS:
            self._evaluate_tile(features, result)
        else:
            # A column slice of the full result is strided. Reuse one packed
            # scratch buffer and reshape the tail to its actual row stride.
            scratch = np.empty(rows * MAX_POINTS, dtype=np.float64)
            for start in range(0, points, MAX_POINTS):
                stop = min(start + MAX_POINTS, points)
                width = stop - start
                output = scratch[: rows * width].reshape(rows, width)
                self._evaluate_tile(features[:, start:stop], output)
                result[:, start:stop] = output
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
