"""Runtime transport for an explicitly compiled user XC MethodIR."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from generativeqc_compiler.common.provenance import file_hash
from generativeqc_compiler.method.spec import MethodIR, UserExpressionXCPrimitive

from . import _native

if TYPE_CHECKING:
    from pathlib import Path

SCF_DOMAIN = "user-expression/physical-semilocal-v1"
DOMAIN_VERSION = 6
FUNCTIONAL_CODE = 0x58435531


def user_xc(graph: object) -> UserExpressionXCPrimitive | None:
    if isinstance(graph, MethodIR) and isinstance(
        graph.primitives[0], UserExpressionXCPrimitive
    ):
        return graph.primitives[0]
    return None


@dataclass(frozen=True, slots=True)
class CompiledExpressionMethod:
    """A canonical user XC method bound to an explicit local compiler artifact."""

    method_ir: MethodIR
    _path: Path
    _binary_sha256: str
    _cuda_path: Path | None = None
    _cuda_sha256: str | None = None
    response_order: int = 1

    def _prepare(
        self,
        library: ctypes.CDLL,
        context: ctypes.c_void_p,
        systems: Any,
        count: int,
        descriptor: _native.MethodDescriptor,
        flags: int,
        out: Any,
        *,
        cuda: bool,
    ) -> int:
        """Bind the verified point module; preparation never starts a compiler."""
        prepare = getattr(
            library, "generativeqc_internal_batch_prepare_user_xc_v1", None
        )
        if prepare is None:
            raise NotImplementedError("native CPU user XC preparation is unavailable")
        if file_hash(self._path) != self._binary_sha256:
            raise ValueError("compiled user XC binary identity mismatch")
        cuda_path = self._cuda_path if cuda else None
        if cuda and (cuda_path is None or file_hash(cuda_path) != self._cuda_sha256):
            raise ValueError(
                "compiled CUDA user XC binary identity mismatch or missing artifact"
            )
        primitive = user_xc(self.method_ir)
        if primitive is None:
            raise ValueError("compiled user XC requires an expression MethodIR")
        prepare.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_native.MethodDescriptor),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        prepare.restype = ctypes.c_int
        return prepare(
            context,
            systems,
            count,
            ctypes.byref(descriptor),
            os.fsencode(self._path),
            primitive.expression.identity.encode("ascii"),
            {2: 1, 5: 7, 7: 15}[len(primitive.expression.features)],
            os.fsencode(cuda_path) if cuda_path is not None else None,
            flags,
            out,
        )
