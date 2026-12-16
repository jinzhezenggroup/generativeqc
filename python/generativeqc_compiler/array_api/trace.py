"""Capture ordinary symbolic array expressions as ordinary TensorIR Programs."""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping
from contextvars import ContextVar

from generativeqc_compiler.tensor.ir import input_tensor
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.types import TensorSpec

from .array import SymbolicArray
from .capabilities import FRONTEND_VERSION

_CAPTURE_ACTIVE: ContextVar[bool] = ContextVar(
    "generativeqc_array_capture", default=False
)


def active_capture() -> bool:
    """Whether this thread/task is currently tracing a symbolic array function."""
    return _CAPTURE_ACTIVE.get()


def input_array(name: str, spec: TensorSpec) -> SymbolicArray:
    """Construct one symbolic input while preserving the complete TensorSpec."""
    if not isinstance(spec, TensorSpec):
        raise TypeError("input_array requires a TensorSpec")
    return SymbolicArray(input_tensor(name, spec))


def _outputs(result: object, *, output_name: str) -> dict[str, typing.Any]:
    if isinstance(result, SymbolicArray):
        if not isinstance(output_name, str) or not output_name.isidentifier():
            raise ValueError("output_name must be an identifier")
        return {output_name: result.node}
    if isinstance(result, Mapping):
        outputs = {}
        for name, value in result.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError("trace output names must be identifiers")
            if not isinstance(value, SymbolicArray):
                raise TypeError("trace output values must be symbolic VibeArrays")
            outputs[name] = value.node
        if not outputs:
            raise ValueError("trace requires at least one output")
        return outputs
    raise TypeError(
        "traced function must return a SymbolicArray or mapping of VibeArrays"
    )


def trace(
    function: Callable[..., object],
    inputs: Mapping[str, TensorSpec],
    *,
    output_name: str = "output",
    provenance: Mapping[str, object] | None = None,
) -> Program:
    """Run a pure symbolic function once and return the lowered TensorIR Program."""
    if not callable(function):
        raise TypeError("trace requires a callable")
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("trace requires a nonempty mapping of input TensorSpecs")
    arrays = {}
    for name, spec in inputs.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("trace input names must be identifiers")
        arrays[name] = input_array(name, spec)
    token = _CAPTURE_ACTIVE.set(True)
    try:
        result = function(**arrays)
    finally:
        _CAPTURE_ACTIVE.reset(token)
    metadata = {} if provenance is None else dict(provenance)
    previous = metadata.setdefault("array_frontend_version", FRONTEND_VERSION)
    if previous != FRONTEND_VERSION:
        raise ValueError("array_frontend_version provenance is incompatible")
    return Program(
        _outputs(result, output_name=output_name),
        # Keep the declared argument types for transforms of disconnected inputs.
        # Dead definitions do not change the live equation or execution identity.
        definitions=tuple(array.node for array in arrays.values()),
        provenance=metadata,
    )
