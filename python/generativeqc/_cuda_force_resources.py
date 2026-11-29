"""Bindings for the native compatibility-force reservation policy."""

import ctypes
import typing

from . import _native


def _limits(
    atoms: int, *, density_fitted: bool, hamiltonian: str, library: typing.Any
) -> tuple[int, ...]:
    """Read shape-only policy from the selected runtime, never from a GPU probe."""
    if type(atoms) is not int or not 0 < atoms < 1 << (
        ctypes.sizeof(ctypes.c_size_t) * 8
    ):
        raise ValueError("CUDA force policy requires a positive native atom count")
    if library is None:
        library = _native.load_library(device="cpu")
    query = getattr(library, "generativeqc_resource_ks_cuda_force_limits_v1", None)
    if query is None:
        raise NotImplementedError(
            "native library lacks the CUDA force reservation policy"
        )
    query.argtypes = [
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    output = (ctypes.c_uint64 * 5)()
    _native.check(
        library,
        query(
            atoms, int(density_fitted), int(hamiltonian == "all-electron"), output, 5
        ),
    )
    return tuple(output)


def ordinary_cuda_force_limits(
    atoms: int,
    *,
    density_fitted: bool,
    hamiltonian: str,
    library: typing.Any = None,
) -> tuple[int, int]:
    """Return the native ordinary reservation before any scratch allocation."""
    device, host, *_ = _limits(
        atoms, density_fitted=density_fitted, hamiltonian=hamiltonian, library=library
    )
    return device, host


def expanded_cuda_force_tile(
    atoms: int,
    *,
    density_fitted: bool,
    hamiltonian: str,
    device_bytes: int,
    host_bytes: int,
    library: typing.Any = None,
) -> bool:
    """Choose an optional tile only under an already sufficient caller budget."""
    _, _, expanded_device, expanded_host, direct_expanded = _limits(
        atoms, density_fitted=density_fitted, hamiltonian=hamiltonian, library=library
    )
    return (
        (density_fitted or bool(direct_expanded))
        and device_bytes >= expanded_device
        and host_bytes >= expanded_host
    )
