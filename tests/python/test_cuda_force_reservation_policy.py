"""Tolerance- and device-independent gates for the shared reservation rule."""

import ctypes
from types import SimpleNamespace

import pytest
from generativeqc import _native, resources_ks
from generativeqc._cuda_force_resources import (
    expanded_cuda_force_tile,
    ordinary_cuda_force_limits,
)


@pytest.mark.parametrize("fitted,crossover", [(False, 96), (True, 48)])
def test_native_ordinary_reservation_boundaries(fitted: bool, crossover: int) -> None:
    owner = _native.load_library(device="cpu")
    for atoms in (crossover - 1, crossover, crossover + 1):
        for hamiltonian in ("all-electron", "scalar-semilocal-ecp"):
            expected = (
                (1 << 30, 512 << 20)
                if atoms >= crossover and hamiltonian == "all-electron"
                else (512 << 20, 256 << 20)
            )
            assert (
                ordinary_cuda_force_limits(
                    atoms, density_fitted=fitted, hamiltonian=hamiltonian, library=owner
                )
                == expected
            )


def test_expanded_tile_requires_enough_of_both_budgets() -> None:
    owner = _native.load_library(device="cpu")
    for device, host in (
        (1 << 30, 512 << 20),
        ((1 << 30) - 1, 512 << 20),
        (1 << 30, (512 << 20) - 1),
    ):
        assert expanded_cuda_force_tile(
            96,
            density_fitted=False,
            hamiltonian="all-electron",
            device_bytes=device,
            host_bytes=host,
            library=owner,
        ) == (device == 1 << 30 and host == 512 << 20)


def test_native_rejection_does_not_publish_caps() -> None:
    owner = _native.load_library(device="cpu")
    ordinary_cuda_force_limits(
        1, density_fitted=False, hamiltonian="all-electron", library=owner
    )
    query = owner.generativeqc_resource_ks_cuda_force_limits_v1
    output = (ctypes.c_uint64 * 5)(1, 2, 3, 4, 5)
    for atoms, fitted, all_electron, count in (
        (0, 0, 1, 5),
        (1, 2, 1, 5),
        (1, 0, 2, 5),
        (1, 0, 1, 4),
    ):
        assert (
            query(atoms, fitted, all_electron, output, count)
            == _native.STATUS_INVALID_ARGUMENT
        )
        assert tuple(output) == (1, 2, 3, 4, 5)


def test_missing_policy_makes_ordinary_force_request_unsupported() -> None:
    request = resources_ks.ks_resource_request(
        [[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]],
        backend="cuda",
        method="pbe-rks",
        library=SimpleNamespace(),
    )
    assert (
        request.unsupported_reason
        == "native library lacks the CUDA force reservation policy"
    )
    assert not request.candidates
