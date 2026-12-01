"""Exercise native integral-source ABI conversions without a CUDA device."""

import ctypes as ct
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc._ks_snapshot import NativeKsSnapshot


@pytest.mark.parametrize("layout", ("separate", "range", "combined", "ecp-complement"))
def test_integral_bridge_converts_the_complete_signature(layout: str) -> None:
    """Real ctypes conversion must accept the v2 selector before its output pointer.

    Mutating an already assigned argtypes list does not update ctypes' argument
    converters. A plain Python mock cannot catch that mismatch at the ABI boundary.
    """
    combined = layout == "combined"
    separate_ecp = layout == "ecp-complement"
    sources = {"separate": 4, "range": 5, "combined": 3, "ecp-complement": 4}[layout]
    calls = []
    signature = ct.CFUNCTYPE(
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        *((ct.c_int,) if combined else ()),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
    )

    @signature
    def evaluate(*args: Any) -> int:
        prefix = args[:-5]
        output, count, maximum, work, work_count = args[-5:]
        calls.append((prefix, count, maximum, work_count))
        for index in range(count):
            output[index] = index + 1
        for index in range(work_count):
            work[index] = index + 10
        return 0

    bridge = (
        "generativeqc_ks_snapshot_cuda_ecp_integral_complement_v1"
        if separate_ecp
        else "generativeqc_ks_snapshot_cuda_integral_gradient_v2"
        if combined
        else "generativeqc_ks_snapshot_cuda_integral_gradient_v1"
    )
    snapshot = SimpleNamespace(
        backend="cuda",
        hamiltonian="scalar-semilocal-ecp" if separate_ecp else "all-electron",
        density_fitted=False,
        range_density_fitted=False,
        check_current=lambda: None,
        _library=SimpleNamespace(**{bridge: evaluate}),
        _batch=SimpleNamespace(_batch=ct.c_void_p(11), _context=None),
        _handle=ct.c_void_p(22),
    )
    output, work = NativeKsSnapshot.cuda_integral_derivatives(
        snapshot,
        2,
        4096,
        range_exchange=layout == "range",
        combined_two_electron=combined,
        separate_ecp=separate_ecp,
    )
    assert calls == [((11, 22, 1) if combined else (11, 22), sources * 6, 4096, 9)]
    np.testing.assert_array_equal(
        output, np.arange(1, sources * 6 + 1).reshape(sources, 2, 3)
    )
    assert not output.flags.writeable
    assert tuple(work.values()) == tuple(range(10, 19))


@pytest.mark.parametrize("separate_ecp", [False, True])
def test_optional_bridges_remain_unavailable_on_an_older_library(
    separate_ecp: bool,
) -> None:
    snapshot = SimpleNamespace(
        backend="cuda",
        hamiltonian="scalar-semilocal-ecp" if separate_ecp else "all-electron",
        density_fitted=False,
        check_current=lambda: None,
        _library=SimpleNamespace(),
    )
    assert (
        NativeKsSnapshot.cuda_integral_derivatives(
            snapshot,
            2,
            4096,
            range_exchange=False,
            combined_two_electron=not separate_ecp,
            separate_ecp=separate_ecp,
        )
        is None
    )


def test_force_memory_bridge_preserves_token_and_64bit_receipt() -> None:
    """Exercise actual ctypes widths and current-token checks on both sides."""
    checks = []
    signature = ct.CFUNCTYPE(
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint64,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
    )

    @signature
    def prepare(
        batch: int, snapshot: int, additional: int, receipt: Any, count: int
    ) -> int:
        assert (batch, snapshot, count) == (11, 22, 4)
        assert additional == 6 << 30
        for index, value in enumerate((additional, 3 << 30, 12 << 30, 9 << 30)):
            receipt[index] = value
        return 0

    snapshot = SimpleNamespace(
        check_current=lambda: checks.append(True),
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_cuda_prepare_force_memory_v1=prepare
        ),
        _batch=SimpleNamespace(_batch=ct.c_void_p(11), _context=None),
        _handle=ct.c_void_p(22),
    )
    assert NativeKsSnapshot.cuda_prepare_force_memory(snapshot, 6 << 30) == {
        "additional_device_bytes": 6 << 30,
        "free_before_bytes": 3 << 30,
        "free_after_bytes": 12 << 30,
        "reclaimed_device_bytes": 9 << 30,
    }
    assert checks == [True, True]


@pytest.mark.parametrize("value", [-1, True, 1.5, (1 << 40) + 1])
def test_force_memory_rejects_invalid_capacity(value: Any) -> None:
    with pytest.raises(ValueError, match="additional force device bytes"):
        NativeKsSnapshot.cuda_prepare_force_memory(SimpleNamespace(), value)


def test_force_memory_remains_optional_for_older_native_libraries() -> None:
    snapshot = SimpleNamespace(check_current=lambda: None, _library=SimpleNamespace())
    assert NativeKsSnapshot.cuda_prepare_force_memory(snapshot, 0) == {}
