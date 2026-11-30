"""Coordinate shape and real-value admission before prepared native replay."""

import ctypes
import typing

import numpy as np
import pytest
from generativeqc import Calculator, _native

XYZ = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])
SYSTEM = [("H", position) for position in XYZ]


@pytest.mark.parametrize(
    "coordinates",
    [
        XYZ.T,
        XYZ.ravel(),
        XYZ[None, :, :],
        XYZ.astype(np.complex64) + 1j,
        XYZ.astype(np.complex128),
    ],
    ids=["transposed", "flat", "extra-axis", "complex64", "complex128-real"],
)
def test_invalid_coordinate_structure_never_executes_native(
    monkeypatch: typing.Any, coordinates: typing.Any
) -> None:
    with Calculator(device="cpu").prepare_batch([SYSTEM]) as prepared:

        def unexpected_execute(*args: typing.Any) -> None:
            pytest.fail("malformed coordinates reached native execution")

        with monkeypatch.context() as guard:
            guard.setattr(
                prepared._library, "generativeqc_batch_execute", unexpected_execute
            )
            with pytest.raises(ValueError, match="coordinates.*(shape|real)"):
                prepared.execute([coordinates], strict=True)
        # Admission failures must neither overwrite geometry nor prime warm state.
        result = prepared.execute(strict=True).items[0]
        assert not result.warm_start_used
        assert result.energy == pytest.approx(-1.11671432506255, abs=2e-9)


@pytest.mark.parametrize("layout", ["c", "fortran", "strided", "readonly", "list"])
def test_real_coordinate_layouts_preserve_energy_and_forces(
    layout: typing.Any,
) -> None:
    values = XYZ.copy()
    values[1, 2] = 0.8
    if layout == "fortran":
        coordinates = np.asfortranarray(values)
    elif layout == "strided":
        storage = np.zeros((2, 6))
        storage[:, ::2] = values
        coordinates = storage[:, ::2]
    elif layout == "readonly":
        coordinates = values.copy()
        coordinates.flags.writeable = False
    elif layout == "list":
        coordinates = values.tolist()
    else:
        coordinates = values.copy()
    calculator = Calculator(device="cpu")
    reference = calculator.singlepoint([("H", position) for position in values])
    with calculator.prepare_batch([SYSTEM]) as prepared:
        actual = prepared.execute([coordinates], strict=True).items[0]
    assert actual.energy == pytest.approx(reference.energy, abs=2e-10)
    np.testing.assert_allclose(actual.forces, reference.forces, atol=2e-9, rtol=0)
    np.testing.assert_array_equal(coordinates, values)


@pytest.mark.parametrize("invalid", [XYZ[:1], [0.0], np.empty(0), np.zeros((3, 3))])
def test_wrong_atom_count_keeps_native_per_item_failure_isolation(
    invalid: typing.Any,
) -> None:
    with Calculator(device="cpu").prepare_batch([SYSTEM, SYSTEM]) as prepared:
        result = prepared.execute([invalid, XYZ])
        assert result.failure_indices == (0,)
        assert result.items[0].status_message == "invalid argument"
        assert result.items[0].status_detail is None
        assert result.items[0].forces is None
        assert result.items[1].succeeded
        assert result.items[1].energy == pytest.approx(-1.11671432506255, abs=2e-9)


def test_native_item_failure_details_survive_copy_and_clear_on_replay() -> None:
    calculator = Calculator(method="lda-rks", basis="sto-3g", device="cpu")
    detail = "invalid batch item coordinates"
    with calculator.prepare_batch([SYSTEM] * 3) as prepared:
        library = prepared._library
        handle = prepared._batch
        getter = library.generativeqc_batch_get_item_failure_detail_v1
        size = ctypes.c_size_t()
        required = ctypes.byref(size)
        assert getter(handle, 0, None, 0, required) == _native.STATUS_NOT_IMPLEMENTED

        result = prepared.execute([XYZ[:1], None, [0.0]], properties=("energy",))
        assert result.failure_indices == (0, 2)
        for index in result.failure_indices:
            assert result.items[index].status_message == "invalid argument"
            assert result.items[index].status_detail == detail
        assert result.items[1].status_detail is None
        assert getter(handle, 1, None, 0, required) == _native.STATUS_NOT_IMPLEMENTED
        assert getter(handle, 3, None, 0, required) == _native.STATUS_INVALID_ARGUMENT
        with pytest.raises(RuntimeError) as caught:
            result.raise_for_failures()
        assert str(caught.value) == (
            f"batched item failures: 0: invalid argument ({detail}); "
            f"2: invalid argument ({detail})"
        )

        assert getter(handle, 2, None, 0, required) == _native.STATUS_SUCCESS
        capacity = size.value
        assert capacity == len(detail.encode()) + 1
        buffer = ctypes.create_string_buffer(b"x" * capacity, capacity)
        assert (
            getter(handle, 2, buffer, capacity - 1, required)
            == _native.STATUS_INVALID_ARGUMENT
        )
        assert size.value == capacity
        assert buffer.raw == b"x" * capacity
        assert getter(handle, 2, buffer, capacity, required) == _native.STATUS_SUCCESS
        assert buffer.raw == detail.encode() + b"\0"

        assert (
            library.generativeqc_batch_execute(handle, None, 0, None, 0)
            == _native.STATUS_INVALID_ARGUMENT
        )
        for index in result.failure_indices:
            assert (
                getter(handle, index, None, 0, required)
                == _native.STATUS_NOT_IMPLEMENTED
            )
            assert size.value == 0
        assert prepared.execute(strict=True, properties=("energy",)).succeeded
    assert buffer.value.decode() == result.items[2].status_detail == detail


def test_native_library_requires_item_failure_detail_accessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbol = "generativeqc_batch_get_item_failure_detail_v1"

    class LibraryWithoutAccessor(ctypes.CDLL):
        """Hide just the required export, leaving the rest of the ABI intact."""

        def __getattr__(self, name: str) -> typing.Any:
            if name == symbol:
                raise AttributeError(name)
            return super().__getattr__(name)

    monkeypatch.setattr(_native.ctypes, "CDLL", LibraryWithoutAccessor)
    with pytest.raises(AttributeError, match=symbol):
        _native.load_library()


def test_native_item_failure_without_published_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calculator = Calculator(method="lda-rks", basis="sto-3g", device="cpu")
    with calculator.prepare_batch([SYSTEM]) as prepared:
        monkeypatch.setattr(
            prepared._library,
            "generativeqc_batch_get_item_failure_detail_v1",
            lambda *_arguments: _native.STATUS_NOT_IMPLEMENTED,
        )
        result = prepared.execute([XYZ[:1]], properties=("energy",))
    assert result.failure_indices == (0,)
    assert result.items[0].status_message == "invalid argument"
    assert result.items[0].status_detail is None
    with pytest.raises(RuntimeError) as caught:
        result.raise_for_failures()
    assert str(caught.value) == "batched item failures: 0: invalid argument"


@pytest.mark.parametrize("fail_on_copy", [False, True], ids=["size-query", "copy"])
def test_native_item_failure_detail_query_errors_raise(
    monkeypatch: pytest.MonkeyPatch, fail_on_copy: bool
) -> None:
    calculator = Calculator(method="lda-rks", basis="sto-3g", device="cpu")
    with calculator.prepare_batch([SYSTEM]) as prepared:
        getter = prepared._library.generativeqc_batch_get_item_failure_detail_v1

        def failing_query(
            handle: typing.Any,
            index: int,
            buffer: ctypes.Array[ctypes.c_char] | None,
            capacity: int,
            required: typing.Any,
        ) -> int:
            if fail_on_copy and buffer is None:
                return getter(handle, index, buffer, capacity, required)
            return _native.STATUS_INVALID_ARGUMENT

        monkeypatch.setattr(
            prepared._library,
            "generativeqc_batch_get_item_failure_detail_v1",
            failing_query,
        )
        with pytest.raises(
            RuntimeError, match="GENERATIVEQC error .*: invalid argument"
        ):
            prepared.execute([XYZ[:1]], properties=("energy",))
