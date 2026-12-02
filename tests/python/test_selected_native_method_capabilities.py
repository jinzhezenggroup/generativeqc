"""Selected-library method ownership cannot be replaced by global discovery."""

from __future__ import annotations

import ctypes
import typing

import pytest
from generativeqc import Calculator, _native, method_capabilities
from generativeqc import _generated_methods as manifest
from generativeqc._method_native import capabilities, resolve_canonical_id


@pytest.fixture
def library() -> typing.Any:
    return _native.load_library(device="cpu")


class Function:
    """Allow ordinary injected Python callbacks to carry ctypes ABI metadata."""

    def __init__(self, action: typing.Any) -> None:
        self.action = action

    def __call__(self, *arguments: typing.Any) -> typing.Any:
        return self.action(*arguments)


def test_selected_registry_is_not_global_public_cache(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    method_capabilities.cache_clear()
    try:
        with monkeypatch.context() as discovery:
            discovery.setattr(_native, "load_library", lambda *args, **kwargs: library)
            cached = method_capabilities("rhf")
        assert cached.supports_batch and "forces" in cached.supported_properties

        def selected_capabilities(method_id: int, output: typing.Any) -> int:
            status = library.generativeqc_method_get_capabilities(method_id, output)
            record = ctypes.cast(
                output, ctypes.POINTER(_native.MethodCapabilitiesDescriptor)
            ).contents
            record.supports_batch = 0
            record.supported_properties = _native.PROPERTY_ENERGY
            return status

        class SelectedLibrary:
            generativeqc_method_get_capabilities = Function(selected_capabilities)

            def __getattr__(self, name: str) -> typing.Any:
                return getattr(library, name)

        selected = SelectedLibrary()

        def selected_loader(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            if kwargs.get("device") != "cpu":
                raise AssertionError(
                    "selected Calculator rediscovered a default library"
                )
            return selected

        monkeypatch.setattr(_native, "load_library", selected_loader)
        calculator = Calculator(method="rhf", basis="sto-3g", device="cpu")
        assert calculator._library is selected
        assert not calculator.capabilities.supports_batch
        assert calculator.capabilities.supported_properties == frozenset({"energy"})
        assert method_capabilities("rhf") is cached
    finally:
        method_capabilities.cache_clear()


@pytest.mark.parametrize("alias,method_id", tuple(manifest.METHOD_NAME_TO_ID.items()))
def test_aliases_query_existing_native_carrier(
    library: typing.Any, alias: str, method_id: int
) -> None:
    expected = _native.MethodCapabilitiesDescriptor(
        ctypes.sizeof(_native.MethodCapabilitiesDescriptor), _native.ABI_VERSION
    )
    _native.check(
        library,
        library.generativeqc_method_get_capabilities(method_id, ctypes.byref(expected)),
    )
    actual = capabilities(library, alias, method_id)
    assert actual.method == alias
    assert actual.available == bool(expected.available)
    assert actual.supports_batch == bool(expected.supports_batch)
    assert ("energy" in actual.supported_properties) == bool(
        expected.supported_properties & _native.PROPERTY_ENERGY
    )
    assert ("forces" in actual.supported_properties) == bool(
        expected.supported_properties & _native.PROPERTY_FORCES
    )


@pytest.mark.parametrize(
    ("canonical_name", "method_id"),
    tuple((name, method_id) for method_id, name in manifest.METHOD_ID_TO_NAME.items()),
)
def test_canonical_method_resolution_uses_selected_native_name_registry(
    library: typing.Any, canonical_name: str, method_id: int
) -> None:
    assert resolve_canonical_id(library, canonical_name.upper()) == method_id
    assert resolve_canonical_id(library, "ccsd(t)") is None


def test_canonical_method_registry_rejection_is_not_a_python_fallback(
    library: typing.Any,
) -> None:
    class RejectingLibrary:
        generativeqc_method_from_name = Function(
            lambda _name, _output: _native.STATUS_INVALID_ARGUMENT
        )

    with pytest.raises(RuntimeError, match="rejected a packaged canonical method"):
        resolve_canonical_id(RejectingLibrary(), "rhf")

    assert resolve_canonical_id(RejectingLibrary(), "ccsd(t)") is None


def test_canonical_method_registry_identity_mismatch_fails_closed() -> None:
    def wrong_id(_name: bytes, output: typing.Any) -> int:
        ctypes.cast(
            output, ctypes.POINTER(ctypes.c_int32)
        ).contents.value = _native.METHOD_UHF
        return _native.STATUS_SUCCESS

    class MismatchedLibrary:
        generativeqc_method_from_name = Function(wrong_id)

    with pytest.raises(RuntimeError, match="disagrees with packaged method identity"):
        resolve_canonical_id(MismatchedLibrary(), "rhf")


def test_missing_method_name_symbol_rejects_legacy_id_fallback() -> None:
    class NumericOnlyLibrary:
        generativeqc_method_from_name = None

    with pytest.raises(RuntimeError, match="generativeqc_method_from_name"):
        resolve_canonical_id(NumericOnlyLibrary(), "rhf")


def test_calculator_constructs_canonical_method_without_python_name_lookup(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    calculator_module = importlib.import_module("generativeqc.calculator")

    class ForbiddenMethodMap:
        def get(self, *_args: typing.Any, **_kwargs: typing.Any) -> typing.Any:
            pytest.fail("canonical Calculator method used the Python name map")

    def forbidden_compiler_resolution(
        *_args: typing.Any, **_kwargs: typing.Any
    ) -> typing.Any:
        pytest.fail("canonical Calculator method entered compiler resolution")

    monkeypatch.setattr(calculator_module, "_METHODS", ForbiddenMethodMap())
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    monkeypatch.setattr(
        "generativeqc_compiler.method.resolve_method", forbidden_compiler_resolution
    )
    calculator = Calculator(method="rhf", basis="sto-3g", device="cpu")
    assert calculator._method == _native.METHOD_RHF


def test_calculator_uses_native_dft_id_before_python_name_lookup(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    calculator_module = importlib.import_module("generativeqc.calculator")

    class ForbiddenMethodMap:
        def get(self, *_args: typing.Any, **_kwargs: typing.Any) -> typing.Any:
            pytest.fail("canonical Calculator method used the Python name map")

    monkeypatch.setattr(calculator_module, "_METHODS", ForbiddenMethodMap())
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    calculator = Calculator(method="pbe-rks", basis="sto-3g", device="cpu")
    assert calculator._method == _native.METHOD_PBE_RKS


@pytest.mark.parametrize("consumer", ("query", "calculator"))
def test_missing_named_protocol_rejects_numeric_fallback(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> None:
    class NumericOnlyLibrary:
        generativeqc_method_from_name = None

        def __getattr__(self, name: str) -> typing.Any:
            if name == "generativeqc_method_get_capabilities":
                raise AssertionError("selected library used a numeric-only lookup")
            return getattr(library, name)

    selected = NumericOnlyLibrary()

    def selected_loader(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        if kwargs.get("device") == ("cpu" if consumer == "calculator" else None):
            return selected
        raise AssertionError("missing named registry tried another library")

    method_capabilities.cache_clear()
    monkeypatch.setattr(_native, "load_library", selected_loader)
    with pytest.raises(RuntimeError, match="lacks the named method registry"):
        if consumer == "calculator":
            Calculator(method="rhf", basis="sto-3g", device="cpu")
        else:
            method_capabilities("rhf")


@pytest.mark.parametrize("stage", ("lookup", "capabilities"))
@pytest.mark.parametrize("consumer", ("query", "calculator"))
def test_selected_native_failure_never_rediscovers(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch, stage: str, consumer: str
) -> None:
    class FailedLibrary:
        def __getattr__(self, name: str) -> typing.Any:
            if (
                name
                == {
                    "lookup": "generativeqc_method_from_name",
                    "capabilities": "generativeqc_method_get_capabilities",
                }[stage]
            ):
                return Function(lambda *args: _native.STATUS_NUMERICAL_FAILURE)
            return getattr(library, name)

    selected = FailedLibrary()

    def selected_loader(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        if consumer == "calculator" and kwargs.get("device") == "cpu":
            return selected
        raise AssertionError("selected native failure tried another library")

    monkeypatch.setattr(_native, "load_library", selected_loader)
    with pytest.raises(RuntimeError, match="GENERATIVEQC error 5"):
        if consumer == "calculator":
            Calculator(method="rhf", basis="sto-3g", device="cpu")
        else:
            capabilities(selected, "rhf", _native.METHOD_RHF)


@pytest.mark.parametrize(
    "field", ("lookup-id", "method", "abi_version", "struct_size", "family")
)
def test_inconsistent_native_publication_is_not_metadata_fallback(
    library: typing.Any, field: str
) -> None:
    def lookup(name: bytes, output: typing.Any) -> int:
        status = library.generativeqc_method_from_name(name, output)
        if field == "lookup-id":
            ctypes.cast(
                output, ctypes.POINTER(ctypes.c_int32)
            ).contents.value = _native.METHOD_UHF
        return status

    def query(method_id: int, output: typing.Any) -> int:
        status = library.generativeqc_method_get_capabilities(method_id, output)
        record = ctypes.cast(
            output, ctypes.POINTER(_native.MethodCapabilitiesDescriptor)
        ).contents
        if field == "method":
            record.method = _native.METHOD_UHF
        elif field == "abi_version":
            record.abi_version += 1
        elif field == "struct_size":
            record.struct_size -= 1
        elif field == "family":
            record.family = -1
        return status

    class InconsistentLibrary:
        generativeqc_method_from_name = Function(lookup)
        generativeqc_method_get_capabilities = Function(query)

        def __getattr__(self, name: str) -> typing.Any:
            return getattr(library, name)

    with pytest.raises(RuntimeError, match="disagrees|inconsistent"):
        capabilities(InconsistentLibrary(), "rhf", _native.METHOD_RHF)
