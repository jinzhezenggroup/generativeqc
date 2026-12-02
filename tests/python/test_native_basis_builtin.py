"""Built-in materialization ownership, full-record identity and explicit custom data."""

import ctypes
import typing
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Atom, Calculator, _basis_builtin, _model_resolution, _native
from generativeqc._model_resolution import _named_basis_record
from generativeqc.basis import BasisSet
from generativeqc.resources_hf import hf_resource_request


@pytest.fixture
def native_context() -> typing.Iterator[tuple[typing.Any, ctypes.c_void_p]]:
    library = _native.load_library(device="cpu")
    if not hasattr(library, "generativeqc_system_create_builtin_basis_v1"):
        pytest.skip("requires the installed native built-in basis protocol")
    descriptor = _native.ContextDescriptor(
        ctypes.sizeof(_native.ContextDescriptor), _native.ABI_VERSION, 0, 0
    )
    context = ctypes.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ctypes.byref(descriptor), ctypes.byref(context)
        ),
    )
    try:
        yield library, context
    finally:
        library.generativeqc_context_destroy(context)


def test_calculator_resolves_orbital_and_auxiliary_aliases(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the selected catalog's records for both named basis roles."""
    library, _ = native_context
    if not hasattr(library, "generativeqc_builtin_basis_record_query_v1"):
        pytest.skip("requires the selected library's basis record query")
    expected = Calculator(
        basis="sto-3g", auxiliary_basis="def2-svp", density_fitting="cpu"
    )

    _disable_portable_basis_pack(monkeypatch)
    calculator = Calculator(
        basis="STO_3G", auxiliary_basis="DEF2_SVP", density_fitting="cpu"
    )
    atoms = [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    assert calculator.basis_metadata(atoms) == expected.basis_metadata(atoms)
    assert calculator.singlepoint(atoms).energy == expected.singlepoint(atoms).energy
    with pytest.raises(NotImplementedError, match="bundled basis.*unavailable"):
        Calculator(basis="not-a-bundled-basis")


def test_builtin_selector_refuses_incomplete_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old selected catalog cannot retry through package metadata."""
    _disable_portable_basis_pack(monkeypatch)
    with pytest.raises(RuntimeError, match="lacks the built-in basis protocol"):
        _basis_builtin.resolve_record(SimpleNamespace(), "STO_3G", "cartesian")
    old_library = SimpleNamespace(
        generativeqc_builtin_basis_resolve_name_v1=lambda *_args: b"sto-3g",
        generativeqc_bundled_basis_catalog_sha256=lambda: b"0" * 64,
    )
    with pytest.raises(
        RuntimeError, match="generativeqc_builtin_basis_record_query_v1"
    ):
        _basis_builtin.resolve_record(old_library, "sto-3g", "cartesian")
    old_library.generativeqc_builtin_basis_record_query_v1 = object()
    old_library.generativeqc_bundled_basis_catalog_sha256 = lambda: b"invalid"
    with pytest.raises(RuntimeError, match="no source-pack checksum"):
        _basis_builtin.resolve_record(old_library, "sto-3g", "cartesian")


def _disable_portable_basis_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_pack(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError(
            "installed basis record selection reopened the portable pack"
        )

    monkeypatch.setattr(_model_resolution, "_basis_pack", forbidden_pack)
    monkeypatch.setattr(_model_resolution, "_named_basis_record", forbidden_pack)


def test_hf_resource_alias_uses_installed_catalog_without_python_metadata(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, _ = native_context
    expected = _named_basis_record("sto-3g", "cartesian")
    _disable_portable_basis_pack(monkeypatch)
    native_record = _basis_builtin.resolve_record(library, "STO_3G", "cartesian")
    assert native_record.identity == expected.identity
    assert (
        native_record.provenance.checksum
        == library.generativeqc_bundled_basis_catalog_sha256().decode("ascii")
    )

    atoms = [[("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]]
    alias = hf_resource_request(atoms, basis="STO_3G", library=library)
    explicit = hf_resource_request(atoms, basis=expected, library=library)
    assert alias.identity == explicit.identity
    assert alias.candidates == explicit.candidates


def test_ks_resource_alias_uses_installed_catalog_without_python_metadata(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep KS basis metadata tied to the selected library's canonical pack."""
    from generativeqc.resources_ks import ks_resource_request

    library, _ = native_context
    canonical_record = _named_basis_record("sto-3g", "cartesian")
    _disable_portable_basis_pack(monkeypatch)
    atoms = [[("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]]
    alias = ks_resource_request(
        atoms, method="pbe-rks", basis="STO_3G", backend="cpu", library=library
    )
    canonical = ks_resource_request(
        atoms,
        method="pbe-rks",
        basis=canonical_record,
        backend="cpu",
        library=library,
    )
    assert alias.identity == canonical.identity
    assert alias.candidates == canonical.candidates


@pytest.mark.parametrize(
    ("library", "error_type", "message"),
    (
        (
            SimpleNamespace(generativeqc_builtin_basis_resolve_name_v1=lambda *_: None),
            NotImplementedError,
            "bundled basis.*unavailable",
        ),
        (
            SimpleNamespace(generativeqc_builtin_basis_query_v1=object()),
            RuntimeError,
            "lacks the built-in basis protocol",
        ),
    ),
)
def test_ks_resource_catalog_refusal_never_retries_python(
    monkeypatch: pytest.MonkeyPatch,
    library: typing.Any,
    error_type: type[Exception],
    message: str,
) -> None:
    """An advertised catalog owns both selector misses and ABI completeness."""
    from generativeqc.resources_ks import ks_resource_request

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("KS catalog refusal retried Python basis metadata")

    monkeypatch.setattr(_model_resolution, "_named_basis_record", forbidden)
    with pytest.raises(error_type, match=message):
        ks_resource_request(
            [[("H", (0, 0, 0))]],
            method="pbe-rks",
            basis="not-a-bundled-basis",
            backend="cpu",
            library=library,
        )


def test_ks_resource_explicit_basis_keeps_caller_owned_data(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit same-name records do not become catalog selectors."""
    from generativeqc.resources_ks import ks_resource_request

    library, _ = native_context
    explicit = changed_record()

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("explicit KS basis selected the built-in catalog")

    monkeypatch.setattr(_basis_builtin, "resolve_record", forbidden)
    request = ks_resource_request(
        [[("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]],
        method="pbe-rks",
        basis=explicit,
        backend="cpu",
        library=library,
    )
    assert request.candidates


def test_prepared_ks_builtin_basis_matches_explicit_record_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared PBE uses native catalog creation without changing custom data."""
    builtin = Calculator(
        method="pbe-rks", basis="STO_3G", device="cpu", initial_guess=None
    )
    record = _named_basis_record("sto-3g", "cartesian")
    explicit_record = replace(
        record,
        provenance=replace(record.provenance, source="explicit test record"),
    )
    explicit = Calculator(
        method="pbe-rks", basis=explicit_record, device="cpu", initial_guess=None
    )
    original_create = _basis_builtin.create_system
    created = []

    def observe_create(*args: typing.Any, **kwargs: typing.Any) -> ctypes.c_void_p:
        created.append(args[2].name)
        return original_create(*args, **kwargs)

    monkeypatch.setattr(_basis_builtin, "create_system", observe_create)
    atoms = [[("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]]
    with builtin.prepare_batch(atoms) as builtin_batch:
        builtin_result = builtin_batch.execute(strict=True).items[0]
    assert created == ["sto-3g"]

    with explicit.prepare_batch(atoms) as explicit_batch:
        explicit_result = explicit_batch.execute(strict=True).items[0]
    assert created == ["sto-3g"]
    assert builtin_result.energy == explicit_result.energy
    assert (
        builtin_result.basis_metadata["orbital"]["mathematical_identity"]
        == explicit_result.basis_metadata["orbital"]["mathematical_identity"]
    )


def test_hf_resource_native_basis_refusal_is_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = SimpleNamespace(
        generativeqc_builtin_basis_query_v1=object(),
        generativeqc_builtin_basis_resolve_name_v1=lambda *_args: None,
    )

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("native catalog refusal retried Python basis metadata")

    monkeypatch.setattr(_model_resolution, "_named_basis_record", forbidden)
    with pytest.raises(NotImplementedError, match="bundled basis.*unavailable"):
        hf_resource_request([[("H", (0, 0, 0))]], basis="not-bundled", library=library)


def test_hf_resource_partial_native_catalog_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = SimpleNamespace(generativeqc_builtin_basis_query_v1=object())

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("partial catalog retried Python basis metadata")

    monkeypatch.setattr(_model_resolution, "_named_basis_record", forbidden)
    with pytest.raises(RuntimeError, match="lacks the built-in basis protocol"):
        hf_resource_request([[("H", (0, 0, 0))]], basis="sto-3g", library=library)


def test_hf_resource_explicit_basis_keeps_caller_owned_data(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, _ = native_context
    explicit = changed_record()

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("explicit basis selected the built-in catalog")

    monkeypatch.setattr(_basis_builtin, "resolve_record", forbidden)
    hf_resource_request(
        [[("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]],
        basis=explicit,
        library=library,
    )


def overlap(
    library: typing.Any, context: typing.Any, system: typing.Any, size: int
) -> np.ndarray:
    output = np.empty((size, size), dtype=np.float64)
    function = library.generativeqc_system_cross_overlap_cpu
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]
    function.restype = ctypes.c_int
    _native.check(
        library,
        function(
            context,
            system,
            system,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            output.size,
        ),
        context=context,
    )
    return output


@pytest.mark.parametrize("name", ("sto-3g", "def2-svp", "def2-tzvp"))
@pytest.mark.parametrize("representation", ("cartesian", "spherical"))
def test_native_system_avoids_python_primitive_materialization(
    native_context: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    representation: str,
) -> None:
    library, context = native_context
    calculator = Calculator(basis=name, basis_representation=representation)
    atoms = [
        Atom.from_value(value)
        for value in [("O", (0, 0, 0)), ("H", (0, -1.4, 1.1)), ("H", (0, 1.4, 1.1))]
    ]
    shells = calculator._basis.shells_for(atoms)
    size = sum(
        2 * shell.angular_momentum + 1
        if representation == "spherical"
        else (shell.angular_momentum + 1) * (shell.angular_momentum + 2) // 2
        for shell in shells
    )
    explicit = Calculator(basis=shells, basis_representation=representation)
    reference = explicit._create_native_system(context, atoms, 0, 1)
    try:
        expected = overlap(library, context, reference, size)
    finally:
        library.generativeqc_system_destroy(reference)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError(
            "native built-in materialization retried Python primitives"
        )

    monkeypatch.setattr(BasisSet, "shells_for", forbidden)
    actual = calculator._create_native_system(context, atoms, 0, 1)
    try:
        np.testing.assert_allclose(
            overlap(library, context, actual, size), expected, atol=2e-14, rtol=0
        )
    finally:
        library.generativeqc_system_destroy(actual)


def changed_record() -> BasisSet:
    original = _named_basis_record("sto-3g", "cartesian")
    first = original.elements[0]
    shell = first.shells[0]
    modified = replace(shell, exponents=("2", *shell.exponents[1:]))
    return replace(
        original,
        elements=(
            replace(first, shells=(modified, *first.shells[1:])),
            *original.elements[1:],
        ),
    )


def test_custom_same_name_never_selects_catalog() -> None:
    original = _named_basis_record("sto-3g", "cartesian")
    custom = changed_record()
    assert original.name == custom.name and original.identity != custom.identity
    assert _basis_builtin.is_catalog_record(original)
    assert not _basis_builtin.is_catalog_record(custom)


@pytest.mark.parametrize(
    "missing",
    (
        "generativeqc_builtin_basis_query_v1",
        "generativeqc_system_create_builtin_basis_v1",
    ),
)
def test_missing_catalog_symbol_cannot_route_to_other_constructor(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    library, context = native_context
    calculator = Calculator(basis="sto-3g")

    class IncompleteLibrary:
        def __getattr__(self, name: str) -> typing.Any:
            if name == missing:
                raise AttributeError(name)
            if name in {
                "generativeqc_system_create",
                "generativeqc_system_create_bundled",
                "generativeqc_system_create_basis_template_v1",
            }:
                raise AssertionError(
                    "catalog ABI mismatch selected another constructor"
                )
            return getattr(library, name)

    monkeypatch.setattr(calculator, "_library", IncompleteLibrary())
    with pytest.raises(RuntimeError, match=missing):
        calculator._create_native_system(
            context, [Atom.from_value(("H", (0, 0, 0)))], 0, 2
        )


def test_custom_execution_preserves_actual_basis_data(
    native_context: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library, context = native_context
    atoms = [Atom.from_value(("H", (0, 0, distance))) for distance in (-0.7, 0.7)]
    original = _named_basis_record("sto-3g", "cartesian")
    calculator = Calculator(basis=original)
    reference = calculator._create_native_system(context, atoms, 0, 1)
    try:
        expected = overlap(library, context, reference, 2)
    finally:
        library.generativeqc_system_destroy(reference)

    class CompatibilityLibrary:
        def __getattr__(self, name: str) -> typing.Any:
            if name in {
                "generativeqc_builtin_basis_query_v1",
                "generativeqc_system_create_builtin_basis_v1",
            }:
                raise AssertionError("a custom record selected built-in table data")
            return getattr(library, name)

    calculator = Calculator(basis=changed_record())
    monkeypatch.setattr(calculator, "_library", CompatibilityLibrary())
    system = calculator._create_native_system(context, atoms, 0, 1)
    try:
        actual = overlap(library, context, system, 2)
        assert abs(actual[0, 1] - expected[0, 1]) > 1e-5
    finally:
        library.generativeqc_system_destroy(system)


@pytest.mark.parametrize("publication", ("checksum", "abi-version", "canonical-name"))
def test_inconsistent_native_provenance_never_retries(
    native_context: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    publication: str,
) -> None:
    library, context = native_context
    calculator = Calculator(basis="sto-3g")

    class CorruptQuery:
        def __call__(self, descriptor: typing.Any, output: typing.Any) -> int:
            status = library.generativeqc_builtin_basis_query_v1(descriptor, output)
            capacity = ctypes.cast(
                output, ctypes.POINTER(_basis_builtin.Capacity)
            ).contents
            if publication == "checksum":
                capacity.pack_checksum = b"x" * 64
            elif publication == "abi-version":
                capacity.abi_version += 1
            else:
                capacity.canonical_name = b"def2-svp"
            return status

    class SelectedLibrary:
        generativeqc_builtin_basis_query_v1 = CorruptQuery()

        def __getattr__(self, name: str) -> typing.Any:
            return getattr(library, name)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("provenance refusal retried Python basis materialization")

    monkeypatch.setattr(calculator, "_library", SelectedLibrary())
    monkeypatch.setattr(BasisSet, "shells_for", forbidden)
    with pytest.raises(RuntimeError, match="inconsistent provenance"):
        calculator._create_native_system(
            context, [Atom.from_value(("H", (0, 0, 0)))], 0, 2
        )


def test_correlation_auxiliary_retains_scoped_bridge(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, context = native_context
    calculator = Calculator(basis="sto-3g")
    atoms = [Atom.from_value(("H", (0, 0, 0)))]
    auxiliary = _named_basis_record("sto-3g", "cartesian")
    monkeypatch.setattr(calculator, "_density_fitting_backend", lambda: "cuda")
    monkeypatch.setattr(
        calculator, "_density_fitting_mode", _native.DENSITY_FITTING_CORRELATION_CUDA
    )
    assert calculator._auxiliary_basis_consumer("df_metric") == "correlation_df"

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("correlation auxiliary used generic admission")

    seen_roles: list[int] = []

    class ScopedLibrary:
        def __getattr__(self, name: str) -> typing.Any:
            if name in {
                "generativeqc_system_create_builtin_basis_v1",
                "generativeqc_system_create",
                "generativeqc_correlation_auxiliary_system_create_v1",
            }:
                return forbidden
            if name == "generativeqc_system_create_builtin_auxiliary_v1":
                target = getattr(library, name)

                def traced(
                    ctx: typing.Any, desc: typing.Any, role: int, out: typing.Any
                ) -> int:
                    seen_roles.append(int(role))
                    return target(ctx, desc, role, out)

                return traced
            return getattr(library, name)

    monkeypatch.setattr(calculator, "_library", ScopedLibrary())
    system = calculator._create_native_system(context, atoms, 0, 2, basis=auxiliary)
    assert seen_roles == [_native.AUXILIARY_ROLE_CORRELATION]
    try:
        np.testing.assert_allclose(
            overlap(library, context, system, 1), [[1]], atol=2e-14, rtol=0
        )
    finally:
        library.generativeqc_system_destroy(system)


@pytest.mark.parametrize("stage", ("query", "create"))
def test_selected_native_failure_never_retries_python(
    native_context: typing.Any, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    library, context = native_context
    calculator = Calculator(basis="sto-3g")
    atoms = [Atom.from_value(("H", (0, 0, 0)))]

    class FailedFunction:
        def __call__(self, *args: typing.Any) -> int:
            return _native.STATUS_NUMERICAL_FAILURE

    class SelectedLibrary:
        def __getattr__(self, name: str) -> typing.Any:
            if (
                name
                == {
                    "query": "generativeqc_builtin_basis_query_v1",
                    "create": "generativeqc_system_create_builtin_basis_v1",
                }[stage]
            ):
                return FailedFunction()
            return getattr(library, name)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("selected native failure retried Python basis data")

    monkeypatch.setattr(calculator, "_library", SelectedLibrary())
    monkeypatch.setattr(BasisSet, "shells_for", forbidden)
    with pytest.raises(RuntimeError, match="GENERATIVEQC error 5"):
        calculator._create_native_system(context, atoms, 0, 2)


def test_native_budget_refusal_keeps_context_usable(native_context: typing.Any) -> None:
    library, context = native_context
    record = _named_basis_record("sto-3g", "cartesian")
    atoms = [Atom.from_value(("H", (0, 0, 0)))]
    with pytest.raises(RuntimeError, match="GENERATIVEQC error 7"):
        _basis_builtin.create_system(
            library, context, record, atoms, 0, 2, maximum_expansion_bytes=1
        )
    system = _basis_builtin.create_system(library, context, record, atoms, 0, 2)
    try:
        np.testing.assert_allclose(
            overlap(library, context, system, 1), [[1]], atol=2e-14, rtol=0
        )
    finally:
        library.generativeqc_system_destroy(system)


def test_offline_basis_stays_native_free(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _named_basis_record("sto-3g", "cartesian")

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("offline basis expansion loaded native execution")

    monkeypatch.setattr(_native, "load_library", forbidden)
    assert len(record.shells_for([Atom.from_value(("H", (0, 0, 0)))])) == 1


@pytest.mark.parametrize(
    "role",
    (
        _native.AUXILIARY_ROLE_CORRELATION,
        _native.AUXILIARY_ROLE_KS,
        _native.AUXILIARY_ROLE_SCF,
    ),
)
def test_builtin_auxiliary_roles_expand_natively_and_reject_invalid_role(
    native_context: typing.Any,
    role: int,
) -> None:
    """Role-aware builtin auxiliary creation expands natively and enforces role bounds."""
    library, context = native_context
    assert _basis_builtin.has_auxiliary_create(library)
    record = _named_basis_record("def2-tzvp", "spherical")
    atoms = [
        Atom.from_value(value)
        for value in [("O", (0, 0, 0)), ("H", (0, -1.4, 1.1)), ("H", (0, 1.4, 1.1))]
    ]
    system = _basis_builtin.create_system(
        library, context, record, atoms, 0, 1, auxiliary_role=role
    )
    try:
        assert system.value
        # Source-only auxiliary handles remain forbidden as orbital bases.
        calc = Calculator(
            method="rhf", basis="sto-3g", device="cpu", initial_guess=None
        )
        method_desc = calc._method_descriptor(None)
        plan = ctypes.c_void_p()
        status = library.generativeqc_calculation_prepare(
            context, system, ctypes.byref(method_desc), ctypes.byref(plan)
        )
        assert status == _native.STATUS_NOT_IMPLEMENTED and not plan.value
    finally:
        library.generativeqc_system_destroy(system)

    # Unknown role must fail closed with INVALID_ARGUMENT without creating a system.
    with pytest.raises(RuntimeError, match="GENERATIVEQC error 1"):
        _basis_builtin.create_system(
            library, context, record, atoms, 0, 1, auxiliary_role=99
        )


def test_calculator_fitted_auxiliary_avoids_python_shell_expansion(
    native_context: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DF calculators expand built-in auxiliary bases natively without Python shell lists."""
    library, context = native_context
    calc = Calculator(
        method="rhf",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cpu",
        density_fitting="cpu",
    )
    atoms = [
        Atom.from_value(("H", (0.0, 0.0, 0.0))),
        Atom.from_value(("H", (0.0, 0.0, 1.4))),
    ]

    class NoRawAuxiliary:
        def __getattr__(self, name: str) -> typing.Any:
            if name in {
                "generativeqc_correlation_auxiliary_system_create_v1",
                "generativeqc_ks_auxiliary_system_create_v1",
                "generativeqc_scf_auxiliary_system_create_v1",
            }:
                raise AssertionError(
                    f"built-in auxiliary used raw shell descriptor path {name}"
                )
            return getattr(library, name)

    monkeypatch.setattr(calc, "_library", NoRawAuxiliary())
    with monkeypatch.context() as patch:
        patch.setattr(
            calc,
            "_shells_for_atoms",
            lambda *_a, **_k: pytest.fail(
                "fitted calculator expanded built-in auxiliary basis in Python"
            ),
        )
        aux_handle = calc._create_native_system(
            context, atoms, 0, 1, basis=calc._auxiliary_basis
        )
        library.generativeqc_system_destroy(aux_handle)

    result = calc.singlepoint(
        [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
        properties=("energy", "forces"),
    )
    assert result.converged
    assert np.isfinite(result.forces).all()
