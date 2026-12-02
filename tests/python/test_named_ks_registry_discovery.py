"""Installed named registry selection is independent of compiler graph resolution."""

from __future__ import annotations

import ctypes
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generativeqc import _native, ks, method_capabilities
from generativeqc._generated_methods import COMPOSITE_METHOD_ALIASES, METHOD_NAME_TO_ID
from generativeqc._named_ks import registry_carrier

from tools.generate_cli_method_catalog import rows, selector_aliases

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def uncached_registry() -> Iterator[None]:
    """Exercise registry discovery, rather than a cached presentation record."""
    method_capabilities.cache_clear()
    yield
    method_capabilities.cache_clear()


@pytest.fixture
def library() -> ctypes.CDLL:
    return _native.load_library(device="cpu")


def test_native_catalog_preserves_compiler_carrier_projection(
    library: ctypes.CDLL,
) -> None:
    catalog = rows()
    by_name = {item.name: item for item in catalog}
    for name, row in (
        *by_name.items(),
        *((alias, by_name[target]) for alias, target in selector_aliases(catalog)),
    ):
        if (
            (not row.cpu and not row.cuda)
            or (row.bound_basis and name.startswith("libxc"))
            or ks.parse_automatic_libxc_selector(name)
        ):
            assert registry_carrier(library, name) is None, name
            continue
        if name in METHOD_NAME_TO_ID:
            continue
        if name in COMPOSITE_METHOD_ALIASES:
            _, spin = COMPOSITE_METHOD_ALIASES[name]
            carrier = "r2scan-uks" if spin == "polarized" else "r2scan-rks"
        else:
            carrier = ks.native_dft_carrier(name)
        assert registry_carrier(library, name) == METHOD_NAME_TO_ID[carrier], name


@pytest.mark.parametrize(
    "selector, carrier",
    [
        ("PBEH-RKS", "pbe-rks"),
        ("B3LYP-UKS", "pbe-uks"),
        ("Libxc-RKS: PBE0 ", "pbe-rks"),
        ("b3lyp-d3(bj)-rks", "pbe-rks"),
        ("pbe-d4(bj-eeq-atm)-rks", "pbe-d4-rks"),
        ("r2scan-d4(bj-eeq-atm)-uks", "r2scan-uks"),
        ("r2scan-3c", "r2scan-rks"),
        ("r2scan-3c-uks", "r2scan-uks"),
    ],
)
def test_public_query_does_not_resolve_a_compiler_graph(
    monkeypatch: pytest.MonkeyPatch, selector: str, carrier: str
) -> None:
    expected = method_capabilities(carrier)

    def forbidden(*_args: Any) -> None:
        pytest.fail("named registry hit entered compiler graph resolution")

    monkeypatch.setattr(ks, "_PUBLIC_DFT_IDENTIFIERS", {})
    monkeypatch.setattr("generativeqc_compiler.method.resolve_bulk_ks", forbidden)
    monkeypatch.setattr(ks, "native_dft_carrier", forbidden)
    monkeypatch.setattr(ks, "resolve_method", forbidden)
    assert method_capabilities(selector) == replace(expected, method=selector.lower())


def test_calculator_binds_catalog_libxc_alias_without_offline_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authenticated alias owns its graph, including with explicit options."""
    from generativeqc import Calculator, GridSpec, KsOptions
    from generativeqc_compiler.dft.grid import MolecularGrid
    from generativeqc_compiler.method import resolve_method

    expected = resolve_method("PBE0")
    wrong_graph = resolve_method("PBE")
    grid_spec = GridSpec(32, 10, 20)
    selector = {"method": "libxc-rks:PBE0", "basis": "sto-3g", "device": "cpu"}

    class CompilerIndex:
        def __contains__(self, _name: str) -> bool:
            pytest.fail("catalog-backed alias queried the offline selector index")

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("catalog-backed alias re-resolved its scientific graph")

    monkeypatch.setattr(ks, "_PUBLIC_DFT_IDENTIFIERS", CompilerIndex())
    monkeypatch.setattr(ks, "resolve_ks_method", forbidden)
    monkeypatch.setattr(ks, "functional", forbidden)
    monkeypatch.setattr("generativeqc_compiler.method.resolve_bulk_ks", forbidden)
    calculator = Calculator(**selector, ks_options=KsOptions(grid=grid_spec))
    assert calculator.method_ir.identity == expected.identity
    assert calculator.ks_options.grid == grid_spec
    with pytest.raises(ValueError, match="owns its KS composition"):
        Calculator(**selector, ks_options=KsOptions(composition=wrong_graph))

    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, gto

    pyscf.lib.num_threads(1)
    atoms = [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    explicit = MolecularGrid(atoms, spec=grid_spec).explicit()
    mol = gto.M(atom=atoms, basis="sto-3g", unit="Bohr", cart=True, verbose=0)
    reference = dft.RKS(mol, xc="PBE0")
    reference.grids.coords = np.asarray(explicit.points)
    reference.grids.weights = np.asarray(explicit.weights)
    reference.small_rho_cutoff = 0
    reference.conv_tol = 1e-12
    reference.kernel()
    actual = calculator.singlepoint(atoms, properties=("energy",))
    assert actual.converged and reference.converged
    assert actual.executed_backend == "cpu_reference"
    assert actual.energy == pytest.approx(reference.e_tot, abs=1e-8, rel=0)


@pytest.mark.parametrize(
    "selector",
    [
        "lda-rks",
        "lda-uks",
        "pbe-rks",
        "pbe-uks",
        "bp86-rks",
        "blyp-rks",
        "pw91-rks",
        "r2scan-rks",
        "r2scan-uks",
        "b3lyp-d3(bj)-rks",
    ],
)
def test_native_calculator_projects_default_functional_from_catalog_graph(
    library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
) -> None:
    """Selected graph data owns the default functional and correction identity."""
    from generativeqc import Calculator, ks
    from generativeqc._named_ks import resolve_named_model
    from generativeqc_compiler.dft.grid import GridPolicy

    native_model = resolve_named_model(library, selector, _native.BACKEND_CPU_REFERENCE)
    assert native_model is not None
    graph_functional = next(
        primitive.functional
        for primitive in native_model.graph.primitives
        if isinstance(primitive, ks.SemilocalXCPrimitive)
    )
    _, expected = ks.resolve_ks_method(selector)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("selected native KS graph re-entered compiler functional lookup")

    monkeypatch.setattr(ks, "functional", forbidden)
    monkeypatch.setattr(ks, "resolve_ks_method", forbidden)
    monkeypatch.setattr(GridPolicy, "resolve", forbidden)
    calculator = Calculator(method=selector, basis="sto-3g", initial_guess=None)

    assert calculator.ks_options.functional == expected
    assert calculator.ks_options.functional.spin == graph_functional.spin
    assert dict(calculator.ks_options.functional.components) == dict(
        graph_functional.components
    )
    if selector == "b3lyp-d3(bj)-rks":
        assert calculator._dispersion_method_ir.identity == native_model.graph.identity
        assert calculator.ks_options.method_ir.identity != native_model.graph.identity
    else:
        assert calculator.method_ir.identity == native_model.graph.identity
    if selector == "pbe-rks":
        result = calculator.singlepoint(
            [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))],
            properties=("energy",),
        )
        assert result.converged
        assert result.executed_backend == "cpu_reference"


def test_native_catalog_default_projection_preserves_explicit_composition(
    library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit compiler MethodIR remains an option, not a native default."""
    from generativeqc import Calculator, KsOptions, _named_ks
    from generativeqc_compiler.method import resolve_method

    resolve_named_model = _named_ks.resolve_named_model
    native_model = resolve_named_model(
        library, "pbe-rks", _native.BACKEND_CPU_REFERENCE
    )
    explicit = resolve_method("PBE0")
    assert native_model is not None
    selected_models: list[Any] = []

    def record_selection(
        selected_library: ctypes.CDLL, selector: str, backend: int
    ) -> Any:
        selected = resolve_named_model(selected_library, selector, backend)
        selected_models.append(selected)
        return selected

    monkeypatch.setattr(_named_ks, "resolve_named_model", record_selection)

    calculator = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        ks_options=KsOptions(composition=explicit),
        initial_guess=None,
    )

    assert selected_models
    assert selected_models[0] is not None
    assert selected_models[0].graph.identity == native_model.graph.identity
    assert calculator.method_ir.identity == explicit.identity
    assert calculator.ks_options.method_ir.identity == explicit.identity


def test_native_libxc_catalog_miss_retains_dynamic_compiler_boundary(
    library: ctypes.CDLL,
) -> None:
    """A noncatalog Libxc registration remains a compiler-owned dynamic input."""
    assert registry_carrier(library, "libxc:gga_x_apbe") is None
    assert ks.parse_automatic_libxc_selector(
        "libxc:GGA_X_APBE", native_library=library
    ) == ("GGA_X_APBE", "unpolarized")
    with pytest.raises(RuntimeError, match="lacks the named KS registry"):
        ks.parse_automatic_libxc_selector(
            "libxc-rks:PBE0", native_library=SimpleNamespace()
        )


def test_catalog_miss_keeps_unsupported_composite_and_unknown_name_contract(
    library: ctypes.CDLL,
) -> None:
    name = "libxc:r2scan-3c"
    assert registry_carrier(library, name) is None
    assert ks.parse_automatic_libxc_selector(name, native_library=library) is None
    with pytest.raises(NotImplementedError, match="electronic projection"):
        method_capabilities(name)
    with pytest.raises(ValueError, match="unknown method"):
        method_capabilities("no-such-functional-rks")


def test_cuda_calculator_resolves_named_identity_from_selected_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import Calculator, _named_ks
    from generativeqc._named_ks import (
        CorrectionRole,
        NamedExecutionPolicy,
        _CatalogBindingV3,
    )
    from generativeqc_compiler.method import resolve_method
    from generativeqc_compiler.method.named_ks_graph import encode_named_ks_graph

    from tools.generativeqc_validation.native_registry_stub import install_registry_stub

    graph = resolve_method("PBE", spin="unpolarized")
    identifier = graph.identifier.encode("utf-8")
    identity = graph.identity.encode("ascii")
    selected_backends: list[int] = []
    graph_data = encode_named_ks_graph(graph).encode("ascii")
    graph_storage = ctypes.create_string_buffer(graph_data)
    manifest = graph.manifest_identity.encode("ascii")
    policy = NamedExecutionPolicy(3, -1, ks.SCF_DOMAIN, False)

    def lookup(
        selector: bytes, selector_size: int, backend: int, output: object
    ) -> int:
        assert selector[:selector_size] == b"pbe-rks"
        selected_backends.append(backend)
        binding = ctypes.cast(output, ctypes.POINTER(_CatalogBindingV3)).contents
        binding.identifier = identifier
        binding.identity = identity
        binding.spin = 1
        binding.correction_role = CorrectionRole.NONE
        binding.facade_carrier = _native.METHOD_PBE_RKS
        binding.graph_data = ctypes.addressof(graph_storage)
        binding.graph_size = len(graph_data)
        binding.manifest_identity = manifest
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(generativeqc_ks_catalog_lookup_v3=lookup)
    install_registry_stub(library, frozenset({"energy"}))
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)

    def compiler_selector_fallback(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("native CUDA catalog hit used the compiler selector resolver")

    def cpu_execution_policy(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("CUDA identity lookup used the CPU execution-policy ABI")

    class ReachedKsResolution(Exception):
        pass

    def stop_after_catalog(*_args: Any, **_kwargs: Any) -> None:
        assert _kwargs["_named_graph"].identity == graph.identity
        assert _kwargs["_named_policy"] is policy
        raise ReachedKsResolution

    monkeypatch.setattr(ks, "resolve_ks_method", compiler_selector_fallback)
    monkeypatch.setattr(_named_ks, "select_execution_policy", cpu_execution_policy)
    monkeypatch.setattr(_named_ks, "select_cuda_execution_policy", lambda *args: policy)
    monkeypatch.setattr(ks, "resolve_ks_options", stop_after_catalog)
    with pytest.raises(ReachedKsResolution):
        Calculator(method="pbe-rks", basis="sto-3g", device="cuda")

    assert selected_backends == [_native.BACKEND_CUDA]


def test_cuda_catalog_bound_composite_preserves_methodir_endpoint() -> None:
    """Catalog identity does not change the constructor or execution boundaries."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an allocated CUDA device")
    assert os.environ.get("SLURM_JOB_ID")

    from generativeqc import Calculator, GridSpec, KsOptions, ResourceBudget
    from generativeqc_compiler.method import resolve_method

    options = {
        "device": "cuda",
        "initial_guess": None,
        "ks_options": KsOptions(grid=GridSpec(8, 4, 8)),
    }
    atoms = [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    budget = ResourceBudget(host_bytes=1 << 30, device_bytes=1 << 30)
    named = Calculator(method="r2scan-3c", **options)
    explicit = Calculator(method=resolve_method("R2SCAN-3c"), **options)
    # A canonical bound graph passes the constructor's correction-shape gate;
    # the per-geometry execution budget is a separate capability.
    budgeted = Calculator(method="r2scan-3c", resource_budget=budget, **options)
    assert budgeted.method_ir.identity == explicit.method_ir.identity
    actual = named.singlepoint(atoms, properties=("energy",))
    expected = explicit.singlepoint(atoms, properties=("energy",))
    assert actual.converged and expected.converged
    assert actual.executed_backend == expected.executed_backend == "cuda"
    assert actual.energy == pytest.approx(expected.energy, abs=2e-9, rel=0)


@pytest.mark.parametrize("failure", ["missing", "refusal", "non-dft-carrier"])
def test_native_error_is_not_a_catalog_miss(
    library: ctypes.CDLL, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    class SelectedLibrary:
        def __getattr__(self, name: str) -> Any:
            if name != "generativeqc_ks_catalog_registry_carrier_v1":
                return getattr(library, name)
            if failure == "missing":
                raise AttributeError(name)

            def query(_name: bytes, _length: int, carrier: Any) -> int:
                if failure == "refusal":
                    return _native.STATUS_NUMERICAL_FAILURE
                ctypes.cast(carrier, ctypes.POINTER(ctypes.c_int32))[0] = (
                    _native.METHOD_RHF
                )
                return _native.STATUS_SUCCESS

            return query

    def forbidden(*_args: Any) -> None:
        pytest.fail("native registry error entered compiler graph resolution")

    selected = SelectedLibrary()
    monkeypatch.setattr(_native, "load_library", lambda: selected)
    monkeypatch.setattr(ks, "native_dft_carrier", forbidden)
    with pytest.raises(
        RuntimeError, match="error 5|lacks the named KS|invalid carrier"
    ):
        method_capabilities("pbeh-rks")


def test_native_counted_selector_rejects_embedded_nul_without_publication(
    library: ctypes.CDLL,
) -> None:
    assert registry_carrier(library, "pbeh-rks") is not None
    query = library.generativeqc_ks_catalog_registry_carrier_v1
    name = b"pbeh-rks\0trailing"
    carrier = ctypes.c_int32(-1)
    assert (
        query(name, len(name), ctypes.byref(carrier)) == _native.STATUS_INVALID_ARGUMENT
    )
    assert carrier.value == -1
