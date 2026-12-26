"""Shared native catalog programs, immutable identities and explicit routes."""

import ctypes
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from generativeqc import Calculator, GridSpec, _native
from generativeqc.ks import KsOptions, native_ks_options, resolve_ks_options
from generativeqc_compiler.method import (
    ExactExchangePrimitive,
    compile_ks_execution_plan,
    resolve_method,
)
from generativeqc_compiler.method._generated_xc_aliases import METHOD_ALIASES
from generativeqc_compiler.method.bulk_ks import resolve_bulk_ks
from generativeqc_compiler.method.host_range_point import (
    registration_aliases as range_registration_aliases,
)
from generativeqc_compiler.method.spec import METHOD_CATALOG

from tools.generate_cli_method_catalog import rows


@pytest.mark.parametrize(
    "name",
    [
        "PBE-D3(BJ)",
        "PBE-D3(0)",
        "PBE-D3(BJ)-ATM",
        "PBE0-D4(BJ-EEQ-ATM)",
        "B3LYP-D4(BJ-EEQ-ATM)",
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_complete_native_composition_owns_correction_and_result_lifetime(
    library: Any,
    name: str,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from generativeqc import dispersion

    if device == "cuda":
        if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
            pytest.skip("requires a Slurm-allocated CUDA device")
        assert os.environ.get("SLURM_JOB_ID"), (
            "CUDA qualification must run through srun"
        )
    graph = resolve_method(name)
    atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
    calculator = Calculator(
        method=graph, device=device, ks_options=KsOptions(grid=GridSpec(8, 4, 8))
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("complete native program delegated correction execution to Python")

    monkeypatch.setattr(dispersion, "D3CorrectionBatch", forbidden)
    monkeypatch.setattr(dispersion, "D4CorrectionBatch", forbidden)
    with calculator.prepare_batch([atoms], warm_start=False) as batch:
        full = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert full.dispersion is not None and full.dispersion.gradient is not None
        assert batch.dispersion_diagnostic.method_ir_identity == graph.identity
        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.energy == pytest.approx(full.energy, abs=1e-12)
        assert energy.dispersion is not None and energy.dispersion.gradient is None
        assert energy.forces is None
        bad = batch.execute([np.full((2, 3), np.nan)], properties=("energy",)).items[0]
        assert not bad.succeeded and bad.dispersion is None
        # A failed replay must also revoke the separately queried receipt.
        query = library.generativeqc_ks_batch_dispersion_result_v1
        out = _native.D4BatchItemResultDescriptor(
            ctypes.sizeof(_native.D4BatchItemResultDescriptor), _native.ABI_VERSION
        )
        assert (
            query(batch._batch, 0, ctypes.byref(out)) == _native.STATUS_NOT_IMPLEMENTED
        )
        recovered = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        np.testing.assert_allclose(recovered.forces, full.forces, atol=1e-11, rtol=0)


def test_complete_native_budget_refusal_never_retries_external_owner(
    library: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import dispersion

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("a native capacity refusal retried external correction execution")

    monkeypatch.setattr(dispersion, "D3CorrectionBatch", forbidden)
    calculator = Calculator(
        method=resolve_method("PBE-D3(BJ)"),
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
        dispersion_memory_budget_bytes=1,
    )
    with pytest.raises(RuntimeError):
        calculator.singlepoint(
            [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))], properties=("energy",)
        )


@pytest.mark.parametrize(
    "name,electronic",
    [("PBE-D3(BJ)-ATM", "pbe-rks"), ("PBE0-D4(BJ-EEQ-ATM)", "pbe0-rks")],
)
def test_complete_native_triatomic_keeps_nonzero_atm(
    library: Any, name: str, electronic: str
) -> None:
    """Check parameter transport/composition where the three-body term is nonzero.

    Standalone correction providers have separate independent reference gates;
    here their full gradient must enter the native molecular endpoint once.
    """
    import numpy as np
    from generativeqc.dispersion import evaluate_d3_correction, evaluate_d4_correction

    numbers = [8, 1, 1]
    positions = np.array([(0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (-0.45, 1.75, 0.0)])
    atoms = list(zip(numbers, positions, strict=True))
    options = KsOptions(grid=GridSpec(12, 6, 12))
    plain = Calculator(method=electronic, ks_options=options).singlepoint(
        atoms, properties=("energy", "forces")
    )
    evaluate = evaluate_d4_correction if "D4" in name else evaluate_d3_correction
    correction = evaluate(name, numbers, positions)
    if "D4" in name:
        assert abs(correction.atm_energy) > 1e-12
    else:
        pair = evaluate_d3_correction("PBE-D3(BJ)", numbers, positions)
        assert abs(correction.energy - pair.energy) > 1e-12
    with Calculator(method=resolve_method(name), ks_options=options).prepare_batch(
        [atoms]
    ) as batch:
        complete = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert complete.dispersion.energy == pytest.approx(correction.energy, abs=2e-13)
        assert complete.energy == pytest.approx(
            plain.energy + correction.energy, abs=2e-11
        )
        np.testing.assert_allclose(
            complete.forces, plain.forces - correction.gradient, atol=3e-10, rtol=0
        )


@pytest.fixture(scope="module")
def library() -> Any:
    selected = _native.load_library()
    assert hasattr(selected, "generativeqc_ks_catalog_plan_v1")
    return selected


@pytest.mark.parametrize(
    ("selector", "identifier", "spin"),
    (
        ("lda-rks", "LDA_XC_PW", "unpolarized"),
        ("lda-uks", "LDA_XC_PW", "polarized"),
        ("pbe-rks", "PBE", "unpolarized"),
        ("pbe-uks", "PBE", "polarized"),
        ("libxc-rks:pbe0", "PBE0", "unpolarized"),
        ("r2scan-rks", "R2SCAN", "unpolarized"),
        ("r2scan-uks", "R2SCAN", "polarized"),
        ("pbe-d4-rks", "PBE-D4(BJ-EEQ-ATM)", "unpolarized"),
        ("wb97m-v", "WB97M-V", "unpolarized"),
        ("r2scan-3c", "R2SCAN-3c", "unpolarized"),
        ("pbeh-rks", "PBEH", "unpolarized"),
        ("b3lypg-uks", "B3LYPG", "polarized"),
        ("pbe-d3(bj)-uks", "PBE-D3(BJ)", "polarized"),
    ),
)
def test_cpu_constructor_binds_the_native_named_selector(
    library: Any,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    identifier: str,
    spin: str,
) -> None:
    from generativeqc import _named_ks, ks
    from generativeqc_compiler import method

    original = ks._public_dft_binding
    expected = resolve_method(identifier, spin=spin)

    def forbidden(requested: str) -> tuple[str, str]:
        assert requested != selector, "native selector retried Python alias discovery"
        return original(requested)

    def forbidden_resolve(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("cold native constructor called the Python named method resolver")

    monkeypatch.setattr(ks, "_public_dft_binding", forbidden)
    monkeypatch.setattr(method, "resolve_method", forbidden_resolve)
    _named_ks._resolve_authenticated_catalog_graph.cache_clear()
    calculator = Calculator(
        method=selector.upper(), ks_options=KsOptions(grid=GridSpec(8, 4, 8))
    )
    assert calculator.method_ir.identity == expected.identity
    assert calculator.method_ir.manifest_identity == expected.manifest_identity


@pytest.mark.parametrize("selector", ["pbeh-rks", "lda-rks", "pbe-rks", "r2scan-3c"])
def test_cpu_constructor_cannot_retry_a_native_identity_mismatch(
    library: Any, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    from generativeqc import _named_ks

    query = library.generativeqc_ks_catalog_lookup_v3

    def mismatched(*args: Any) -> int:
        status = query(*args)
        binding = ctypes.cast(args[-1], ctypes.POINTER(_named_ks._CatalogBindingV3))
        binding.contents.identity = b"0" * 64
        return status

    monkeypatch.setattr(_native, "load_library", lambda **kwargs: library)
    monkeypatch.setattr(library, "generativeqc_ks_catalog_lookup_v3", mismatched)
    with pytest.raises(RuntimeError, match="native KS catalog identity disagrees"):
        Calculator(method=selector)


@pytest.mark.parametrize(
    ("selector", "canonical"),
    [("pbeh-rks", "PBEH"), ("lda-rks", "LDA_XC_PW"), ("r2scan-3c", "R2SCAN-3c")],
)
def test_cpu_constructor_rejects_older_catalog(
    library: Any, monkeypatch: pytest.MonkeyPatch, selector: str, canonical: str
) -> None:
    class PreviousLibrary:
        def __getattr__(self, name: str) -> Any:
            if name in (
                "generativeqc_ks_catalog_lookup_v1",
                "generativeqc_ks_catalog_lookup_v2",
                "generativeqc_ks_catalog_lookup_v3",
            ):
                raise AttributeError(name)
            return getattr(library, name)

    monkeypatch.setattr(_native, "load_library", lambda **kwargs: PreviousLibrary())
    with pytest.raises(RuntimeError, match="generativeqc_ks_catalog_lookup_v3"):
        Calculator(method=selector)


@pytest.mark.parametrize(
    ("selector", "role", "carrier"),
    [
        ("pbe-rks", "NONE", "pbe-rks"),
        ("b3lyp-d3(bj)-rks", "DETACHED", "pbe-rks"),
        ("b3lyp-d4(bj-eeq-atm)-uks", "DETACHED", "pbe-uks"),
        ("pbe-d4-rks", "INTRINSIC", "pbe-d4-rks"),
        ("r2scan-3c", "BOUND", "r2scan-rks"),
    ],
)
def test_catalog_binds_the_facade_correction_role(
    library: Any, selector: str, role: str, carrier: str
) -> None:
    from generativeqc._named_ks import CorrectionRole, resolve_named_model

    binding = resolve_named_model(library, selector, _native.BACKEND_CPU_REFERENCE)
    assert binding is not None
    assert binding.correction_role is CorrectionRole[role]
    assert binding.facade_carrier == carrier


def test_native_named_identity_matches_catalog_without_compiler_resolution(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc._named_ks import native_named_model_identity

    expected = resolve_method("B3LYP-D3(BJ)", spin="unpolarized").identity

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("native named identity query constructed compiler MethodIR")

    monkeypatch.setattr("generativeqc_compiler.method.resolve_method", forbidden)
    assert (
        native_named_model_identity(
            library, "b3lyp-d3(bj)-rks", _native.BACKEND_CPU_REFERENCE
        )
        == expected
    )


@pytest.mark.parametrize(
    "backend", [_native.BACKEND_CPU_REFERENCE, _native.BACKEND_CUDA]
)
@pytest.mark.parametrize("spin", ["unpolarized", "polarized"])
def test_fitted_3c_admission_requires_the_bound_catalog_manifest(
    library: Any, monkeypatch: pytest.MonkeyPatch, backend: int, spin: str
) -> None:
    from generativeqc._named_ks import matches_bound_catalog_manifest

    graph = resolve_method("R2SCAN-3c", spin=spin)
    selector = "r2scan-3c-uks" if spin == "polarized" else "r2scan-3c-rks"
    changed_manifest = SimpleNamespace(
        identifier=graph.identifier,
        spin=graph.spin,
        identity=graph.identity,
        manifest_identity="f" * 64,
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("advertised manifest protocol fell back to Python resolution")

    def miss(*args: Any) -> int:
        return _native.STATUS_SUCCESS

    monkeypatch.setattr("generativeqc_compiler.method.resolve_method", forbidden)
    for selected, candidate, expected in (
        (library, graph, True),
        (library, changed_manifest, False),
        (SimpleNamespace(generativeqc_ks_catalog_lookup_v3=miss), graph, False),
    ):
        assert (
            matches_bound_catalog_manifest(
                selected, candidate, selector, backend, legacy_identifier="R2SCAN-3c"
            )
            is expected
        )


def test_native_named_identity_miss_and_missing_abi_are_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import _named_ks
    from generativeqc._named_ks import native_named_model_identity

    def miss(_selector: bytes, _size: int, _backend: int, output: Any) -> int:
        binding = ctypes.cast(
            output, ctypes.POINTER(_named_ks._CatalogBindingV2)
        ).contents
        binding.identifier = None
        binding.identity = None
        binding.spin = 0
        binding.correction_role = 0
        binding.facade_carrier = 0
        return _native.STATUS_SUCCESS

    selected = SimpleNamespace(generativeqc_ks_catalog_lookup_v2=miss)
    with pytest.raises(NotImplementedError, match="does not contain"):
        native_named_model_identity(
            selected, "b3lyp-d3(bj)-rks", _native.BACKEND_CPU_REFERENCE
        )

    with pytest.raises(RuntimeError, match="lacks the KS catalog lookup"):
        native_named_model_identity(
            SimpleNamespace(), "b3lyp-d3(bj)-rks", _native.BACKEND_CPU_REFERENCE
        )


def _v3_only_catalog(selector: str, graph: Any) -> Any:
    from generativeqc import _generated_methods, _named_ks
    from generativeqc._named_ks import CorrectionRole
    from generativeqc_compiler.method.named_ks_graph import encode_named_ks_graph

    expected_selector = selector.encode("utf-8")
    identifier = graph.identifier.encode("utf-8")
    identity = graph.identity.encode("ascii")
    manifest_identity = graph.manifest_identity.encode("ascii")
    graph_bytes = encode_named_ks_graph(graph).encode("ascii")
    graph_storage = ctypes.create_string_buffer(graph_bytes)
    carrier = _generated_methods.METHOD_NAME_TO_ID[
        "pbe-uks" if graph.spin == "polarized" else "pbe-rks"
    ]

    def lookup(name: bytes, size: int, _backend: int, output: Any) -> int:
        if name[:size] != expected_selector:
            return _native.STATUS_SUCCESS
        binding = ctypes.cast(
            output, ctypes.POINTER(_named_ks._CatalogBindingV3)
        ).contents
        binding.identifier = identifier
        binding.identity = identity
        binding.spin = 2 if graph.spin == "polarized" else 1
        binding.correction_role = CorrectionRole.DETACHED
        binding.facade_carrier = carrier
        binding.graph_data = ctypes.addressof(graph_storage)
        binding.graph_size = len(graph_bytes)
        binding.manifest_identity = manifest_identity
        return _native.STATUS_SUCCESS

    return SimpleNamespace(generativeqc_ks_catalog_lookup_v3=lookup)


def test_v3_only_catalog_remains_authoritative_for_python_consumers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc._named_ks import (
        CorrectionRole,
        matches_catalog_method,
        native_named_model_identity,
        resolve_named_model,
    )
    from generativeqc_compiler import method

    selector = "b3lyp-d3(bj)-rks"
    graph = resolve_method("B3LYP-D3(BJ)")
    library = _v3_only_catalog(selector, graph)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("v3 catalog metadata fell back to compiler method discovery")

    monkeypatch.setattr(method, "resolve_method", forbidden)
    assert (
        native_named_model_identity(library, selector, _native.BACKEND_CPU_REFERENCE)
        == graph.identity
    )
    resolved = resolve_named_model(library, selector, _native.BACKEND_CPU_REFERENCE)
    assert resolved is not None
    assert resolved.graph.identity == graph.identity
    assert resolved.graph.manifest_identity == graph.manifest_identity
    assert resolved.correction_role is CorrectionRole.DETACHED
    assert matches_catalog_method(
        library,
        graph,
        selector,
        _native.BACKEND_CPU_REFERENCE,
        legacy_identifier="B3LYP",
    )


def test_v3_only_catalog_miss_is_final_for_identity_and_graph_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc._named_ks import (
        matches_catalog_method,
        native_named_model_identity,
    )
    from generativeqc_compiler import method

    def miss(_name: bytes, _size: int, _backend: int, _output: Any) -> int:
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(generativeqc_ks_catalog_lookup_v3=miss)
    graph = resolve_method("PBE")

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("v3 catalog miss fell back to compiler method discovery")

    monkeypatch.setattr(method, "resolve_method", forbidden)
    with pytest.raises(NotImplementedError, match="does not contain"):
        native_named_model_identity(library, "pbe-rks", _native.BACKEND_CPU_REFERENCE)
    assert not matches_catalog_method(
        library,
        graph,
        "pbe-rks",
        _native.BACKEND_CPU_REFERENCE,
        legacy_identifier="PBE",
    )


@pytest.mark.parametrize("selector", ["b3lyp-d3(bj)-rks", "b3lyp-d4(bj-eeq-atm)-rks"])
def test_current_named_correction_uses_catalog_not_compiler_carrier(
    library: Any, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    import numpy as np
    from generativeqc import ks

    atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
    options = KsOptions(grid=GridSpec(8, 4, 8))

    from generativeqc._named_ks import resolve_named_model

    model = resolve_named_model(library, selector, _native.BACKEND_CPU_REFERENCE)
    assert model is not None
    legacy = Calculator(method=model.graph, ks_options=options)

    def forbidden(*_args: Any) -> None:
        pytest.fail("current catalog retried compiler carrier selection")

    monkeypatch.setattr(ks, "_named_dft_carrier_for_ir", forbidden)
    current = Calculator(method=selector, ks_options=options)
    assert current.method_ir.identity == legacy.method_ir.identity
    assert current.ks_options.method_ir.identity == legacy.ks_options.method_ir.identity
    assert current.method_ir.identity != current.ks_options.method_ir.identity
    expected = legacy.singlepoint(atoms, properties=("energy", "forces"))
    actual = current.singlepoint(atoms, properties=("energy", "forces"))
    assert actual.energy == expected.energy
    np.testing.assert_array_equal(actual.forces, expected.forces)
    assert actual.dispersion.energy == expected.dispersion.energy
    np.testing.assert_array_equal(
        actual.dispersion.gradient, expected.dispersion.gradient
    )


def test_bad_correction_role_cannot_retry_older_catalog(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import _named_ks

    identifier = resolve_method("PBE").identity.encode("ascii")

    def bad_role(*args: Any) -> int:
        binding = ctypes.cast(args[-1], ctypes.POINTER(_named_ks._CatalogBindingV3))
        binding.contents.identifier = b"PBE"
        binding.contents.identity = identifier
        binding.contents.spin = 1
        binding.contents.correction_role = 112
        return 0

    def forbidden(*_args: Any) -> int:
        pytest.fail("malformed current receipt fell back to the v1 catalog")

    monkeypatch.setattr(_native, "load_library", lambda **kwargs: library)
    monkeypatch.setattr(library, "generativeqc_ks_catalog_lookup_v3", bad_role)
    monkeypatch.setattr(library, "generativeqc_ks_catalog_lookup_v2", forbidden)
    monkeypatch.setattr(library, "generativeqc_ks_catalog_lookup_v1", forbidden)
    with pytest.raises(RuntimeError, match="invalid native KS catalog correction role"):
        Calculator(method="pbe-rks")


@pytest.mark.parametrize(
    "failure", ["missing", "too_large", "wrong_manifest", "bad_version"]
)
def test_v3_graph_failure_cannot_retry_legacy_lookup(
    library: Any, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from generativeqc import _named_ks
    from generativeqc_compiler import method

    query = library.generativeqc_ks_catalog_lookup_v3
    wrong_graph = ctypes.create_string_buffer(b'[2,"dft-method-ir-v1",null,[]]')
    cpu = _native.BACKEND_CPU_REFERENCE
    assert _named_ks.resolve_named_model(library, "pbe-rks", cpu) is not None

    def broken(*args: Any) -> int:
        status = query(*args)
        out = ctypes.cast(
            args[-1], ctypes.POINTER(_named_ks._CatalogBindingV3)
        ).contents
        if failure == "missing":
            out.graph_data = None
        elif failure == "too_large":
            out.graph_size = 1 << 30
        elif failure == "wrong_manifest":
            out.manifest_identity = b"0" * 64
        else:
            out.graph_data = ctypes.addressof(wrong_graph)
            out.graph_size = len(wrong_graph.value)
        return status

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("malformed native graph receipt triggered another lookup")

    monkeypatch.setattr(method, "resolve_method", forbidden)
    pretend = SimpleNamespace(
        generativeqc_ks_catalog_lookup_v3=broken,
        generativeqc_ks_catalog_lookup_v2=forbidden,
    )
    with pytest.raises(RuntimeError, match="graph receipt|manifest identity"):
        _named_ks.resolve_named_model(pretend, "pbe-rks", cpu)


def test_identity_only_v2_does_not_authorize_graph_construction(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import _named_ks

    def forbidden(*_args: Any) -> None:
        pytest.fail("identity-only discovery requested a graph receipt")

    old_lookup = library.generativeqc_ks_catalog_lookup_v2
    legacy = SimpleNamespace(generativeqc_ks_catalog_lookup_v2=old_lookup)
    expected = resolve_method("PBE")
    cpu = _native.BACKEND_CPU_REFERENCE
    with pytest.raises(RuntimeError, match="generativeqc_ks_catalog_lookup_v3"):
        _named_ks.resolve_named_model(legacy, "pbe-rks", cpu)
    assert (
        _named_ks.native_named_model_identity(legacy, "pbe-rks", cpu)
        == expected.identity
    )
    monkeypatch.setattr(library, "generativeqc_ks_catalog_lookup_v3", forbidden)
    assert (
        _named_ks.native_named_model_identity(library, "pbe-rks", cpu)
        == expected.identity
    )


def program(descriptor: Any) -> tuple:
    """Detach the scientific wire while deliberately ignoring pointer identity."""
    return (
        descriptor.scf_domain,
        descriptor.spin_channels,
        descriptor.semilocal_range_omega,
        tuple(
            (
                descriptor.semilocal_components[index].component_id.decode(),
                descriptor.semilocal_components[index].coefficient,
            )
            for index in range(descriptor.semilocal_component_count)
        ),
        tuple(
            (
                descriptor.exchange_terms[index].operator_kind,
                descriptor.exchange_terms[index].coefficient,
                descriptor.exchange_terms[index].omega,
                descriptor.exchange_terms[index].fock_coefficient,
            )
            for index in range(descriptor.exchange_term_count)
        ),
        descriptor.has_nonlocal_correlation,
        descriptor.nonlocal_variant,
        descriptor.nonlocal_b,
        descriptor.nonlocal_c,
        descriptor.nonlocal_coefficient,
        descriptor.nonlocal_maximum_bytes,
    )


@pytest.mark.parametrize(
    "exhaustive",
    [False, pytest.param(True, marks=pytest.mark.ci_nightly)],
    ids=["representative", "complete"],
)
def test_entire_catalog_against_independent_compiler_programs(
    library: Any, exhaustive: bool
) -> None:
    """Keep every program comparison nightly and every scientific family routine."""
    catalog = rows()
    if not exhaustive:
        names = {
            f"{method}-{spin}"
            for method in (
                "lda_xc_pw",
                "pbe",
                "r2scan",
                "pbe0",
                "b3lyp",
                "wb97m-v",
                "pbe-d3(bj)",
                "m06-2x",
                "pbe50",
                "cam-b3lyp",
            )
            for spin in ("rks", "uks")
        }
        names.update(
            f"{prefix}{functional}"
            for prefix in ("libxc:", "libxc-uks:")
            for functional in (
                "lda_xc_pw",
                "gga_x_pbe",
                "mgga_x_r2scan",
                "hyb_gga_xc_cam_b3lyp",
            )
        )
        catalog = [row for row in catalog if row.name in names]
        assert {row.name for row in catalog} == names
    range_aliases = dict(range_registration_aliases())
    query = library.generativeqc_ks_catalog_plan_v1
    query.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(_native.KsOptionsDescriptor),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    query.restype = ctypes.c_int
    qualified = 0
    for row in catalog:
        for backend, eligible in (
            (_native.BACKEND_CPU_REFERENCE, row.cpu),
            (_native.BACKEND_CUDA, row.cuda),
        ):
            output = _native.KsOptionsDescriptor(
                ctypes.sizeof(_native.KsOptionsDescriptor), _native.ABI_VERSION
            )
            before = bytes(output)
            selected = ctypes.c_uint32(9)
            name = row.name.encode()
            assert (
                query(
                    name,
                    len(name),
                    None,
                    0,
                    backend,
                    ctypes.byref(output),
                    ctypes.byref(selected),
                )
                == 0
            ), row.name
            # The prefix-only API must not publish a truncated electronic
            # program for a corrected method. Named preparation owns those.
            electronic_only = (
                eligible
                and not row.dispersion[0]
                and not (row.pt2_correlation[0] > 0.0 or row.pt2_correlation[1] > 0.0)
            )
            assert selected.value == int(electronic_only), (row.name, backend)
            if not electronic_only:
                assert bytes(output) == before
                continue
            spin = "unpolarized" if row.spin == 1 else "polarized"
            if row.name.startswith(("libxc:", "libxc-uks:")):
                identifier = row.name.split(":", 1)[1].upper()
                # Libxc range-separated registration aliases (for example
                # HYB_GGA_XC_CAM_B3LYP) map to canonical METHOD_CATALOG entries
                # rather than semilocal bulk Maple registrations.
                canonical = range_aliases.get(
                    identifier, METHOD_ALIASES.get(identifier, identifier)
                )
                method = (
                    resolve_method(canonical, spin=spin)
                    if canonical in METHOD_CATALOG
                    else resolve_bulk_ks(identifier, spin=spin).method
                )
                # Compare the compiled catalog with public resolution as well
                # as its generator: a stale row must not define its own oracle.
                assert row.domain == resolve_ks_options(row.name).scf_domain
            else:
                method = resolve_method(row.source, spin=spin)
            reference = compile_ks_execution_plan(method)
            expected_exchange = tuple(
                (
                    {"full-range": 1, "short-range": 2, "long-range": 3}[term.operator],
                    float(term.coefficient),
                    float(term.omega),
                    float(term.fock_coefficient),
                )
                for term in reference.exchange
            )
            assert program(output) == (
                row.domain.encode(),
                row.spin,
                float(reference.semilocal.functional.range_omega),
                tuple(
                    (name, float(coefficient))
                    for name, coefficient in reference.semilocal.functional.components
                ),
                expected_exchange,
                int(reference.nonlocal_correlation is not None),
                *row.nonlocal_correlation,
                0,
            ), (row.name, backend)
            qualified += 1
    assert qualified > 20


@pytest.mark.parametrize(
    "name",
    [
        "lda-rks",
        "pbe-rks",
        "pbe-uks",
        "pbe0-rks",
        "pbe0-uks",
        "b3lyp-rks",
        "b3lyp-uks",
        "wb97m-v-rks",
        "wb97m-v-uks",
    ],
)
def test_named_runtime_skips_python_scientific_lowering(
    library: Any, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import ks

    options = resolve_ks_options(name, KsOptions(grid=GridSpec(8, 6, 12)))
    portable = native_ks_options(options)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("catalog-selected program fell back to Python scientific lowering")

    monkeypatch.setattr(ks, "_native_execution_plan", forbidden)
    selected = native_ks_options(options, library=library)
    assert selected._catalog_library_owner is library
    assert program(selected) == program(portable)
    assert selected.radial_points == portable.radial_points
    assert selected.angular_polar == portable.angular_polar
    assert selected.angular_azimuth == portable.angular_azimuth


@pytest.mark.parametrize(
    "functional",
    ["LDA_C_VWN_4", "LDA_C_CHACHIYO", "LDA_C_PZ_MOD", "GGA_X_APBE", "MGGA_X_LTA"],
)
@pytest.mark.parametrize("prefix", ["libxc:", "libxc-rks:", "libxc-uks:"])
def test_automatic_runtime_uses_native_catalog(
    library: Any, functional: str, prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Automatic selectors borrow the native program in their exact worker domain."""
    from generativeqc import ks

    options = resolve_ks_options(
        prefix + functional, KsOptions(grid=GridSpec(8, 6, 12))
    )
    portable = native_ks_options(options)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("automatic catalog program fell back to Python scientific lowering")

    monkeypatch.setattr(ks, "_native_execution_plan", forbidden)
    selected = native_ks_options(options, library=library)
    assert selected._catalog_library_owner is library
    assert program(selected) == program(portable)


def test_same_name_custom_graph_remains_exact_explicit_compiler_work(
    library: Any,
) -> None:
    graph = resolve_method("PBE0")
    custom = replace(
        graph,
        primitives=tuple(
            replace(node, coefficient=node.coefficient / 2)
            if isinstance(node, ExactExchangePrimitive)
            else node
            for node in graph.primitives
        ),
    )
    assert custom.identifier == graph.identifier and custom.identity != graph.identity
    options = resolve_ks_options(
        "pbe0-rks", KsOptions(composition=custom, grid=GridSpec(8, 6, 12))
    )
    selected = native_ks_options(options, library=library)
    portable = native_ks_options(options)
    assert not hasattr(selected, "_catalog_library_owner")
    assert program(selected) == program(portable)


def test_selected_older_library_cannot_retry_portable_plan() -> None:
    options = resolve_ks_options("pbe0-uks", KsOptions(grid=GridSpec(8, 6, 12)))
    with pytest.raises(RuntimeError, match="generativeqc_ks_catalog_plan_v1"):
        native_ks_options(options, library=SimpleNamespace())
    assert program(native_ks_options(options))


def test_native_refusal_never_retries_compiler_lowering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import ks

    options = resolve_ks_options("pbe-rks")

    class Refusal:
        def __call__(self, *_args: Any) -> int:
            return _native.STATUS_INVALID_ARGUMENT

    def forbidden(*_args: Any) -> None:
        pytest.fail("native refusal retried compiler lowering")

    monkeypatch.setattr(ks, "_native_execution_plan", forbidden)
    with pytest.raises(RuntimeError, match="selected catalog refusal"):
        native_ks_options(
            options,
            library=SimpleNamespace(
                generativeqc_ks_catalog_plan_v1=Refusal(),
                generativeqc_status_message=lambda _status: b"selected catalog refusal",
            ),
        )


@pytest.mark.parametrize(
    "field",
    [
        "struct_size",
        "abi_version",
        "tile_points",
        "force_tile_points",
        "application_energy_budget",
        "selection",
    ],
)
def test_selected_publication_cannot_change_caller_controls(
    library: Any, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    from generativeqc import ks

    class CorruptPublication:
        def __call__(self, *args: Any) -> int:
            status = library.generativeqc_ks_catalog_plan_v1(*args)
            assert status == 0
            if field == "selection":
                ctypes.cast(
                    args[-1], ctypes.POINTER(ctypes.c_uint32)
                ).contents.value = 2
            else:
                descriptor = ctypes.cast(
                    args[-2],
                    ctypes.POINTER(_native.ApplicationPrecisionKsOptionsDescriptor),
                ).contents
                setattr(descriptor, field, getattr(descriptor, field) + 1)
            return status

    def forbidden(*_args: Any) -> None:
        pytest.fail("inconsistent publication retried compiler lowering")

    options = resolve_ks_options(
        "pbe-rks", KsOptions(_precision_budget=(1e-7, 2e-7, 3e-7))
    )
    monkeypatch.setattr(ks, "_native_execution_plan", forbidden)
    with pytest.raises(RuntimeError, match="native KS catalog"):
        native_ks_options(
            options,
            library=SimpleNamespace(
                generativeqc_ks_catalog_plan_v1=CorruptPublication()
            ),
        )


def test_unselected_publication_preserves_the_complete_extension() -> None:
    class CorruptExtension:
        def __call__(self, *args: Any) -> int:
            ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_uint32)).contents.value = 0
            descriptor = ctypes.cast(
                args[-2],
                ctypes.POINTER(_native.ApplicationPrecisionKsOptionsDescriptor),
            ).contents
            descriptor.application_energy_budget = 1.0
            return 0

    options = resolve_ks_options(
        "pbe-rks", KsOptions(_precision_budget=(1e-7, 2e-7, 3e-7))
    )
    with pytest.raises(RuntimeError, match="unselected native KS catalog plan changed"):
        native_ks_options(
            options,
            library=SimpleNamespace(generativeqc_ks_catalog_plan_v1=CorruptExtension()),
        )


@pytest.mark.parametrize(
    "method",
    [
        "pbe-rks",
        "pbe-uks",
        "pbe0-rks",
        "b3lyp-rks",
        "libxc:LDA_C_CHACHIYO",
        "libxc-uks:LDA_C_CHACHIYO",
    ],
)
def test_real_calculator_and_budgeted_prepare_use_selected_owner(
    library: Any, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import ResourceBudget, ks

    calculator = Calculator(
        method=method,
        resource_budget=ResourceBudget(host_bytes=512 << 20),
        ks_options=KsOptions(grid=GridSpec(8, 6, 12)),
        initial_guess=None,
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("budgeted native preparation retried Python scientific lowering")

    # The runtime descriptor must be native-owned. Resource metadata still
    # consults compiler plans separately; this slice does not retire that policy.
    with monkeypatch.context() as binding:
        binding.setattr(ks, "_native_execution_plan", forbidden)
        descriptor = calculator._method_descriptor()
    assert descriptor.ks_options.contents.semilocal_component_count > 0
    molecule = (("H", (0, 0, -0.7)), ("H", (0.1, 0, 0.7)))
    multiplicity = 2 if calculator.ks_options.method_ir.spin == "polarized" else 1
    charge = 1 if multiplicity == 2 else 0
    with calculator.prepare_batch(
        [molecule], charges=[charge], multiplicities=[multiplicity]
    ) as batch:
        result = batch.execute(properties=("energy",)).items[0]
        assert result.converged


def test_precision_extension_and_controls_survive_native_selection(
    library: Any,
) -> None:
    options = resolve_ks_options(
        "pbe-rks",
        KsOptions(
            _precision_budget=(1e-7, 2e-7, 3e-7),
            tile_points=37,
        ),
    )
    descriptor = native_ks_options(
        options, library=library, backend=_native.BACKEND_CUDA
    )
    owner = descriptor._extension_owner
    assert owner._catalog_library_owner is library
    assert (
        owner.application_energy_budget,
        owner.application_max_force_budget,
        owner.application_rms_force_budget,
    ) == (1e-7, 2e-7, 3e-7)
    assert owner.tile_points == 37
