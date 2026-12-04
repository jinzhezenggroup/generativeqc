"""Scalar ECP preflight, independent of native libraries and reference packages."""

import json
import typing
from dataclasses import replace

import pytest
from generativeqc import Atom, BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.basis_capabilities import basis_capability
from generativeqc.ecp import resolve_ecp


def potential(**changes: typing.Any) -> typing.Any:
    return {
        "ecp_type": "scalar_ecp",
        "angular_momentum": [0],
        "r_exponents": [2],
        "gaussian_exponents": ["0.8"],
        "coefficients": [["-2"]],
    } | changes


def element(records: typing.Any) -> typing.Any:
    return ElementBasis(
        11,
        (BasisShell(0, ("0.7",), (("1",),)),),
        ecp_core_electrons=10,
        ecp_data=json.dumps(records),
    )


def resolve(record: typing.Any) -> typing.Any:
    basis = BasisSet(
        "synthetic scalar ECP",
        (record,),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    return resolve_ecp(basis, (Atom(11, (0.0, 0.0, 0.0)),))


@pytest.mark.parametrize("backend", ("cpu", "cuda"))
@pytest.mark.parametrize("order", (0, 1, 2, 3))
def test_ecp_ao_spatial_jets_have_backend_specific_capabilities(
    backend: typing.Any, order: typing.Any
) -> None:
    basis = BasisSet(
        "synthetic scalar ECP",
        (element([potential()]),),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    report = basis_capability(
        basis,
        [("Na", (0, 0, 0))],
        backend=backend,
        operator="ao",
        derivative_order=order,
    )
    assert report["eligible"] == (backend == "cpu" or order <= 1)


def test_ecp_ao_preflight_does_not_strip_unsupported_potential_metadata() -> None:
    # Local label g is valid with f projectors; h remains outside the contract.
    basis = BasisSet(
        "unsupported scalar ECP",
        (element([potential(angular_momentum=[5])]),),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    assert not basis_capability(basis, [("Na", (0, 0, 0))], operator="ao")["eligible"]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"ecp_type": "spin_orbit_ecp"}, "scalar_ecp"),
        ({"ecp_type": "unknown"}, "scalar_ecp"),
        ({"ecp_type": None}, "scalar_ecp"),
        ({"angular_momentum": [0, 1]}, "one angular channel"),
        ({"angular_momentum": []}, "one angular channel"),
        ({"angular_momentum": 0}, "one angular channel"),
    ],
)
def test_scalar_contract_at_construction_and_resolution(
    changes: typing.Any, message: typing.Any
) -> None:
    malformed = [potential(**changes)]
    with pytest.raises(ValueError, match=message):
        element(malformed)

    # Simulate a stale/corrupted owned record to exercise the resolver's own
    # boundary independently of the normal immutable constructor's validation.
    record = element([potential()])
    object.__setattr__(record, "ecp_data", json.dumps(malformed))
    with pytest.raises(ValueError, match=message):
        resolve(record)


def test_highest_singleton_channel_is_local() -> None:
    cores, terms = resolve(element([potential(angular_momentum=[1]), potential()]))
    assert cores == (10,)
    assert terms == ((0, -1, 2, 0.8, -2.0), (0, 0, 2, 0.8, -2.0))


def test_g_local_label_enables_f_projector_without_g_orbitals() -> None:
    cores, terms = resolve(
        element([potential(angular_momentum=[4]), potential(angular_momentum=[3])])
    )
    assert cores == (10,)
    assert terms == ((0, -1, 2, 0.8, -2.0), (0, 3, 2, 0.8, -2.0))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"angular_momentum": [5]}, "local channel"),
        ({"spin_orbit": True}, "unknown ECP parameter fields"),
    ],
)
def test_unsupported_execution_conventions_remain_rejected(
    changes: typing.Any, message: typing.Any
) -> None:
    with pytest.raises(NotImplementedError, match=message):
        resolve(element([potential(**changes)]))


def test_f_orbitals_are_resolved_but_g_remains_unsupported() -> None:
    record = element([potential()])
    for angular in (3, 4):
        changed = replace(record, shells=(BasisShell(angular, ("0.7",), (("1",),)),))
        if angular == 3:
            assert resolve(changed)[0] == (10,)
        else:
            with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
                resolve(changed)


def test_mixed_all_electron_atom_obeys_the_same_orbital_boundary() -> None:
    for angular in (3, 4):
        hydrogen = ElementBasis(1, (BasisShell(angular, ("0.7",), (("1",),)),))
        basis = BasisSet(
            "mixed scalar ECP",
            (element([potential()]), hydrogen),
            BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
        )
        atoms = (Atom(11, (0.0, 0.0, 0.0)), Atom(1, (0.3, 0.1, 3.0)))
        if angular == 3:
            assert resolve_ecp(basis, atoms)[0] == (10, 0)
        else:
            with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
                resolve_ecp(basis, atoms)


def _canonical_small_core_mdf_ecp_data(atomic_number: int) -> str:
    """Return canonical Stuttgart-Cologne ECP10MDF (Br) / ECP28MDF (I) JSON."""
    from generativeqc.ecp import _CANONICAL_SMALL_CORE_MDF_TERMS

    by_channel: dict[int, list[tuple[int, float, float]]] = {}
    for channel, power, exponent, coeff in _CANONICAL_SMALL_CORE_MDF_TERMS[
        atomic_number
    ]:
        by_channel.setdefault(channel, []).append((power, exponent, coeff))
    records = [
        {
            "ecp_type": "scalar_ecp",
            "angular_momentum": [4],
            "r_exponents": [2],
            "gaussian_exponents": ["1.0"],
            "coefficients": [["0.0"]],
        }
    ]
    for channel in sorted(by_channel):
        entries = by_channel[channel]
        records.append(
            {
                "ecp_type": "scalar_ecp",
                "angular_momentum": [channel],
                "r_exponents": [p for p, _, _ in entries],
                "gaussian_exponents": [str(e) for _, e, _ in entries],
                "coefficients": [[str(c) for _, _, c in entries]],
            }
        )
    return json.dumps(records)


def test_small_core_br_i_ecp_admits_spherical_g_and_rejects_cartesian() -> None:
    """Canonical Br (ECP10MDF) and I (ECP28MDF) admit spherical g; synthetic potentials stay capped at f (#3529)."""
    for z_heavy, ncore in ((35, 10), (53, 28)):
        heavy = ElementBasis(
            z_heavy,
            (
                BasisShell(0, ("1.2",), (("1",),)),
                BasisShell(4, ("1.4",), (("1",),)),
            ),
            ecp_core_electrons=ncore,
            ecp_data=_canonical_small_core_mdf_ecp_data(z_heavy),
        )
        hydrogen = ElementBasis(1, (BasisShell(0, ("0.7",), (("1",),)),))
        atoms = (Atom(z_heavy, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 2.7)))
        spherical = BasisSet(
            f"small-core-Z{z_heavy}-spherical-g",
            (heavy, hydrogen),
            BasisProvenance("canonical MDF test", "1", "CC0", "0" * 64),
            "spherical",
        )
        cores, terms = resolve_ecp(spherical, atoms)
        assert cores == (ncore, 0)
        assert len(terms) == 16

        # CUDA ECP sizing contract agrees with resolve_ecp for canonical spherical g.
        cuda_shells = spherical.shells_for(
            atoms,
            backend="cuda",
            operator="nuclear_attraction",
            derivative_order=1,
            consumer="full_df",
        )
        assert any(s.angular_momentum == 4 for s in cuda_shells)

        cartesian = replace(spherical, representation="cartesian")
        with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
            resolve_ecp(cartesian, atoms)

        # Synthetic Br/I potential with matching core count but non-canonical parameters stays capped at f.
        synthetic_heavy = replace(
            heavy,
            ecp_data=json.dumps(
                [potential(angular_momentum=[4]), potential(angular_momentum=[3])]
            ),
        )
        synthetic_spherical = BasisSet(
            f"synthetic-Z{z_heavy}-spherical-g",
            (synthetic_heavy, hydrogen),
            BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
            "spherical",
        )
        with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
            resolve_ecp(synthetic_spherical, atoms)


def test_resolve_ecp_raises_not_implemented_for_missing_element_in_mixed_basis() -> (
    None
):
    basis = BasisSet(
        "partial scalar ECP",
        (element([potential()]),),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    atoms = (Atom(11, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 2.5)))
    with pytest.raises(NotImplementedError, match="has no element Z=1"):
        resolve_ecp(basis, atoms)


def test_ecp_integrals_forwards_backend_and_context_to_native_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    from types import SimpleNamespace

    from generativeqc import _native
    from generativeqc import calculator as calculator_module
    from generativeqc.ecp import ecp_integrals

    basis = BasisSet(
        "synthetic scalar ECP",
        (element([potential()]),),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    seen_backends: list[str] = []
    original_shells_for = BasisSet.shells_for

    def tracking_shells_for(
        self: BasisSet, atoms: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        seen_backends.append(kwargs.get("backend"))
        return original_shells_for(self, atoms, **kwargs)

    monkeypatch.setattr(BasisSet, "shells_for", tracking_shells_for)

    def create_context(_desc: object, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x1234)
        return _native.STATUS_SUCCESS

    destroyed: list[str] = []
    fake_library = SimpleNamespace(
        generativeqc_context_create=create_context,
        generativeqc_context_destroy=lambda _ctx: destroyed.append("context"),
        generativeqc_system_destroy=lambda _sys: destroyed.append("system"),
        generativeqc_system_ecp_integrals=lambda *_args: _native.STATUS_INTERNAL_ERROR,
        generativeqc_status_message=lambda _code: b"internal error",
        generativeqc_context_get_last_detail=lambda _ctx: b"cuda ecp detail preserved",
    )

    class FakeCalculator:
        def __init__(self, *, basis: BasisSet, device: str) -> None:
            assert device == "cuda"
            self._library = fake_library

        def _context_descriptor(self) -> _native.ContextDescriptor:
            return _native.ContextDescriptor(
                ctypes.sizeof(_native.ContextDescriptor),
                _native.ABI_VERSION,
                0,
                _native.BACKEND_CUDA,
            )

        def _create_native_system(
            self,
            _context: object,
            _atoms: object,
            _charge: int,
            _mult: int,
            **_kwargs: object,
        ) -> ctypes.c_void_p:
            return ctypes.c_void_p(0x5678)

    monkeypatch.setattr(calculator_module, "Calculator", FakeCalculator)
    with pytest.raises(RuntimeError, match="cuda ecp detail preserved"):
        ecp_integrals([("Na", (0.0, 0.0, 0.0))], basis, device="cuda")
    assert seen_backends == ["cuda"]
    assert destroyed == ["system", "context"]


def test_ecp_integrals_cuda_preserves_canonical_halide_spherical_g_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public ecp_integrals(..., device='cuda') preserves full_df admission for canonical Br/I g (#3529)."""
    import ctypes
    from types import SimpleNamespace

    from generativeqc import _native, _scf_defaults_native
    from generativeqc import calculator as calculator_module
    from generativeqc._api_types import MethodCapabilities
    from generativeqc.calculator import Calculator
    from generativeqc.ecp import ecp_integrals

    heavy = ElementBasis(
        35,
        (
            BasisShell(0, ("1.2",), (("1",),)),
            BasisShell(4, ("1.4",), (("1",),)),
        ),
        ecp_core_electrons=10,
        ecp_data=_canonical_small_core_mdf_ecp_data(35),
    )
    hydrogen = ElementBasis(1, (BasisShell(0, ("0.7",), (("1",),)),))
    atoms = (Atom(35, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 2.7)))
    spherical = BasisSet(
        "small-core-Br-spherical-g",
        (heavy, hydrogen),
        BasisProvenance("canonical MDF test", "1", "CC0", "0" * 64),
        "spherical",
    )

    def create_context(_desc: object, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x1234)
        return _native.STATUS_SUCCESS

    def create_template_system(
        _ctx: object, _desc: object, _tmpl: object, out: object
    ) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x5678)
        return _native.STATUS_SUCCESS

    def eval_ecp(
        _ctx: object,
        _sys: object,
        _nr: int,
        _np: int,
        _deriv: bool,
        out_ptr: object,
        size: int,
    ) -> int:
        arr = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_double))
        for idx in range(size):
            arr[idx] = 0.0
        return _native.STATUS_SUCCESS

    def method_from_name(name: bytes, out: object) -> int:
        from generativeqc import _generated_methods as _manifest

        method_id = _manifest.METHOD_NAME_TO_ID.get(name.decode("ascii"))
        if method_id is None:
            return _native.STATUS_INVALID_ARGUMENT
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int32))[0] = method_id
        return _native.STATUS_SUCCESS

    def method_available(_method: int, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int32))[0] = 1
        return _native.STATUS_SUCCESS

    def initial_guess_default_kind(_req: object, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_uint32))[0] = 0
        return _native.STATUS_SUCCESS

    fake_library = SimpleNamespace(
        generativeqc_method_from_name=method_from_name,
        generativeqc_method_available=method_available,
        generativeqc_initial_guess_default_kind_v1=initial_guess_default_kind,
        generativeqc_has_backend=lambda _backend: 1,
        generativeqc_context_create=create_context,
        generativeqc_context_destroy=lambda _ctx: None,
        generativeqc_system_create_basis_template_v1=create_template_system,
        generativeqc_system_destroy=lambda _sys: None,
        generativeqc_system_ecp_integrals=eval_ecp,
        generativeqc_status_message=lambda _code: b"ok",
        generativeqc_context_get_last_detail=lambda _ctx: b"",
    )
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: fake_library)
    monkeypatch.setattr(
        calculator_module,
        "_native_method_capabilities",
        lambda *_args: MethodCapabilities(
            method="rhf",
            family="hf",
            available=True,
            supported_properties=frozenset({"energy", "forces"}),
            supports_batch=True,
        ),
    )
    monkeypatch.setattr(
        _scf_defaults_native,
        "default_controls",
        lambda _calc: {"energy_tolerance": 1e-10, "density_tolerance": 1e-8},
    )

    # Conventional CUDA ERI admission still caps orbital shells at f.
    with pytest.raises(NotImplementedError):
        Calculator(basis=spherical, device="cuda")._basis_for_atoms(atoms)

    res = ecp_integrals(atoms, spherical, device="cuda", derivatives=False)
    assert res.backend == "cuda"
    assert res.local.shape == (11, 11)

    cartesian = replace(spherical, representation="cartesian")
    with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
        ecp_integrals(atoms, cartesian, device="cuda", derivatives=False)

    noncanonical = BasisSet(
        "synthetic-Br-spherical-g",
        (
            replace(
                heavy,
                ecp_data=json.dumps(
                    [potential(angular_momentum=[4]), potential(angular_momentum=[3])]
                ),
            ),
            hydrogen,
        ),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
        "spherical",
    )
    with pytest.raises(NotImplementedError, match="orbital s/p/d/f"):
        ecp_integrals(atoms, noncanonical, device="cuda", derivatives=False)
