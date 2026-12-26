"""Close the linked bare/total Hessian identity boundary before SCF."""

import ctypes as ct
from types import SimpleNamespace
from typing import Any, NoReturn

import numpy as np
import pytest
from generativeqc import Calculator, _native, _native_cpu_hessian
from generativeqc._api_types import Atom
from generativeqc_compiler.method import resolve_method


@pytest.fixture
def linked_library() -> ct.CDLL:
    """Run against the installed host derivative owner, not a mock registry."""
    library = _native.load_library(device="cpu")
    assert hasattr(library, "generativeqc_ks_hessian_cpu_model_match_v1")
    version = library.generativeqc_ks_hessian_cpu_version_v1
    version.argtypes, version.restype = [], ct.c_uint32
    if version() != 1:
        pytest.skip("optional native host Hessian owner is not linked")
    return library


@pytest.mark.parametrize("spin", ["unpolarized", "polarized"])
def test_pair_requires_the_same_bare_electronic_closure(
    linked_library: ct.CDLL, spin: str
) -> None:
    match = linked_library.generativeqc_ks_hessian_cpu_model_match_v1
    match.argtypes, match.restype = [ct.c_char_p, ct.c_char_p], ct.c_uint32

    def digest(method: str) -> bytes:
        return resolve_method(method, spin=spin).identity.encode("ascii")

    pbe = digest("PBE")
    pbe_bj = digest("PBE-D3(BJ)")
    b3lyp = digest("B3LYP")
    assert _native_cpu_hessian.linked_method(linked_library, pbe_bj.decode("ascii"))
    assert _native_cpu_hessian.linked_method(linked_library, b3lyp.decode("ascii"))
    assert match(pbe, pbe) == 2
    assert match(pbe, pbe_bj) == 2
    assert match(b3lyp, pbe_bj) == 1
    assert match(pbe, digest("PBE-D3(0)")) == 1
    assert match(pbe_bj, pbe_bj) == 0
    assert match(None, pbe_bj) == 0


def test_preflight_uses_native_total_pair_without_rechecking_individual_links(
    linked_library: ct.CDLL, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrected = Calculator(method="pbe-d3(bj)-rks")

    def forbidden(*_args: Any, **_kwargs: Any) -> NoReturn:
        pytest.fail("native Hessian preflight tried independent linked-method bits")

    monkeypatch.setattr(_native_cpu_hessian, "linked_method", forbidden)
    _native_cpu_hessian.preflight(corrected)

    stub = SimpleNamespace(
        _device_name="cpu",
        _compiled_user_xc=None,
        _library=linked_library,
        ks_options=SimpleNamespace(method_ir=resolve_method("B3LYP")),
        method_ir=corrected.method_ir,
        _dispersion_method_ir=corrected.method_ir,
    )
    with pytest.raises(NotImplementedError, match="exact total native correction"):
        _native_cpu_hessian.preflight(stub)


def test_pbe_d4_rks_native_cpu_hessian_fails_closed_while_orbitals_export(
    linked_library: ct.CDLL,
) -> None:
    """Native CPU Hessian must not silently drop D4 on GENERATIVEQC_METHOD_PBE_D4_RKS."""
    atoms = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4)))
    norm_atoms = (Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.4)))
    calc = Calculator(
        method="pbe-d4-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        precision="fp64",
    )
    with calc.prepare_batch([atoms]) as batch:
        batch.execute(strict=True, properties=("energy",))
        options = _native_cpu_hessian._options(
            64 << 20, 128 << 20, 64 << 20, 64 << 20, None
        )
        expected = (_native.AtomDescriptor * len(norm_atoms))(
            *(
                _native.AtomDescriptor(
                    atomic_number=a.atomic_number,
                    x=a.position[0],
                    y=a.position[1],
                    z=a.position[2],
                )
                for a in norm_atoms
            )
        )
        options.expected_atoms = expected
        options.expected_atom_count = len(norm_atoms)
        options.expected_charge = 0
        options.expected_multiplicity = 1
        pointer = ct.POINTER(ct.c_double)
        execute = linked_library.generativeqc_ks_hessian_cpu_v1
        execute.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(_native_cpu_hessian._Options),
            pointer,
            ct.c_size_t,
            pointer,
            ct.c_size_t,
            ct.POINTER(_native_cpu_hessian._Receipt),
        ]
        execute.restype = ct.c_int
        output = np.empty((6, 6), dtype=np.float64)
        receipt = _native_cpu_hessian._Receipt(
            struct_size=ct.sizeof(_native_cpu_hessian._Receipt),
            abi_version=_native.ABI_VERSION,
        )
        # Direct C-API CPU Hessian call must fail closed rather than silently
        # returning the bare electronic PBE Hessian without D4 second derivatives.
        status = execute(
            batch._batch,
            0,
            ct.byref(options),
            None,
            0,
            output.ctypes.data_as(pointer),
            output.size,
            ct.byref(receipt),
        )
        assert status == _native.STATUS_NOT_IMPLEMENTED
        with pytest.raises(
            NotImplementedError, match="CPU Hessian does not support D4"
        ):
            _native.check(linked_library, status, context=batch._context)
        # Electronic orbital export remains unaffected for the same converged batch.
        orbitals = linked_library.generativeqc_ks_orbitals_cpu_v1
        orbitals.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(_native_cpu_hessian._Options),
            pointer,
            ct.c_size_t,
            ct.POINTER(_native_cpu_hessian._OrbitalsReceipt),
        ]
        orbitals.restype = ct.c_int
        orb_receipt = _native_cpu_hessian._OrbitalsReceipt(
            struct_size=ct.sizeof(_native_cpu_hessian._OrbitalsReceipt),
            abi_version=_native.ABI_VERSION,
        )
        assert (
            orbitals(batch._batch, 0, ct.byref(options), None, 0, ct.byref(orb_receipt))
            == _native.STATUS_SUCCESS
        )
        assert orb_receipt.spins == 1
        assert orb_receipt.alpha_occupied == 1
