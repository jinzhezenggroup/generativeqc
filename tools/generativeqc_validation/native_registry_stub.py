"""Native-free registry ABI doubles for facade policy tests, not scientific evidence."""

from __future__ import annotations

import ctypes
import json
from typing import Any

from generativeqc import _generated_methods as manifest
from generativeqc import _native


def install_initial_guess_default_stub(library: Any) -> None:
    """Return a fixed Hcore receipt for a facade test, not a seed policy."""

    def query(request: Any, output: Any) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = 0
        return _native.STATUS_SUCCESS

    library.generativeqc_initial_guess_default_kind_v1 = query


def install_correlation_policy_stub(library: Any) -> None:
    """Inject a fixed strict receipt, never infer stopping limits from a budget.

    Registry/facade fixtures do not qualify numerical policy. Tests of actual
    stopping selection and molecular endpoints use the compiled native owner.
    """
    from generativeqc._correlation_convergence import _Limits

    def query(budget: Any, output: Any) -> int:
        record = ctypes.cast(output, ctypes.POINTER(_Limits)).contents
        record.scale = 0
        for name, value in (
            ("energy_tolerance", 1e-11),
            ("density_tolerance", 1e-11),
            ("ccsd_energy_tolerance", 1e-8),
            ("ccsd_residual_tolerance", 1e-9),
            ("lambda_residual_tolerance", 1e-9),
            ("response_absolute_tolerance", 1e-12),
            ("orbital_residual_tolerance", 1e-10),
            ("stationarity_tolerance", 1e-8),
        ):
            setattr(record, name, value)
        return _native.STATUS_SUCCESS

    library.generativeqc_correlation_convergence_query_v1 = query


def install_scf_defaults_stub(
    library: Any,
    controls: tuple[float, float, float] = (1e-10, 1e-8, 1e-12),
    *,
    qualified: bool = False,
) -> None:
    """Inject a fixed metadata receipt, not a second model/grid selection policy.

    Facade tests choose their answer explicitly. Real native policy admission
    and numerical endpoints are exercised by the compiled companion tests.
    """
    from generativeqc._scf_defaults_native import _Controls

    def query(context: Any, options: Any, identity: Any, size: int, output: Any) -> int:
        record = ctypes.cast(output, ctypes.POINTER(_Controls)).contents
        record.policy_version = 2
        record.qualified_defaults = int(qualified)
        (
            record.energy_tolerance,
            record.density_tolerance,
            record.screening_tolerance,
        ) = controls
        return _native.STATUS_SUCCESS

    library.generativeqc_scf_defaults_query_v1 = query


def install_basis_name_stub(library: Any) -> None:
    """Inject current built-in record ABI receipts for facade-only tests."""
    from generativeqc._basis_builtin import RecordReceipt, RecordRequest
    from generativeqc._model_resolution import _basis_pack, _named_basis_record
    from generativeqc.profiles import canonical_hash

    pack = _basis_pack()
    digest = canonical_hash(pack).encode("ascii")
    names = {name.encode("ascii") for name in pack["bases"]}

    def resolve(selector: bytes, count: int) -> bytes | None:
        canonical = selector[:count].lower().replace(b"_", b"-")
        return canonical if canonical in names else None

    def checksum() -> bytes:
        return digest

    # Keep borrowed byte buffers alive as long as this test double's query.
    records: dict[tuple[bytes, str], tuple[Any, Any, Any]] = {}

    def record_query(request: Any, output: Any) -> int:
        descriptor = ctypes.cast(request, ctypes.POINTER(RecordRequest)).contents
        name = resolve(descriptor.name, descriptor.name_count)
        representation = {
            _native.BASIS_CARTESIAN: "cartesian",
            _native.BASIS_SPHERICAL: "spherical",
        }.get(descriptor.representation)
        if name is None or representation is None:
            return _native.STATUS_INVALID_ARGUMENT
        key = (name, representation)
        if key not in records:
            record = _named_basis_record(name.decode("ascii"), representation)
            records[key] = (
                ctypes.create_string_buffer(name),
                ctypes.create_string_buffer(
                    json.dumps(record.to_payload(), sort_keys=True).encode("utf-8")
                ),
                ctypes.create_string_buffer(digest),
            )
        canonical, payload, pack_digest = records[key]
        receipt = ctypes.cast(output, ctypes.POINTER(RecordReceipt)).contents
        receipt.canonical_name = ctypes.addressof(canonical)
        receipt.canonical_name_count = len(canonical.value)
        receipt.record_json = ctypes.addressof(payload)
        receipt.record_json_count = len(payload.value)
        receipt.pack_checksum = ctypes.addressof(pack_digest)
        receipt.pack_checksum_count = len(pack_digest.value)
        return _native.STATUS_SUCCESS

    library.generativeqc_builtin_basis_resolve_name_v1 = resolve
    library.generativeqc_bundled_basis_catalog_sha256 = checksum
    library.generativeqc_builtin_basis_record_query_v1 = record_query


def install_registry_stub(
    library: Any, properties: Any, *, supports_batch: bool = True
) -> None:
    """Supply selected-library metadata without replacing global public discovery.

    Carrier IDs/families follow the public manifest. A property set, or a callable
    from carrier ID to a property set, controls the test's declared provider view.
    Both registry calls share the same manifest carriers; real native lookup
    and provenance are covered by compiled tests.
    """
    families = {
        "hartree_fock": _native.METHOD_FAMILY_HARTREE_FOCK,
        "density_functional": _native.METHOD_FAMILY_DENSITY_FUNCTIONAL,
        "coupled_cluster": _native.METHOD_FAMILY_COUPLED_CLUSTER,
        "perturbation": _native.METHOD_FAMILY_PERTURBATION,
        "semiempirical": _native.METHOD_FAMILY_SEMIEMPIRICAL,
    }

    by_name = {
        name.encode("ascii"): method
        for method, name in manifest.METHOD_ID_TO_NAME.items()
    }

    def lookup(name: bytes, output: Any) -> int:
        method = by_name.get(name)
        if method is None or output is None:
            return _native.STATUS_INVALID_ARGUMENT
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int32))[0] = method
        return _native.STATUS_SUCCESS

    def query(method: int, output: Any) -> int:
        metadata = manifest.METHOD_METADATA[manifest.METHOD_ID_TO_NAME[method]]
        enabled = properties(method) if callable(properties) else properties
        record = ctypes.cast(
            output, ctypes.POINTER(_native.MethodCapabilitiesDescriptor)
        ).contents
        record.method = method
        record.family = families[metadata["family"]]
        record.available = 1
        record.supports_batch = int(supports_batch)
        record.supported_properties = (
            _native.PROPERTY_ENERGY if "energy" in enabled else 0
        ) | (_native.PROPERTY_FORCES if "forces" in enabled else 0)
        return _native.STATUS_SUCCESS

    if not hasattr(library, "generativeqc_builtin_basis_resolve_name_v1"):
        install_basis_name_stub(library)
    library.generativeqc_method_from_name = lookup
    library.generativeqc_method_get_capabilities = query

    # Facade doubles declare explicit successful misses, never obsolete
    # missing-symbol compatibility. Linked-graph tests inject real receipts.
    def catalog_miss(*args: Any) -> int:
        return _native.STATUS_SUCCESS

    def registry_miss(name: Any, count: int, output: Any) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int32))[0] = 0
        return _native.STATUS_SUCCESS

    def plan_miss(*args: Any) -> int:
        ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_uint32))[0] = 0
        return _native.STATUS_SUCCESS

    if not hasattr(library, "generativeqc_ks_catalog_lookup_v3"):
        library.generativeqc_ks_catalog_lookup_v3 = catalog_miss
    if not hasattr(library, "generativeqc_ks_catalog_registry_carrier_v1"):
        library.generativeqc_ks_catalog_registry_carrier_v1 = registry_miss
    if not hasattr(library, "generativeqc_ks_catalog_plan_v1"):
        library.generativeqc_ks_catalog_plan_v1 = plan_miss
    if not hasattr(library, "generativeqc_correlation_convergence_query_v1"):
        install_correlation_policy_stub(library)
    if not hasattr(library, "generativeqc_scf_defaults_query_v1"):
        install_scf_defaults_stub(library)



def raw_basis_template_oracle(library: Any, basis: Any) -> Any:
    """Explicit independent CPU reference adapter; never used by the facade."""
    from generativeqc import Atom

    def create(context: Any, descriptor: Any, template: Any, output: Any) -> int:
        del template
        raw = _native.SystemDescriptor.from_buffer_copy(
            ctypes.string_at(descriptor, ctypes.sizeof(_native.SystemDescriptor))
        )
        atoms = tuple(
            Atom(atom.atomic_number, (atom.x, atom.y, atom.z))
            for atom in raw.atoms[: raw.atom_count]
        )
        shells = basis.shells_for(atoms)
        descriptors = []
        primitives = []
        for shell in shells:
            descriptors.append(
                _native.ShellDescriptor(
                    shell.atom_index,
                    shell.angular_momentum,
                    len(primitives),
                    len(shell.primitives),
                )
            )
            primitives.extend(
                _native.PrimitiveDescriptor(p.exponent, p.coefficient)
                for p in shell.primitives
            )
        shell_array = (_native.ShellDescriptor * len(descriptors))(*descriptors)
        primitive_array = (_native.PrimitiveDescriptor * len(primitives))(*primitives)
        raw.shells, raw.shell_count = shell_array, len(shell_array)
        raw.primitives, raw.primitive_count = primitive_array, len(primitive_array)
        return library.generativeqc_system_create(context, ctypes.byref(raw), output)

    return create
