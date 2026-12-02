"""Private selected-library transport for native paired seed transactions."""

from __future__ import annotations

import ctypes as ct
import math
from typing import Any

from . import _native
from ._metadata_native import bind
from ._precision_seed_lease import (
    AuditSeedAction,
    AuditSeedRole,
    _AuditSeedActionReceipt,
)


class _Receipt(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("numeric_bytes", ct.c_uint64),
        ("largest_density_bytes", ct.c_uint64),
        ("total_numeric_bytes", ct.c_uint64),
        ("present", ct.c_uint32),
        ("identity_matches", ct.c_uint32),
    ]


class _AuditControls(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("role", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("energy_tolerance", ct.c_double),
        ("density_tolerance", ct.c_double),
        ("screening_tolerance", ct.c_double),
    ]


_PREFIX = "generativeqc_internal_precision_seed_history_"
_CREATE = ct.CFUNCTYPE(ct.c_int, ct.c_uint32, ct.c_uint64, ct.POINTER(ct.c_void_p))
_APPLY = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_uint32,
    ct.c_uint32,
    ct.c_void_p,
    ct.c_char_p,
    ct.c_uint64,
    ct.POINTER(_Receipt),
)
_DESTROY = ct.CFUNCTYPE(None, ct.c_void_p)
_AUDIT_ACTION = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_uint32,
    ct.c_uint32,
    ct.c_char_p,
    ct.POINTER(_AuditSeedActionReceipt),
)
_RESTORE_CANDIDATE_CONSUME = ct.CFUNCTYPE(
    ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_char_p, ct.c_uint32
)
_Transport = _native.KsTransportDiagnosticDescriptor
_SUSPEND = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.POINTER(ct.c_void_p),
    ct.c_char_p,
    ct.c_uint64,
    ct.POINTER(_Receipt),
    ct.POINTER(_Transport),
    ct.c_uint32,
)
_REPLAY_BYTES = ct.CFUNCTYPE(ct.c_uint64, ct.c_void_p)
_SUSPEND_REPLAY = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.POINTER(ct.c_void_p),
    ct.c_char_p,
    ct.c_uint64,
    ct.c_uint64,
    ct.POINTER(_Receipt),
    ct.POINTER(_Transport),
    ct.c_uint32,
)
_RESUME = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_void_p,
    ct.c_char_p,
    ct.c_uint32,
    ct.c_uint32,
    ct.POINTER(ct.c_void_p),
)
_AUDIT_SUSPEND = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_uint32,
    ct.POINTER(ct.c_void_p),
    ct.c_char_p,
    ct.c_uint64,
    ct.POINTER(_Receipt),
)
_PREPARE_AUDITOR = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_void_p,
    ct.c_char_p,
    ct.c_uint32,
    ct.c_uint32,
    ct.POINTER(ct.c_double),
    ct.c_uint64,
    ct.POINTER(_AuditControls),
    ct.POINTER(ct.c_void_p),
)


def _functions(library: Any) -> tuple:
    functions = tuple(
        bind(library, f"{_PREFIX}{name}_v1", prototype)
        for name, prototype in (
            ("create", _CREATE),
            ("apply", _APPLY),
            ("destroy", _DESTROY),
            ("audit_action", _AUDIT_ACTION),
        )
    )
    if any(function is None for function in functions):
        raise RuntimeError(
            "selected native library lacks required paired precision seed history"
        )
    return functions


class PairedSeedSnapshots:
    """Own one native history; never pass handles across loaded runtimes."""

    def __init__(self, library: Any, audit_slots: int, maximum_bytes: int) -> None:
        self._handle = ct.c_void_p()
        self._library = library
        create, self._apply, self._destroy, self._audit_action = _functions(library)
        status = create(audit_slots, maximum_bytes, ct.byref(self._handle))
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError("cannot allocate native precision seed history")
        _native.check(library, status)
        if not self._handle:
            raise RuntimeError("native precision seed history returned no handle")

    def require(self, library: Any) -> None:
        if getattr(self._library, "_handle", id(self._library)) != getattr(
            library, "_handle", id(library)
        ):
            raise ValueError(
                "precision seed history belongs to a different native library"
            )
        _functions(library)

    def restore_candidate_and_consume(
        self, batch: Any, identity: bytes, *, expected_present: bool
    ) -> None:
        """Restore candidate slot 0 and retire it atomically on native success."""
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        self.require(batch._library)
        restore = bind(
            batch._library,
            f"{_PREFIX}restore_candidate_consume_v1",
            _RESTORE_CANDIDATE_CONSUME,
        )
        if restore is None:
            raise RuntimeError(
                "selected native library lacks atomic candidate seed restore-and-consume"
            )
        status = restore(self._handle, batch._batch, identity, int(expected_present))
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError("candidate seed restore exceeds native resource capacity")
        _native.check(self._library, status, context=batch._context)

    def _call(
        self,
        action: int,
        slot: int,
        identity: bytes | None = None,
        batch: Any = None,
        envelope: int = 0,
    ) -> _Receipt:
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        if batch is not None:
            self.require(batch._library)
        receipt = _Receipt(ct.sizeof(_Receipt), _native.ABI_VERSION)

        def invoke() -> int:
            return self._apply(
                self._handle,
                action,
                slot,
                None if batch is None else batch._batch,
                identity,
                envelope,
                ct.byref(receipt),
            )

        if action == 2:
            from .checkpoint import _restore_seed_call

            status = _restore_seed_call(
                batch,
                invoke,
                native_managed=getattr(batch, "_resource_prepare", None) is not None,
            )
        else:
            status = invoke()
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError(
                "precision seed history exceeds maximum_seed_bytes or native capacity"
            )
        _native.check(
            self._library, status, context=None if batch is None else batch._context
        )
        self._check_receipt(receipt)
        return receipt

    @staticmethod
    def _check_receipt(receipt: _Receipt) -> None:
        if (
            receipt.struct_size != ct.sizeof(_Receipt)
            or receipt.abi_version != _native.ABI_VERSION
            or receipt.present not in (0, 1)
            or receipt.identity_matches > receipt.present
            or not receipt.largest_density_bytes
            <= receipt.numeric_bytes
            <= receipt.total_numeric_bytes
            or (not receipt.present and receipt.numeric_bytes)
        ):
            raise RuntimeError("invalid native precision seed history receipt")

    def query(self, slot: int, identity: bytes | None = None) -> _Receipt:
        return self._call(0, slot, identity)

    def capture(
        self, slot: int, batch: Any, identity: bytes, envelope: int
    ) -> _Receipt:
        return self._call(1, slot, identity, batch, envelope)

    def require_suspend(self, library: Any) -> Any:
        """Require the suspension protocol without touching a batch handle."""
        self.require(library)
        suspend = bind(library, f"{_PREFIX}suspend_v1", _SUSPEND)
        if suspend is None:
            raise RuntimeError(
                "selected native library lacks precision candidate suspension"
            )
        return suspend

    def replay_bytes(self, batch: Any) -> int:
        """Price only replay paths that the selected runtime can fully consume."""
        self.require(batch._library)
        functions = (
            ("replay_bytes", _REPLAY_BYTES),
            ("suspend_replay", _SUSPEND_REPLAY),
            ("resume", _RESUME),
        )
        quote, suspend, resume = (
            bind(batch._library, f"{_PREFIX}{name}_v1", prototype)
            for name, prototype in functions
        )
        return 0 if None in (quote, suspend, resume) else quote(batch._batch)

    def resume(
        self, batch: Any, identity: bytes, *, present: bool, updates: bool
    ) -> None:
        """Rebuild and restore in one native transaction on the dormant shell."""
        self.require(batch._library)
        resume = bind(batch._library, f"{_PREFIX}resume_v1", _RESUME)
        if resume is None:
            raise RuntimeError(
                "selected native library lacks precision candidate replay"
            )
        status = resume(
            self._handle,
            batch._context,
            identity,
            int(present),
            int(updates),
            ct.byref(batch._batch),
        )
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError(
                "precision candidate replay exceeds native resource capacity"
            )
        _native.check(self._library, status, context=batch._context)
        if not batch._batch.value:
            raise RuntimeError("native precision candidate replay returned no owner")

    def suspend(
        self, batch: Any, identity: bytes, envelope: int, *, replay_bytes: int = 0
    ) -> Any:
        """Replace candidate history and consume its native batch as one transaction."""
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        suspend = self.require_suspend(batch._library)
        extra = ()
        if replay_bytes:
            suspend = bind(
                batch._library, f"{_PREFIX}suspend_replay_v1", _SUSPEND_REPLAY
            )
            if suspend is None:
                raise RuntimeError(
                    "selected native library lacks precision replay suspension"
                )
            extra = (replay_bytes,)
        count = batch.system_count
        receipt = _Receipt(ct.sizeof(_Receipt), _native.ABI_VERSION)
        transport = (_Transport * count)()
        for record in transport:
            record.struct_size = ct.sizeof(_Transport)
            record.abi_version = _native.ABI_VERSION
        status = suspend(
            self._handle,
            ct.byref(batch._batch),
            identity,
            envelope,
            *extra,
            ct.byref(receipt),
            transport,
            count,
        )
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError(
                "precision seed history exceeds maximum_seed_bytes or native capacity"
            )
        _native.check(self._library, status, context=batch._context)
        self._check_receipt(receipt)
        warm_enabled = bool(batch._warm_state.enabled)
        if (
            batch._batch.value
            or (warm_enabled and not receipt.identity_matches)
            or (not warm_enabled and (receipt.present or receipt.identity_matches))
        ):
            raise RuntimeError(
                "native precision suspension did not consume the candidate"
            )
        return transport

    def require_audit_suspend(self, library: Any) -> Any:
        """Require the current native consume ABI for eligible auditor batches."""
        self.require(library)
        suspend = bind(
            library,
            f"{_PREFIX}suspend_audit_v1",
            _AUDIT_SUSPEND,
        )
        if suspend is None:
            raise RuntimeError(
                "selected native library lacks precision auditor suspension"
            )
        return suspend

    def suspend_audit(
        self, slot: int, batch: Any, identity: bytes, envelope: int
    ) -> _Receipt:
        """Replace one auditor slot and consume its exclusive native batch atomically."""
        if type(slot) is not int or slot <= 0:
            raise ValueError("precision auditor history requires a nonzero slot")
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        self.require(batch._library)
        suspend = self.require_audit_suspend(batch._library)
        receipt = _Receipt(ct.sizeof(_Receipt), _native.ABI_VERSION)
        status = suspend(
            self._handle,
            slot,
            ct.byref(batch._batch),
            identity,
            envelope,
            ct.byref(receipt),
        )
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError(
                "precision seed history exceeds maximum_seed_bytes or native capacity"
            )
        _native.check(self._library, status, context=batch._context)
        self._check_receipt(receipt)
        if batch._batch.value or not receipt.identity_matches:
            raise RuntimeError(
                "native precision auditor suspension did not consume its batch"
            )
        return receipt

    def prepare_auditor(
        self,
        source: Any,
        candidate_identity: bytes,
        index: int,
        role: AuditSeedRole,
        coordinates: Any,
    ) -> tuple[ct.c_void_p, _AuditControls] | None:
        """Prepare an independent item from the retained native KS recipe.

        NOT_IMPLEMENTED is the bounded non-admission signal; other native
        failures remain visible and never fall back after partial preparation.
        """
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        self.require(source._library)
        prepare = bind(
            source._library,
            f"{_PREFIX}prepare_auditor_v1",
            _PREPARE_AUDITOR,
        )
        if prepare is None:
            return None
        values = tuple(float(value) for value in coordinates)
        if not values:
            raise ValueError("native precision auditor requires coordinates")
        storage = (ct.c_double * len(values))(*values)
        controls = _AuditControls(
            ct.sizeof(_AuditControls), _native.ABI_VERSION, int(role), 0, 0.0, 0.0, 0.0
        )
        batch = ct.c_void_p()
        status = prepare(
            self._handle,
            source._context,
            candidate_identity,
            index,
            int(role),
            storage,
            len(values),
            ct.byref(controls),
            ct.byref(batch),
        )
        if status == _native.STATUS_NOT_IMPLEMENTED:
            return None
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError("native precision auditor exceeds resource capacity")
        _native.check(self._library, status, context=source._context)
        if not batch.value:
            raise RuntimeError("native precision auditor returned no prepared owner")
        if (
            controls.struct_size != ct.sizeof(_AuditControls)
            or controls.abi_version != _native.ABI_VERSION
            or controls.role != int(role)
            or controls.reserved != 0
            or not all(
                math.isfinite(value) and value > 0.0
                for value in (
                    controls.energy_tolerance,
                    controls.density_tolerance,
                    controls.screening_tolerance,
                )
            )
        ):
            source._library.generativeqc_batch_destroy(batch)
            raise RuntimeError("native precision auditor returned invalid controls")
        return batch, controls

    def restore(self, slot: int, batch: Any, identity: bytes) -> None:
        self._call(2, slot, identity, batch)

    def audit_action(
        self, slot: int, role: AuditSeedRole, identity: bytes
    ) -> AuditSeedAction:
        """Read a native lease disposition without inspecting slot state in Python."""
        if not self._handle:
            raise RuntimeError("native precision seed history is closed")
        receipt = _AuditSeedActionReceipt(
            ct.sizeof(_AuditSeedActionReceipt), _native.ABI_VERSION
        )
        _native.check(
            self._library,
            self._audit_action(
                self._handle, slot, int(role), identity, ct.byref(receipt)
            ),
        )
        try:
            action = AuditSeedAction(receipt.action)
        except ValueError as error:
            raise RuntimeError(
                "invalid native precision history audit action"
            ) from error
        if (
            receipt.struct_size != ct.sizeof(_AuditSeedActionReceipt)
            or receipt.abi_version != _native.ABI_VERSION
            or receipt.policy_version != 1
            or (
                role == AuditSeedRole.FALLBACK_VERIFICATION
                and action == AuditSeedAction.RESTORE
            )
            or (role == AuditSeedRole.AUDIT and action == AuditSeedAction.KEEP_COLD)
        ):
            raise RuntimeError("invalid native precision history audit receipt")
        return action

    def drop(self, slot: int) -> None:
        self._call(3, slot)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._destroy(handle)

    def __del__(self) -> None:
        self.close()
