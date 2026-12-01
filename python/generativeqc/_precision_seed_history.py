"""Private selected-library transport for native paired seed transactions."""

from __future__ import annotations

import ctypes as ct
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
        return receipt

    def query(self, slot: int, identity: bytes | None = None) -> _Receipt:
        return self._call(0, slot, identity)

    def capture(
        self, slot: int, batch: Any, identity: bytes, envelope: int
    ) -> _Receipt:
        return self._call(1, slot, identity, batch, envelope)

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
