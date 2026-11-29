"""Selected-library transport for precision seed-lease byte admission."""

from __future__ import annotations

import ctypes as ct
from enum import IntEnum
from typing import Any

from . import _native

UINT64_MAX = (1 << 64) - 1
_LEASE_POLICY = "generativeqc_internal_precision_seed_lease_bytes_fit_v1"
_AUDIT_SEED_ACTION = "generativeqc_precision_audit_seed_action_query_v1"


class AuditSeedRole(IntEnum):
    """Scientific role of the independent precision reference solve."""

    AUDIT = 0
    FALLBACK_VERIFICATION = 1


class AuditSeedAction(IntEnum):
    """Native disposition for an existing independent audit-seed lease."""

    COLD = 0
    RESTORE = 1
    DROP_STALE = 2
    KEEP_COLD = 3


class _AuditSeedActionContext(ct.Structure):
    """Versioned audit role and lease-identity facts supplied to native code."""

    _fields_ = [
        (name, ct.c_uint32)
        for name in (
            "struct_size",
            "abi_version",
            "role",
            "seed_present",
            "identity_matches",
        )
    ]


class _AuditSeedActionReceipt(ct.Structure):
    """Typed native instruction that never takes ownership of the lease."""

    _fields_ = [
        (name, ct.c_uint32)
        for name in ("struct_size", "abi_version", "policy_version", "action")
    ]


def require_precision_seed_lease_policy(library: Any) -> Any:
    """Require native ownership of bounded precision seed-history admission."""
    query = getattr(library, _LEASE_POLICY, None)
    if query is None:
        raise NotImplementedError(
            "native library lacks required precision seed-lease byte policy"
        )
    query.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_uint64]
    query.restype = ct.c_int32
    return query


def precision_seed_lease_bytes_fit(
    library: Any, required_bytes: int, optional_bytes: int, maximum_bytes: int
) -> bool:
    """Ask the selected native owner whether optional seed bytes may be retained."""
    values = (required_bytes, optional_bytes, maximum_bytes)
    if any(
        type(value) is not int or value < 0 or value > UINT64_MAX for value in values
    ):
        raise ValueError(
            "precision seed-lease byte counts must be nonnegative uint64 values"
        )
    result = require_precision_seed_lease_policy(library)(*values)
    if result not in (0, 1):
        raise RuntimeError(
            "native precision seed-lease policy returned an invalid decision"
        )
    return bool(result)


def require_precision_audit_seed_action(library: Any) -> Any:
    """Require native audit-seed disposition before prepared-fleet work."""
    query = getattr(library, _AUDIT_SEED_ACTION, None)
    if query is None:
        raise NotImplementedError(
            "native library lacks required precision audit-seed action query"
        )
    return query


def decide_precision_audit_seed_action(
    library: Any,
    role: AuditSeedRole,
    *,
    seed_present: bool,
    identity_matches: bool,
) -> AuditSeedAction:
    """Ask native policy to restore, drop, or keep an independent seed cold.

    The Python owner supplies lease facts and executes the returned instruction;
    the native query owns the role/identity disposition matrix.
    """
    if type(role) is not AuditSeedRole:
        raise TypeError("audit seed role must be an AuditSeedRole")
    if type(seed_present) is not bool or type(identity_matches) is not bool:
        raise TypeError("audit seed presence and identity facts must be bools")
    if identity_matches and not seed_present:
        raise ValueError("audit seed identity cannot match when no seed is present")
    query = require_precision_audit_seed_action(library)
    query.argtypes = [
        ct.POINTER(_AuditSeedActionContext),
        ct.POINTER(_AuditSeedActionReceipt),
    ]
    query.restype = ct.c_int
    context = _AuditSeedActionContext(
        ct.sizeof(_AuditSeedActionContext),
        _native.ABI_VERSION,
        int(role),
        int(seed_present),
        int(identity_matches),
    )
    receipt = _AuditSeedActionReceipt(
        ct.sizeof(_AuditSeedActionReceipt), _native.ABI_VERSION
    )
    _native.check(library, query(ct.byref(context), ct.byref(receipt)))
    try:
        action = AuditSeedAction(receipt.action)
    except ValueError as error:
        raise RuntimeError(
            "native precision audit-seed query returned an invalid action"
        ) from error
    expected = (
        AuditSeedAction.COLD
        if not seed_present
        else AuditSeedAction.DROP_STALE
        if not identity_matches
        else AuditSeedAction.RESTORE
        if role == AuditSeedRole.AUDIT
        else AuditSeedAction.KEEP_COLD
    )
    if (
        receipt.struct_size != ct.sizeof(_AuditSeedActionReceipt)
        or receipt.abi_version != _native.ABI_VERSION
        or receipt.policy_version != 1
        or action != expected
    ):
        raise RuntimeError(
            "native precision audit-seed query returned an inconsistent receipt"
        )
    return action
