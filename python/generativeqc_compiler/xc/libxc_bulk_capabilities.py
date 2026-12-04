"""Machine-readable qualification claims for the bulk Libxc compiler inventory.

The #912 bulk importer proves a compiler-facing semilocal representation. The
source-controlled independent fixtures and tests additionally qualify energy,
vxc and packed fxc for both spin layouts on the declared interior domain.

Higher qualifications are evidence-driven and fail closed. Source emission is
not compilation, compilation is not runtime validation, and no molecular or
public-method claim is inferred from an earlier stage.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from generativeqc_compiler.common import paths
from generativeqc_compiler.common.evidence import canonical_hash, validate_outcome
from generativeqc_compiler.common.provenance import file_hash

from . import libxc_bulk, libxc_production_domain
from .libxc_maple import MapleImportError

_ORIGINAL_READ_CATALOG = libxc_bulk.read_catalog
_ORIGINAL_SOURCE_HASHES = paths.source_hashes
_ORIGINAL_FILE_HASH = file_hash
_INTEGRAL_CAPABILITY_FILES = (
    "integral/__init__.py",
    "integral/expr.py",
    "integral/scalar_c.py",
    "integral/cuda.py",
)
_CACHE_LOCK = threading.RLock()
# Read-only process-local caches validated by filesystem stat signatures.
# Any monkeypatch of read_catalog/source_hashes/file_hash or any on-disk edit
# bypasses or invalidates these caches immediately.
_CATALOG_CACHE: (
    tuple[
        tuple[str, tuple[int, int, int, int, int]],
        dict[str, Any],
        dict[str, dict[str, Any]],
    ]
    | None
) = None
_SOURCE_IDENTITY_CACHE: (
    tuple[
        tuple[str, tuple[int, int, int, int, int]],
        str,
        tuple[tuple[str, str], ...],
        str,
    ]
    | None
) = None


def _read_catalog_and_index() -> tuple[
    Mapping[str, Any],
    dict[str, dict[str, Any]],
    tuple[str, tuple[int, int, int, int, int]] | None,
]:
    """Return (catalog, records_by_name, cache_key) for read-only capability queries."""
    global _CATALOG_CACHE
    if libxc_bulk.read_catalog is _ORIGINAL_READ_CATALOG:
        catalog_path = libxc_bulk.CATALOG_PATH
        st = os.stat(catalog_path)
        sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        cache_key = (str(catalog_path), sig)
        with _CACHE_LOCK:
            if _CATALOG_CACHE is not None and _CATALOG_CACHE[0] == cache_key:
                return _CATALOG_CACHE[1], _CATALOG_CACHE[2], cache_key
        catalog = libxc_bulk.read_catalog()
        records = {record["name"]: record for record in catalog["registrations"]}
        st_after = os.stat(catalog_path)
        sig_after = (
            st_after.st_dev,
            st_after.st_ino,
            st_after.st_size,
            st_after.st_mtime_ns,
            st_after.st_ctime_ns,
        )
        if sig_after == sig:
            with _CACHE_LOCK:
                _CATALOG_CACHE = (cache_key, catalog, records)
            return catalog, records, cache_key
        return catalog, records, None
    catalog = libxc_bulk.read_catalog()
    records = {record["name"]: record for record in catalog["registrations"]}
    return catalog, records, None


CAPABILITY_SCHEMA = "generativeqc.libxc-bulk-capability.v2"
STAGE_EVIDENCE_SCHEMA = "generativeqc.libxc-bulk-stage-evidence.v1"
CLAIM_LEVEL = "pointwise-validated"
POINTWISE_EVIDENCE = "pyscf-2.14.0/libxc-7.0.0-both-spin-e-vxc-fxc"
SPIN_LAYOUTS = ("polarized", "unpolarized")
VALIDATED_OUTPUTS = ("energy", "vxc", "fxc")
SOURCE_EMITTERS = ("c", "cuda")
CAPABILITY_STAGES = (
    "graph-imported",
    CLAIM_LEVEL,
    "compiled-cpu",
    "compiled-cuda",
    "production-domain",
    "gpu-runtime",
    "molecular-scf",
    "forces",
    "response",
    "public-method",
)
BASE_QUALIFIED_STAGES = ("graph-imported", CLAIM_LEVEL)
# Each outer tuple is an AND requirement. Entries within one inner tuple are OR.
STAGE_REQUIREMENTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "graph-imported": (),
    CLAIM_LEVEL: (("graph-imported",),),
    "compiled-cpu": ((CLAIM_LEVEL,),),
    "compiled-cuda": ((CLAIM_LEVEL,),),
    "production-domain": ((CLAIM_LEVEL,),),
    "gpu-runtime": (("compiled-cuda",),),
    "molecular-scf": (
        ("production-domain",),
        ("compiled-cpu", "gpu-runtime"),
    ),
    "forces": (("molecular-scf",),),
    "response": (("molecular-scf",),),
    "public-method": (("molecular-scf",),),
}
UNQUALIFIED_STAGES = tuple(
    stage for stage in CAPABILITY_STAGES if stage not in BASE_QUALIFIED_STAGES
)


@dataclass(frozen=True)
class StageEvidence:
    """One validated evidence envelope attached to a qualification stage."""

    stage: str
    status: str
    evidence: str | None
    reason: str | None
    qualification: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": self.stage,
            "status": self.status,
            "evidence": self.evidence,
            "reason": self.reason,
        }
        if self.qualification is not None:
            payload["qualification"] = deepcopy(self.qualification)
        return payload


@dataclass(frozen=True)
class BulkFunctionalCapability:
    """Exact qualification boundary for one imported Libxc registration."""

    name: str
    family: str
    libxc_id: int
    entry: str
    owner: str
    flags: str
    identity: str
    qualified_stages: tuple[str, ...]
    stage_evidence: tuple[StageEvidence, ...] = ()
    domain: str = libxc_bulk.BULK_SEMANTICS
    claim_level: str = CLAIM_LEVEL
    spin_layouts: tuple[str, ...] = SPIN_LAYOUTS
    validated_outputs: tuple[str, ...] = VALIDATED_OUTPUTS
    source_emitters: tuple[str, ...] = SOURCE_EMITTERS
    evidence: str = POINTWISE_EVIDENCE

    @property
    def unqualified_stages(self) -> tuple[str, ...]:
        return tuple(
            stage for stage in CAPABILITY_STAGES if stage not in self.qualified_stages
        )

    @property
    def ready_stages(self) -> tuple[str, ...]:
        """Return evidence-ready stages while retaining structural blockers."""
        qualified = set(self.qualified_stages)
        return tuple(
            stage
            for stage in CAPABILITY_STAGES
            if stage not in qualified
            and _requirements_met(stage, qualified)
            and not (
                stage == "production-domain"
                and not self.production_domain_profile.eligible
            )
        )

    @property
    def public_dft(self) -> bool:
        """Public admission is explicit evidence, never inferred from SCF alone."""
        return "public-method" in self.qualified_stages

    @property
    def required_ingredients(self) -> tuple[str, ...]:
        """Return physical feature families required by the Libxc registration."""
        return _required_ingredients(self.family, self.flags)

    @property
    def production_domain_profile(
        self,
    ) -> libxc_production_domain.ProductionDomainProfile:
        """Return the exact boundary matrix required for domain promotion."""
        return libxc_production_domain.qualification_profile(
            self.family, self.required_ingredients
        )

    def to_payload(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable capability record."""
        return {
            "schema": CAPABILITY_SCHEMA,
            "identity": self.identity,
            "name": self.name,
            "family": self.family,
            "libxc_id": self.libxc_id,
            "entry": self.entry,
            "owner": self.owner,
            "flags": self.flags,
            "required_ingredients": list(self.required_ingredients),
            "production_domain_profile": self.production_domain_profile.to_payload(),
            "domain": self.domain,
            "claim_level": self.claim_level,
            "qualified_stages": list(self.qualified_stages),
            "ready_stages": list(self.ready_stages),
            "spin_layouts": list(self.spin_layouts),
            "validated_outputs": list(self.validated_outputs),
            "source_emitters": list(self.source_emitters),
            "evidence": self.evidence,
            "stage_evidence": [
                stage_evidence.to_payload() for stage_evidence in self.stage_evidence
            ],
            "unqualified_stages": list(self.unqualified_stages),
            "public_dft": self.public_dft,
        }


def _imported_record(
    name: str,
    catalog: Mapping[str, Any] | None = None,
    *,
    records: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        raise MapleImportError("bulk capability requires a non-empty registration name")
    if records is None:
        if catalog is None:
            catalog, records, _ = _read_catalog_and_index()
        else:
            records = {record["name"]: record for record in catalog["registrations"]}
    key = name.upper()
    if key not in records:
        raise MapleImportError(f"unknown bulk Libxc registration: {name!r}")
    record = records[key]
    if record["graph_status"] != "imported":
        raise MapleImportError(
            f"bulk Libxc registration is not claimable: {record['reason']}"
        )
    return record


def _capability_source_identity(
    catalog: Mapping[str, Any],
    *,
    catalog_sig: tuple[str, tuple[int, int, int, int, int]] | None = None,
) -> str:
    """Bind proof to pinned scientific inputs and the executing compiler bytes.

    This conservative source inventory uses stable logical paths in both wheels
    and checkouts. Compute it once per bulk query, without lowering any Graph or
    importing a native runtime. Edits to these inputs invalidate previously attached proof. Integral shell
    recurrences, schedules and tuning publication are not XC scalar dependencies;
    only Graph algebra and scalar C/CUDA emission belong to this inventory.
    Native endpoint receipts retain their separate whole-build identity checks.
    """
    global _SOURCE_IDENTITY_CACHE
    hash_fn = paths.cached_file_hash if file_hash is _ORIGINAL_FILE_HASH else file_hash
    compiler_sources = {
        **paths.source_hashes("common", "xc"),
        **{
            "python/generativeqc_compiler/" + name: hash_fn(paths.PACKAGE / name)
            for name in _INTEGRAL_CAPABILITY_FILES
        },
    }
    provider = libxc_bulk.SOURCE_ASSET
    if (
        catalog_sig is not None
        and paths.source_hashes is _ORIGINAL_SOURCE_HASHES
        and file_hash is _ORIGINAL_FILE_HASH
    ):
        source_items = tuple(compiler_sources.items())
        with _CACHE_LOCK:
            if (
                _SOURCE_IDENTITY_CACHE is not None
                and _SOURCE_IDENTITY_CACHE[0] == catalog_sig
                and _SOURCE_IDENTITY_CACHE[1] == provider
                and _SOURCE_IDENTITY_CACHE[2] == source_items
            ):
                return _SOURCE_IDENTITY_CACHE[3]
        digest = canonical_hash(
            {
                "schema": "generativeqc.libxc-bulk-capability-sources.v2",
                "provider": provider,
                "upstream": catalog["upstream"],
                "source_files": catalog["source_files"],
                "importer_semantics": catalog["importer_semantics"],
                "parameter_binding_semantics": catalog["parameter_binding_semantics"],
                "compiler_sources": compiler_sources,
            }
        )
        with _CACHE_LOCK:
            _SOURCE_IDENTITY_CACHE = (catalog_sig, provider, source_items, digest)
        return digest
    return canonical_hash(
        {
            "schema": "generativeqc.libxc-bulk-capability-sources.v2",
            "provider": libxc_bulk.SOURCE_ASSET,
            "upstream": catalog["upstream"],
            "source_files": catalog["source_files"],
            "importer_semantics": catalog["importer_semantics"],
            "parameter_binding_semantics": catalog["parameter_binding_semantics"],
            "compiler_sources": compiler_sources,
        }
    )


def _capability_identity(record: Mapping[str, Any], source_identity: str) -> str:
    return canonical_hash(
        {
            "schema": CAPABILITY_SCHEMA,
            "registration": {
                key: value
                for key, value in record.items()
                if key not in ("graph_status", "graph_nodes", "pointwise_validated")
            },
            "source_identity": source_identity,
            "domain": libxc_bulk.BULK_SEMANTICS,
        }
    )


def _required_ingredients(family: str, flags: str) -> tuple[str, ...]:
    ingredients = ["rho"]
    if family in ("gga", "mgga"):
        ingredients.append("sigma")
    if "XC_FLAGS_NEEDS_LAPLACIAN" in flags:
        ingredients.append("laplacian")
    if "XC_FLAGS_NEEDS_TAU" in flags:
        ingredients.append("tau")
    return tuple(ingredients)


def _requirements_met(stage: str, qualified: set[str]) -> bool:
    return all(
        any(prerequisite in qualified for prerequisite in alternatives)
        for alternatives in STAGE_REQUIREMENTS[stage]
    )


def _normalize_stage_evidence(
    identity: str,
    evidence: Mapping[str, Any] | None,
    *,
    production_profile: libxc_production_domain.ProductionDomainProfile,
) -> tuple[StageEvidence, ...]:
    if evidence is None:
        return ()
    if not isinstance(evidence, Mapping):
        raise TypeError("stage evidence must be a stage-to-envelope mapping")

    unknown = set(evidence) - set(CAPABILITY_STAGES)
    if unknown:
        raise ValueError(f"unknown capability stage evidence: {sorted(unknown)!r}")
    intrinsic = set(evidence) & set(BASE_QUALIFIED_STAGES)
    if intrinsic:
        raise ValueError(
            "graph-imported and pointwise-validated are intrinsic bulk evidence "
            "and cannot be overridden"
        )

    normalized = []
    for stage in CAPABILITY_STAGES:
        if stage not in evidence:
            continue
        payload = evidence[stage]
        if not isinstance(payload, dict):
            raise TypeError(f"{stage} evidence must be a mapping")
        if payload.get("schema") != STAGE_EVIDENCE_SCHEMA:
            raise ValueError(f"{stage} evidence has unsupported schema")
        if payload.get("subject_identity") != identity:
            raise ValueError(f"{stage} evidence subject identity mismatch")
        if payload.get("stage") != stage:
            raise ValueError(f"{stage} evidence stage mismatch")
        validate_outcome(payload)
        evidence_ref = payload.get("evidence")
        if payload["status"] == "pass" and (
            not isinstance(evidence_ref, str) or not evidence_ref.strip()
        ):
            raise ValueError(f"{stage} pass requires a non-empty evidence reference")
        qualification = payload.get("qualification")
        if stage == "production-domain" and (
            payload["status"] == "pass" or qualification is not None
        ):
            libxc_production_domain.validate_qualification(
                qualification, production_profile
            )
        normalized.append(
            StageEvidence(
                stage=stage,
                status=payload["status"],
                evidence=evidence_ref,
                reason=payload.get("reason"),
                qualification=(
                    deepcopy(dict(qualification))
                    if isinstance(qualification, Mapping)
                    else None
                ),
            )
        )
    return tuple(normalized)


def _qualified_stages(
    evidence: tuple[StageEvidence, ...], *, pointwise_validated: bool
) -> tuple[str, ...]:
    qualified = set(
        BASE_QUALIFIED_STAGES if pointwise_validated else ("graph-imported",)
    )
    by_stage = {item.stage: item for item in evidence}
    for stage in CAPABILITY_STAGES:
        if stage in qualified:
            continue
        item = by_stage.get(stage)
        if (
            item is not None
            and item.status == "pass"
            and _requirements_met(stage, qualified)
        ):
            qualified.add(stage)
    return tuple(stage for stage in CAPABILITY_STAGES if stage in qualified)


def _functional_capability(
    record: Mapping[str, Any], source_identity: str, evidence: Mapping[str, Any] | None
) -> BulkFunctionalCapability:
    identity = _capability_identity(record, source_identity)
    production_profile = libxc_production_domain.qualification_profile(
        record["family"], _required_ingredients(record["family"], record["flags"])
    )
    stage_evidence = _normalize_stage_evidence(
        identity, evidence, production_profile=production_profile
    )
    # Older imported rows implicitly had the both-spin fixtures: their absence
    # prevented those catalogs from importing a registration in the first place.
    pointwise_validated = record.get("pointwise_validated", True)
    return BulkFunctionalCapability(
        name=record["name"],
        family=record["family"],
        libxc_id=record["id"],
        entry=record["entry"],
        owner=record["owner"],
        flags=record["flags"],
        identity=identity,
        qualified_stages=_qualified_stages(
            stage_evidence, pointwise_validated=pointwise_validated
        ),
        stage_evidence=stage_evidence,
        claim_level=CLAIM_LEVEL if pointwise_validated else "graph-imported",
        validated_outputs=VALIDATED_OUTPUTS if pointwise_validated else (),
        evidence=POINTWISE_EVIDENCE if pointwise_validated else "",
    )


def functional_capability(
    name: str, *, evidence: Mapping[str, Any] | None = None
) -> BulkFunctionalCapability:
    """Return qualification state for one imported registration."""
    catalog, records, catalog_sig = _read_catalog_and_index()
    record = _imported_record(name, catalog, records=records)
    return _functional_capability(
        record, _capability_source_identity(catalog, catalog_sig=catalog_sig), evidence
    )


def _normalize_evidence_inventory(
    evidence_by_functional: Mapping[str, Mapping[str, Any]] | None,
    *,
    records: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Mapping[str, Any]]:
    if evidence_by_functional is None:
        return {}
    if not isinstance(evidence_by_functional, Mapping):
        raise TypeError("bulk evidence inventory must be a functional-to-stage mapping")
    result: dict[str, Mapping[str, Any]] = {}
    for name, evidence in evidence_by_functional.items():
        record = _imported_record(name, records=records)
        if not isinstance(evidence, Mapping):
            raise TypeError(f"evidence for {name!r} must be a stage mapping")
        result[record["name"]] = evidence
    return result


def available_capabilities(
    evidence_by_functional: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[BulkFunctionalCapability, ...]:
    """Return every imported functional with evidence-driven qualification state."""
    catalog, records, catalog_sig = _read_catalog_and_index()
    evidence_inventory = _normalize_evidence_inventory(
        evidence_by_functional, records=records
    )
    source_identity = _capability_source_identity(catalog, catalog_sig=catalog_sig)
    return tuple(
        _functional_capability(
            record, source_identity, evidence_inventory.get(record["name"])
        )
        for record in catalog["registrations"]
        if record["graph_status"] == "imported"
    )


def claimable_functionals(
    level: str = CLAIM_LEVEL,
    evidence_by_functional: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    """Return names satisfying one exact capability stage.

    Known higher stages with no evidence return an empty inventory. Unknown
    stage names are rejected so typos cannot silently create claims.
    """
    if level not in CAPABILITY_STAGES:
        raise ValueError(f"unknown bulk capability stage {level!r}")
    return tuple(
        capability.name
        for capability in available_capabilities(evidence_by_functional)
        if level in capability.qualified_stages
    )


def claimable_components(
    *,
    families: tuple[str, ...] = ("lda", "gga"),
    supported_ingredients: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Return semilocal Graph IDs within an optionally supported feature set.

    The ingredient filter is representation admission only. It does not promote
    production-domain evaluation, molecular SCF, forces, or public methods.
    """
    allowed_families = frozenset(("lda", "gga", "mgga"))
    requested = frozenset(families)
    if not requested or not requested <= allowed_families:
        raise ValueError(
            "bulk component families must be a nonempty lda/gga/mgga subset"
        )
    supported = (
        None if supported_ingredients is None else frozenset(supported_ingredients)
    )
    allowed_ingredients = frozenset(("rho", "sigma", "laplacian", "tau"))
    if supported is not None and (
        not supported or not supported <= allowed_ingredients
    ):
        raise ValueError(
            "supported ingredients must be a nonempty rho/sigma/laplacian/tau subset"
        )
    return tuple(
        capability.name
        for capability in available_capabilities()
        if capability.family in requested
        and "XC_FLAGS_VV10" not in capability.flags
        and (
            supported is None or frozenset(capability.required_ingredients) <= supported
        )
    )
