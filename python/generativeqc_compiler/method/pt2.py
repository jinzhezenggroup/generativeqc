"""Post-SCF second-order perturbation (PT2) correlation primitives for double-hybrid DFT.

Double-hybrid density functionals combine a self-consistent Kohn-Sham reference
(semilocal XC plus full-range exact exchange) with spin-component-scaled
second-order Møller-Plesset perturbation energy evaluated on the converged
canonical Kohn-Sham orbitals:

    E_DH = E_KS + c_os * E_PT2^(OS) + c_ss * E_PT2^(SS) [+ E_disp]

This module owns the immutable exact-rational specification and MethodIR
primitive; runtime execution lives separately in :mod:`generativeqc.double_hybrid`.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from generativeqc_compiler.common.exact import require_fraction
from generativeqc_compiler.common.provenance import canonical_hash

if TYPE_CHECKING:
    from fractions import Fraction

PT2_CORRELATION_VERSION = "pt2-correlation-spec-v1"


@dataclass(frozen=True)
class PT2CorrelationSpec:
    """Exact-rational spin-component-scaled PT2 correlation specification.

    ``opposite_spin`` (c_os) scales the alpha-beta pair correlation energy and
    ``same_spin`` (c_ss) scales the alpha-alpha plus beta-beta pair correlation
    energy. Standard unscaled double hybrids such as B2PLYP and PBE0-DH use
    ``opposite_spin == same_spin``.
    """

    opposite_spin: Fraction
    same_spin: Fraction
    frozen_core: bool = False
    version: str = PT2_CORRELATION_VERSION

    def __post_init__(self) -> None:
        """Validate exact-rational spin-channel weights and metadata."""
        if self.version != PT2_CORRELATION_VERSION:
            raise ValueError("unsupported PT2 correlation specification version")
        for label, value in (
            ("opposite-spin PT2", self.opposite_spin),
            ("same-spin PT2", self.same_spin),
        ):
            require_fraction(value, label, ValueError, role="coefficient")
            if value < 0:
                raise ValueError(f"{label} coefficient must be nonnegative")
        if not (self.opposite_spin or self.same_spin):
            raise ValueError(
                "PT2 correlation requires at least one positive spin-channel coefficient"
            )
        if type(self.frozen_core) is not bool:
            raise TypeError("PT2 frozen_core must be a bool")

    def to_payload(self) -> typing.Any:
        """Serialize the exact-rational PT2 specification payload."""
        return {
            "version": self.version,
            "opposite_spin": str(self.opposite_spin),
            "same_spin": str(self.same_spin),
            "frozen_core": self.frozen_core,
        }

    def semantic_payload(self) -> typing.Any:
        """Return canonical mathematical content for provenance hashing."""
        return self.to_payload()

    @property
    def identity(self) -> str:
        """Return the SHA-256 identity of the canonical PT2 specification."""
        return canonical_hash(self.semantic_payload())


@dataclass(frozen=True)
class PT2CorrelationPrimitive:
    """Post-SCF PT2 correlation primitive in canonical MethodIR."""

    specification: PT2CorrelationSpec
    kind: ClassVar[str] = "pt2_correlation"

    def __post_init__(self) -> None:
        if not isinstance(self.specification, PT2CorrelationSpec):
            raise TypeError("PT2 correlation primitive requires PT2CorrelationSpec")

    @property
    def derivative_capabilities(self) -> tuple[str, ...]:
        """Return representable derivative capabilities for this primitive."""
        return ("energy",)

    def semantic_payload(self) -> typing.Any:
        """Return canonical mathematical content for MethodIR identity."""
        return {
            "kind": self.kind,
            "specification": self.specification.semantic_payload(),
            "derivative_capabilities": self.derivative_capabilities,
        }

    def to_payload(self) -> typing.Any:
        """Return full serializable payload for provenance inspection."""
        return self.semantic_payload()
