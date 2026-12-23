"""Generate the shared native catalog from compiler MethodIR, with strict admission.

Only build-time Python is needed. Representable methods without qualified native
lowerers are listed with reasons, never silently projected to a different energy.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILIES,
)
from generativeqc_compiler.method._generated_xc_aliases import (
    METHOD_ALIASES,
)
from generativeqc_compiler.method.bulk_ks import resolve_bulk_ks
from generativeqc_compiler.method.dispersion import (
    ChgSpec,
    D3Spec,
    D4Spec,
    DispersionCorrectionPrimitive,
)
from generativeqc_compiler.method.host_range_point import (
    find_point as find_host_range_point,
)
from generativeqc_compiler.method.host_range_point import (
    registration_aliases as range_registration_aliases,
)
from generativeqc_compiler.method.ks_execution import (
    KsExecutionPlan,
    compile_ks_execution_plan,
)
from generativeqc_compiler.method.named_ks_graph import encode_named_ks_graph
from generativeqc_compiler.method.native_carriers import (
    electronic_carrier,
    is_pbe_d4_composition,
)
from generativeqc_compiler.method.pt2 import PT2CorrelationPrimitive
from generativeqc_compiler.method.spec import (
    METHOD_CATALOG,
    d4_composite_method_identifiers,
    resolve_method,
)
from generativeqc_compiler.xc._generated_split_hybrids import (
    SPLIT_HYBRIDS,
)
from generativeqc_compiler.xc.automatic_semilocal import (
    automatic_composition_name,
    automatic_scf_domain,
)
from generativeqc_compiler.xc.host_range_point import (
    DOMAIN as HOST_RANGE_DOMAIN,
)
from generativeqc_compiler.xc.spec import POINTWISE_BULK_COMPONENTS


@dataclass(frozen=True)
class Row:
    name: str
    source: str
    identity: str
    spin: int
    domain: str
    components: tuple[tuple[str, float], ...]
    exchange: tuple[tuple[int, float, float], ...]
    fock_coefficients: tuple[float, ...]
    cpu: bool
    cuda: bool
    reason: str
    range_omega: float = 0.0
    nonlocal_correlation: tuple[int, float, float, float] = (0, 0.0, 0.0, 0.0)
    dispersion: tuple[float | int, ...] = (0,) + (0.0,) * 16
    pt2_correlation: tuple[float, float, bool] = (0.0, 0.0, False)
    bound_basis: bool = False
    bound_basis_prefix: str = ""
    composite_profile: int = 0
    registry_carrier: str | None = None
    graph: str = ""
    manifest_identity: str = ""


# Canonical basis-bound composite methods embedded into the native catalog.
# Tuple fields: (method_identifier, cpp_symbol_prefix, json_relpath, composite_profile)
# composite_profile=1 denotes the combined r2SCAN-3c D4+gCP geometry profile;
# composite_profile=0 uses standard D4-EEQ (with any separate 1-SRB term handled
# by the method's own geometry owner).
_BOUND_BASIS_SPECS: tuple[tuple[str, str, str, int], ...] = (
    (
        "R2SCAN-3c",
        "kR2scan3cBoundBasis",
        "python/generativeqc/data/r2scan3c/def2-mtzvpp-h-ar.json",
        1,
    ),
    (
        "GQC-RXN-3C",
        "kGqcRxn3cBoundBasis",
        "python/generativeqc/data/gqc_rxn3c/ma-def2-svp-pol.json",
        0,
    ),
)


def _match_curated(plan: Any) -> Any:
    actual = dict(plan.semilocal.functional.components)
    omega = plan.semilocal.functional.range_omega
    for record in SEMILOCAL_FAMILIES:
        if omega != Fraction(record["range_omega"]):
            continue
        expected = {name: Fraction(value) for name, value in record["components"]}
        if record["coefficient_policy"] == "native-scales":
            if actual.keys() != expected.keys():
                continue
            if any(value < 0 for value in actual.values()):
                continue
        elif actual != expected:
            continue
        return record
    return None


def _match_split(plan: Any) -> bool:
    if plan.semilocal.functional.range_omega or len(plan.exchange) != 1:
        return False
    term = plan.exchange[0]
    if term.operator != "full-range" or term.omega:
        return False
    actual = dict(plan.semilocal.functional.components)
    return any(
        actual == {name: Fraction(value) for name, value in record["components"]}
        and term.coefficient == Fraction(record["exact_exchange"])
        for record in SPLIT_HYBRIDS.values()
    )


def _canonical_bound_composite(plan: Any) -> tuple[str, str, str, int] | None:
    """Only a full pinned basis-bound composite graph may select its native owner."""
    if plan.method.basis is None:
        return None
    for spec in _BOUND_BASIS_SPECS:
        canonical = resolve_method(spec[0], spin=plan.method.spin)
        if (
            plan.method.basis == canonical.basis
            and plan.method.primitives == canonical.primitives
        ):
            return spec
    return None


def _admit(plan: Any) -> tuple[bool, bool, str, str]:
    bound_spec = _canonical_bound_composite(plan)
    if bound_spec is not None:
        record = _match_curated(plan)
        if record is None:
            return (
                False,
                False,
                "",
                "bound-basis composite has no native semilocal owner",
            )
        # Both electronic and correction terms have native owners on the selected backend.
        return True, bool(record["cuda_ks"]), str(record["scf_domain"]), ""
    if plan.method.basis is not None:
        return (
            False,
            False,
            "",
            "basis/dispersion/gCP correction is not natively composed",
        )
    dispersion_terms = tuple(
        p for p in plan.post_scf if isinstance(p, DispersionCorrectionPrimitive)
    )
    pt2_terms = tuple(
        p for p in plan.post_scf if isinstance(p, PT2CorrelationPrimitive)
    )
    if len(dispersion_terms) + len(pt2_terms) != len(plan.post_scf):
        return False, False, "", "no complete native post-SCF correction owner"
    if len(dispersion_terms) > 1 or len(pt2_terms) > 1:
        return False, False, "", "no complete native post-SCF correction owner"
    if dispersion_terms and not isinstance(
        dispersion_terms[0].specification, (D3Spec, D4Spec, ChgSpec)
    ):
        return False, False, "", "no complete native post-SCF correction owner"
    if pt2_terms:
        pt2_spec = pt2_terms[0].specification
        if pt2_spec.frozen_core:
            return (
                False,
                False,
                "",
                "frozen-core post-SCF PT2 requires explicit orbital count",
            )
        if dispersion_terms and isinstance(dispersion_terms[0].specification, ChgSpec):
            return False, False, "", "CHG cannot be combined with post-SCF PT2"
        if (
            plan.nonlocal_correlation is not None
            or plan.semilocal.functional.range_omega
        ):
            return (
                False,
                False,
                "",
                "double-hybrid PT2 requires full-range semilocal/global-hybrid KS",
            )
        # Admit double-hybrid CPU execution whenever the electronic KS graph is
        # admitted on CPU; keep CUDA disabled until GPU post-SCF PT2 is wired.
        electronic_plan = replace(plan, post_scf=dispersion_terms)
        cpu_ok, _, domain, reason = _admit(electronic_plan)
        if not cpu_ok:
            return False, False, "", reason
        return True, False, domain, ""
    if dispersion_terms and isinstance(dispersion_terms[0].specification, ChgSpec):
        canonical = resolve_method("WB97X-D", spin=plan.method.spin)
        if plan.method.semantic_payload() != canonical.semantic_payload():
            return False, False, "", "CHG requires the original ωB97X-D graph"
        return True, False, HOST_RANGE_DOMAIN, ""
    record = _match_curated(plan)
    if record is not None:
        if (
            plan.method.semantic_payload()
            == resolve_method("R2SCAN+RVV10", spin=plan.method.spin).semantic_payload()
        ):
            # Both native CPU (Direct/DF energy + analytic forces) and CUDA
            # support canonical r²SCAN+rVV10 in strict FP64.
            return True, bool(record["cuda_ks"]), str(record["scf_domain"]), ""
        if record["exchange_policy"] == "canonical":
            canonical = compile_ks_execution_plan(
                resolve_method(record["canonical_method"], spin=plan.method.spin)
            )
            if (
                plan.semilocal.semantic_payload()
                != canonical.semilocal.semantic_payload()
                or plan.exchange != canonical.exchange
                or plan.nonlocal_correlation != canonical.nonlocal_correlation
            ):
                return (
                    False,
                    False,
                    "",
                    "canonical semilocal family requires its full method graph",
                )
            # The complete canonical graph is already lowered by the native KS
            # owner. Carry SR/LR and any required VV10 together.
            cuda_admitted = (
                bool(record["cuda_nonlocal_correlation"])
                if plan.nonlocal_correlation is not None
                else bool(record["cuda_ks"])
            )
            return (
                True,
                cuda_admitted,
                str(record["scf_domain"]),
                "",
            )
        if plan.nonlocal_correlation is not None:
            return False, False, "", "no qualified complete native nonlocal composition"
        if any(term.operator != "full-range" or term.omega for term in plan.exchange):
            return False, False, "", "no qualified complete native range composition"
        if len(plan.exchange) > 1:
            return False, False, "", "multiple exact-exchange terms are not supported"
        if plan.exchange and record["exchange_policy"] == "none":
            return False, False, "", "semilocal family has no exact-exchange lowerer"
        if any(value < 0 for _, value in plan.semilocal.functional.components):
            return False, False, "", "negative semilocal scaling is unavailable"
        cuda = bool(record["cuda_ks"])
        if plan.exchange:
            exact = record["cuda_global_hybrid_exact_exchange"]
            if exact is None or plan.exchange[0].coefficient != Fraction(exact):
                cuda = False
            if record["coefficient_policy"] == "native-scales":
                components = dict(plan.semilocal.functional.components)
                x_name, c_name = (entry[0] for entry in record["components"])
                if (
                    components[x_name] != 1 - plan.exchange[0].coefficient
                    or components[c_name] != 1
                ):
                    cuda = False
        return True, cuda, str(record["scf_domain"]), ""

    if _match_split(plan):
        return not plan.post_scf, True, "libxc-7.0/split-global-hybrid-v1", ""
    # The correction check above already admitted the geometry owner independently of SCF.
    if find_host_range_point(replace(plan, post_scf=())) is not None:
        return True, True, HOST_RANGE_DOMAIN, ""
    if (
        not plan.nonlocal_correlation
        and not plan.semilocal.functional.range_omega
        and len(plan.exchange) <= 1
        and all(
            term.operator == "full-range" and not term.omega for term in plan.exchange
        )
    ):
        name = automatic_composition_name(
            plan.semilocal.functional.components,
            plan.exchange[0].coefficient if plan.exchange else Fraction(0),
        )
        if name is not None:
            return True, True, automatic_scf_domain(name), ""
    return False, False, "", "no qualified native semilocal lowerer for this graph"


def _registry_carrier(plan: KsExecutionPlan, bound_basis: bool) -> str | None:
    """Project a represented named graph, separately from its preparation carrier."""
    spin = plan.method.spin
    suffix = "rks" if spin == "unpolarized" else "uks"
    if bound_basis:
        return f"r2scan-{suffix}"
    if not plan.post_scf:
        return f"pbe-{suffix}"
    dispersion_terms = tuple(
        p for p in plan.post_scf if isinstance(p, DispersionCorrectionPrimitive)
    )
    pt2_terms = tuple(
        p for p in plan.post_scf if isinstance(p, PT2CorrelationPrimitive)
    )
    if len(dispersion_terms) + len(pt2_terms) != len(plan.post_scf):
        return None
    if len(dispersion_terms) > 1 or len(pt2_terms) > 1:
        return None
    if is_pbe_d4_composition(plan.method):
        return "pbe-d4-rks"
    try:
        return electronic_carrier(plan.semilocal.functional.ingredients, spin)
    except NotImplementedError:
        return None


def _row(identifier: str, spin: str) -> Row:
    suffix = "rks" if spin == "unpolarized" else "uks"
    source = identifier
    cpu = cuda = False
    domain = identity = ""
    components: tuple[tuple[str, float], ...] = ()
    exchange: tuple[tuple[int, float, float], ...] = ()
    fock_coefficients: tuple[float, ...] = ()
    range_omega = 0.0
    nonlocal_correlation = (0, 0.0, 0.0, 0.0)
    dispersion = (0,) + (0.0,) * 16
    pt2_correlation = (0.0, 0.0, False)
    bound_basis = False
    bound_basis_prefix = ""
    composite_profile = 0
    registry_carrier = None
    try:
        method = resolve_method(identifier, spin=spin)
        source = method.identifier
        plan = compile_ks_execution_plan(method)
        cpu, cuda, domain, reason = _admit(plan)
        bound_spec = _canonical_bound_composite(plan)
        if bound_spec is not None:
            bound_basis = True
            bound_basis_prefix = bound_spec[1]
            composite_profile = bound_spec[3]
        # Evaluate provenance only on valid representations. Generated Libxc
        # inventories may contain legal metadata combinations without a
        # serializable native XC point domain. Those remain visible, disabled.
        identity = method.identity
        if cpu or cuda:
            components = tuple(
                (name, float(coefficient))
                for name, coefficient in plan.semilocal.functional.components
            )
            exchange = tuple(
                (
                    {"full-range": 1, "short-range": 2, "long-range": 3}[term.operator],
                    float(term.coefficient),
                    float(term.omega),
                )
                for term in plan.exchange
            )
            range_omega = float(plan.semilocal.functional.range_omega)
            if plan.nonlocal_correlation is not None:
                nlc = plan.nonlocal_correlation
                nonlocal_correlation = (
                    {"vv10": 1, "rvv10": 2}[nlc.spec.variant],
                    float(nlc.spec.b),
                    float(nlc.spec.c),
                    float(nlc.coefficient),
                )
            dispersion_terms = tuple(
                p for p in plan.post_scf if isinstance(p, DispersionCorrectionPrimitive)
            )
            if dispersion_terms:
                spec = dispersion_terms[0].specification
                if (
                    isinstance(spec, D4Spec)
                    and spec.profile != "standard"
                    and composite_profile != 1
                ):
                    raise NotImplementedError(
                        "named D4 requires the standard EEQ profile"
                    )
                if isinstance(spec, ChgSpec):
                    kind = 4
                elif isinstance(spec, D4Spec):
                    kind = 3
                else:
                    kind = 1 if spec.damping == "bj" else 2
                fields = (
                    "s6",
                    "s8",
                    "s9",
                    "a1",
                    "a2",
                    "rs6",
                    "rs8",
                    "alp",
                    "cn_cutoff",
                    "pair_cutoff",
                    "atm_cutoff",
                    "pair_switch_width",
                    "atm_switch_width",
                    "ga",
                    "gc",
                    "charge_cn_cutoff",
                )
                dispersion = (kind,) + tuple(
                    float(getattr(spec, field, 0) or 0) for field in fields
                )
            if plan.pt2_correlation is not None:
                pt2_spec = plan.pt2_correlation.specification
                pt2_correlation = (
                    float(pt2_spec.opposite_spin),
                    float(pt2_spec.same_spin),
                    bool(pt2_spec.frozen_core),
                )
            fock_coefficients = tuple(
                float(term.fock_coefficient) for term in plan.exchange
            )
            registry_carrier = _registry_carrier(plan, bound_basis)
    except (TypeError, ValueError, NotImplementedError) as error:
        reason = f"MethodIR is not natively representable: {error}"
        cpu = cuda = False
        domain = identity = ""
        components = ()
        exchange = ()
    return Row(
        name=f"{identifier.lower()}-{suffix}",
        source=source,
        identity=identity,
        spin=1 if spin == "unpolarized" else 2,
        domain=domain,
        components=components,
        exchange=exchange,
        fock_coefficients=fock_coefficients,
        cpu=cpu,
        cuda=cuda,
        reason=reason,
        range_omega=range_omega,
        nonlocal_correlation=nonlocal_correlation,
        dispersion=dispersion,
        pt2_correlation=pt2_correlation,
        bound_basis=bound_basis,
        bound_basis_prefix=bound_basis_prefix,
        composite_profile=composite_profile,
        registry_carrier=registry_carrier,
        graph=encode_named_ks_graph(method) if cpu or cuda else "",
        manifest_identity=method.manifest_identity if cpu or cuda else "",
    )


def rows() -> tuple[Row, ...]:
    identifiers = {name.lower(): name for name in METHOD_CATALOG}
    for alias in sorted(METHOD_ALIASES):
        identifiers.setdefault(alias.lower(), alias)
    for name in d4_composite_method_identifiers():
        identifiers.setdefault(name.lower(), name)
    result: dict[str, Row] = {}
    for identifier in identifiers.values():
        for spin in ("unpolarized", "polarized"):
            item = _row(identifier, spin)
            if item.name in result:
                raise ValueError(f"duplicate MethodIR CLI selector {item.name!r}")
            result[item.name] = item
            prefix = "libxc:" if spin == "unpolarized" else "libxc-uks:"
            result[prefix + identifier.lower()] = replace(
                item,
                name=prefix + identifier.lower(),
                # The basis-bound composite is public under its manifest
                # names only, not as a Libxc electronic selector.
                registry_carrier=None if item.bound_basis else item.registry_carrier,
            )
    for registration, canonical in range_registration_aliases():
        for prefix in ("libxc:", "libxc-uks:"):
            alias = prefix + registration.lower()
            result[alias] = replace(result[prefix + canonical.lower()], name=alias)
    # Atomic selectors share the same semantic specialization policy as recipes.
    for functional_name in sorted(POINTWISE_BULK_COMPONENTS):
        for spin in ("unpolarized", "polarized"):
            try:
                resolution = resolve_bulk_ks(functional_name, spin=spin, backend="cpu")
            except ValueError:
                continue
            prefix = "libxc:" if spin == "unpolarized" else "libxc-uks:"
            name = prefix + functional_name.lower()
            cpu, cuda, domain, reason = _admit(resolution.plan)
            result[name] = Row(
                name=name,
                source=resolution.method.identifier,
                identity=resolution.method.identity,
                spin=1 if spin == "unpolarized" else 2,
                # The installed catalog must carry the same numerical contract
                # as the point worker. Density-only LDA has separate RKS/UKS
                # layouts in its own domain; using the generic work domain
                # rejects CLI preparation and bypasses native Python selection.
                domain=domain,
                components=tuple(
                    (component, float(coefficient))
                    for component, coefficient in resolution.plan.semilocal.functional.components
                ),
                exchange=(),
                fock_coefficients=(),
                cpu=cpu,
                # The same native program represents both backends. Actual
                # CUDA preparation still requires a linked static provider and
                # applies its precision/shape/spin admission; catalog selection
                # must not fall back to Python lowering when a package omits it.
                cuda=cuda,
                reason=reason,
                graph=encode_named_ks_graph(resolution.method) if cpu or cuda else "",
                manifest_identity=(
                    resolution.method.manifest_identity if cpu or cuda else ""
                ),
            )
    return tuple(result[name] for name in sorted(result))


def _q(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def selector_aliases(items: tuple[Row, ...]) -> tuple[tuple[str, str], ...]:
    """Bind public spellings to existing programs without cloning MethodIR rows."""
    manifest = json.loads((ROOT / "manifests/public_methods.json").read_text("utf-8"))
    aliases = dict(manifest["named_ks_aliases"])
    catalog = {row.name: row for row in items}
    for entry in manifest["composite_methods"]:
        suffix = {"unpolarized": "rks", "polarized": "uks"}[entry["spin"]]
        target = f"{entry['identifier'].lower()}-{suffix}"
        if catalog[target].source != entry["identifier"]:
            raise ValueError(f"composite selector disagrees with MethodIR: {target}")
        for selector in (entry["name"], *entry.get("aliases", ())):
            if selector != target:
                if selector in aliases:
                    raise ValueError(f"duplicate native KS selector alias: {selector}")
                aliases[selector] = target
    for alias, target in aliases.items():
        if alias in catalog or alias != alias.lower() or target not in catalog:
            raise ValueError(f"invalid native KS selector alias: {alias} -> {target}")
    return tuple(sorted(aliases.items()))


def _chunked_literal_array_cpp(
    symbol: str, value: str, chunk_size: int = 8000
) -> list[str]:
    """Emit a NUL-terminated std::array<char, N> from <=8KB literals (MSVC C2026 safe)."""
    chunks = [value[i : i + chunk_size] for i in range(0, len(value), chunk_size)] or [
        ""
    ]
    lines = [f"inline constexpr auto {symbol} = concat_literals("]
    for idx, chunk in enumerate(chunks):
        comma = "," if idx + 1 < len(chunks) else ""
        lines.append(f"    {_q(chunk)}{comma}")
    lines.append(");")
    return lines


def _bound_basis_cpp() -> list[str]:
    """Compile the audited bound-basis snapshots without another basis registry.

    Each native template retains source shell/column/ECP order and raw decimal
    values. Its normalization is shared with every ordinary system constructor.
    """
    from generativeqc_compiler.method.basis_binding import validate_basis_snapshot

    # Reuse the canonical stdlib-only basis reader without importing the runtime
    # package's eager numerical exports. A private namespace preserves relative
    # imports without replacing or partially initializing ``generativeqc``.
    package_name = "_generativeqc_cli_codegen"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT / "python" / "generativeqc")]
        package.__package__ = package_name
        sys.modules[package_name] = package
    basis_module = importlib.import_module(f"{package_name}.basis")

    lines = [
        "template <std::size_t... Ns>",
        "consteval auto concat_literals(const char (&...parts)[Ns]) {",
        "  std::array<char, ((Ns - 1) + ...) + 1> out{};",
        "  std::size_t pos = 0;",
        "  auto copy = [&](const auto& part) {",
        "    for (std::size_t i = 0; i + 1 < sizeof(part); ++i) out[pos++] = part[i];",
        "  };",
        "  (copy(parts), ...);",
        "  out[pos] = '\\0';",
        "  return out;",
        "}",
    ]
    for method_id, prefix, relpath, _ in _BOUND_BASIS_SPECS:
        binding = resolve_method(method_id).basis
        source_path = ROOT / relpath
        source_bytes = source_path.read_bytes()
        basis = validate_basis_snapshot(
            binding,
            basis_module._basis_from_json(source_bytes),
        )
        canonical_record = source_bytes.decode("utf-8")
        elements, shells, exponents, coefficients, ecp_terms = [], [], [], [], []
        for element in basis.elements:
            shell_start = len(shells)
            for shell in element.shells:
                exponent_start = len(exponents)
                coefficient_start = len(coefficients)
                exponents.extend(float(value) for value in shell.exponents)
                for column in shell.coefficients:
                    coefficients.extend(float(value) for value in column)
                shells.append(
                    (
                        shell.angular_momentum,
                        exponent_start,
                        len(shell.exponents),
                        coefficient_start,
                        len(shell.coefficients),
                    )
                )
            ecp_start = len(ecp_terms)
            if element.ecp_core_electrons > 0 and element.ecp_data:
                for potential in json.loads(element.ecp_data):
                    channel = int(potential["angular_momentum"][0])
                    for power, exp_raw, coeff_raw in zip(
                        potential["r_exponents"],
                        potential["gaussian_exponents"],
                        potential["coefficients"][0],
                        strict=True,
                    ):
                        ecp_terms.append(
                            (
                                channel,
                                int(power),
                                float(exp_raw),
                                float(coeff_raw),
                            )
                        )
            elements.append(
                (
                    element.atomic_number,
                    element.ecp_core_electrons,
                    shell_start,
                    len(shells) - shell_start,
                    ecp_start if len(ecp_terms) > ecp_start else 0,
                    len(ecp_terms) - ecp_start,
                )
            )
        lines.extend(
            [
                f"inline constexpr char {prefix}Name[] = {_q(binding.name)};",
                f"inline constexpr char {prefix}Identity[] = {_q(binding.basis_identity)};",
                *_chunked_literal_array_cpp(f"{prefix}CanonicalJson", canonical_record),
            ]
        )
        array_specs: list[tuple[str, str, list[Any]]] = [
            ("Elements", "generativeqc_basis_element_template_v1", elements),
            ("Shells", "generativeqc_basis_shell_template_v1", shells),
            ("Exponents", "double", exponents),
            ("Coefficients", "double", coefficients),
        ]
        if ecp_terms:
            array_specs.append(
                ("EcpTerms", "generativeqc_basis_ecp_template_v1", ecp_terms)
            )
        for name, kind, records in array_specs:
            lines.append(
                f"inline constexpr std::array<{kind}, {len(records)}> {prefix}{name}{{{{"
            )
            lines.extend(
                "    "
                + (
                    "{"
                    + ", ".join(
                        repr(x) if isinstance(x, float) else str(x) for x in record
                    )
                    + "}"
                    if isinstance(record, tuple)
                    else repr(record)
                )
                + ","
                for record in records
            )
            lines.append("}};")
        ecp_ptr = f"{prefix}EcpTerms.data()" if ecp_terms else "nullptr"
        ecp_cnt = f"{prefix}EcpTerms.size()" if ecp_terms else "0"
        lines.extend(
            [
                f"inline constexpr generativeqc_basis_template_descriptor_v1 {prefix}{{",
                "    sizeof(generativeqc_basis_template_descriptor_v1), GENERATIVEQC_ABI_VERSION,",
                f"    {prefix}Elements.data(), {prefix}Elements.size(),",
                f"    {prefix}Shells.data(), {prefix}Shells.size(),",
                f"    {prefix}Exponents.data(), {prefix}Exponents.size(),",
                f"    {prefix}Coefficients.data(), {prefix}Coefficients.size(), {ecp_ptr}, {ecp_cnt}}};",
            ]
        )
    # Preserve backwards-compatible aliases for r2SCAN-3c native queries.
    lines.extend(
        [
            "inline constexpr const auto& kBoundBasis = kR2scan3cBoundBasis;",
            "inline constexpr const auto& kBoundBasisName = kR2scan3cBoundBasisName;",
            "inline constexpr const auto& kBoundBasisIdentity = kR2scan3cBoundBasisIdentity;",
            "inline constexpr const char* kBoundBasisCanonicalJson = kR2scan3cBoundBasisCanonicalJson.data();",
            "inline constexpr const char* bound_basis_canonical_json(",
            "    const generativeqc_basis_template_descriptor_v1* basis) noexcept {",
            *(
                f"  if (basis == &{prefix}) return {prefix}CanonicalJson.data();"
                for _, prefix, _, _ in _BOUND_BASIS_SPECS
            ),
            "  return nullptr;",
            "}",
        ]
    )
    return lines


def render(items: tuple[Row, ...]) -> str:
    manifest = json.loads((ROOT / "manifests/public_methods.json").read_text())
    method_symbols = {entry["name"]: entry["symbol"] for entry in manifest["methods"]}
    components: list[tuple[str, float]] = []
    exchanges: list[tuple[int, float, float, float]] = []
    rows_cpp = []
    for row in items:
        offset_c, offset_e = len(components), len(exchanges)
        components.extend(row.components)
        exchanges.extend(
            (*term, fock)
            for term, fock in zip(row.exchange, row.fock_coefficients, strict=True)
        )
        carrier = (
            "GENERATIVEQC_METHOD_PBE_RKS"
            if row.spin == 1
            else "GENERATIVEQC_METHOD_PBE_UKS"
        )
        fields = (
            _q(row.name),
            _q(row.source),
            _q(row.identity),
            _q(row.domain),
            carrier,
            f"{row.spin}u",
            f"{offset_c}u",
            f"{len(row.components)}u",
            f"{offset_e}u",
            f"{len(row.exchange)}u",
            "true" if row.cpu else "false",
            "true" if row.cuda else "false",
            _q(row.reason),
            repr(row.range_omega),
            "{" + ", ".join(repr(value) for value in row.nonlocal_correlation) + "}",
            "{"
            + ", ".join(repr(value) for value in row.dispersion)
            + f", {row.composite_profile}"
            + "}",
            "{"
            + f"{row.pt2_correlation[0]!r}, {row.pt2_correlation[1]!r}, "
            + ("true" if row.pt2_correlation[2] else "false")
            + "}",
            f"&{row.bound_basis_prefix}" if row.bound_basis_prefix else "nullptr",
            f"{row.bound_basis_prefix}Name" if row.bound_basis_prefix else '""',
            f"{row.bound_basis_prefix}Identity" if row.bound_basis_prefix else '""',
            f"GENERATIVEQC_METHOD_{method_symbols[row.registry_carrier]}"
            if row.registry_carrier is not None
            else "0",
        )
        rows_cpp.append("    {" + ", ".join(fields) + "},")
    output = [
        "// Generated by tools/generate_cli_method_catalog.py from canonical MethodIR.",
        "// Build-time only; the installed binary does not need Python or JSON.",
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "#include <string_view>",
        '#include "methods/named_ks_catalog.hpp"',
        "",
        "namespace generativeqc::methods::named_ks::generated {",
        *_bound_basis_cpp(),
        f"inline constexpr std::array<generativeqc_ks_semilocal_component, {len(components)}> kComponents{{{{",
    ]
    output.extend(
        f"    {{{_q(name)}, {coefficient!r}}}," for name, coefficient in components
    )
    output.extend(
        [
            "}};",
            f"inline constexpr std::array<generativeqc_ks_exchange_term, {len(exchanges)}> kExchanges{{{{",
        ]
    )
    output.extend(
        f"    {{{kind}, {coefficient!r}, {omega!r}, {fock!r}}},"
        for kind, coefficient, omega, fock in exchanges
    )
    output.extend(
        [
            "}};",
            f"inline constexpr std::array<Method, {len(items)}> kMethods{{{{",
            *rows_cpp,
            "}};",
            "struct GraphRecord { std::string_view data, manifest_identity; };",
            "inline constexpr std::array<GraphRecord, kMethods.size()> kGraphs{{",
            *(
                f"    {{{_q(row.graph)}, {_q(row.manifest_identity)}}},"
                for row in items
            ),
            "}};",
            "inline constexpr const Method* find_method(std::string_view name) noexcept {",
            *(
                f"  if (name == {_q(alias)}) name = {_q(target)};"
                for alias, target in selector_aliases(items)
            ),
            "  for (const auto& entry : kMethods)",
            "    if (entry.name == name ||",
            '        (name.starts_with("libxc-rks:") && entry.name.starts_with("libxc:") &&',
            "         name.substr(10) == entry.name.substr(6))) return &entry;",
            "  return nullptr;",
            "}",
            "}  // namespace generativeqc::methods::named_ks::generated",
            "",
        ]
    )
    return "\n".join(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = render(rows())
    if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
