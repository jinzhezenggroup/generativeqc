"""Packaged zero-config local/remote native HTTP compute server (`generativeqc-serve`).

By default the GenerativeQC Web Workbench (`https://qcweb.jinzhezeng.group`)
runs 100% client-side in WebAssembly with zero server cost and zero uploads.
Users who want native multi-core CPU or NVIDIA CUDA GPU execution for larger
molecules can run:

    pip install generativeqc
    generativeqc-serve --open

Security & Browser Compatibility Design:
  - Binds to `127.0.0.1` loopback by default.
  - Default CORS allows the deployed Web Workbench (`https://qcweb.jinzhezeng.group`),
    GitHub Pages mirror (`https://jinzhezenggroup.github.io`), and any loopback
    origin (`127.0.0.1`, `localhost`, `[::1]` on any port), while rejecting all
    other origins unless explicitly configured via `--allow-origin`.
  - Emits `Access-Control-Allow-Private-Network: true` on allowed CORS responses
    and `OPTIONS` preflights so Chrome/Edge Private Network Access (PNA) permits
    `https://qcweb.jinzhezeng.group` -> `http://127.0.0.1:<port>`.
  - The CLI generates a random Bearer token by default (unless `--no-auth` or an
    explicit `--token` is passed) and prints a one-click connect link carrying
    the credentials in the URL fragment (`#backend=...&token=...`), which is
    never sent to any HTTP server and is stripped immediately by the workbench
    via `history.replaceState`.

Endpoints (JSON over HTTP, matching `examples/web/worker.mjs` result schema):
  GET  /health      -> server status, active device (cpu/cuda), thread count
  GET  /catalog     -> runnable method and orbital basis catalog
  POST /run         -> single-point energy (+ optional analytic forces)
  POST /optimize    -> Cartesian geometry optimization using analytic forces
  POST /vibrations  -> central-difference harmonic vibrations & RRHO thermo
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import math
import os
import secrets
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

import generativeqc as gqc
from generativeqc.elements import standard_atomic_weight
from generativeqc.saddle import SaddleOptions, SaddleProgress, correct_saddle

BOHR_PER_ANGSTROM = 1.8897261259077822
DEFAULT_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
DEFAULT_WEB_URL = "https://qcweb.jinzhezeng.group"
DEFAULT_ALLOW_ORIGINS: tuple[str, ...] = (
    DEFAULT_WEB_URL,
    "https://jinzhezenggroup.github.io",
)

# Map web UI preset slugs / display names to native basis_pack selectors.
WEB_BASIS_ALIASES = {
    "6-31g-d": "6-31g*",
    "6-31g(d)": "6-31g*",
    "6-31g-dp": "6-31g**",
    "6-31g(d,p)": "6-31g**",
}

BUILTIN_BASIS_METHODS = frozenset({"gfn1-xtb", "gfn2-xtb"})
BOUND_COMPOSITE_SELECTORS = frozenset(
    {
        "r2scan-3c",
        "r2scan-3c-rks",
        "r2scan-3c-uks",
        "gqc-rxn-3c",
        "gqc-rxn-3c-rks",
        "gqc-rxn-3c-uks",
    }
)

# Curated catalog exposed to the web workbench. Each entry is probed against
# generativeqc.method_capabilities so unavailable methods report real status.
_CATALOG_METHODS: tuple[tuple[str, bool, str, bool], ...] = (
    # (selector, is_dft, fixed_basis, requires_corr_aux)
    ("pbe-rks", True, "", False),
    ("pbe-uks", True, "", False),
    ("pbe-d3(bj)-rks", True, "", False),
    ("pbe-d3(bj)-uks", True, "", False),
    ("pbe-d4(bj-eeq-atm)-rks", True, "", False),
    ("pbe-d4(bj-eeq-atm)-uks", True, "", False),
    ("b3lyp-rks", True, "", False),
    ("b3lyp-uks", True, "", False),
    ("b3lyp-d3(bj)-rks", True, "", False),
    ("b3lyp-d3(bj)-uks", True, "", False),
    ("pbe0-rks", True, "", False),
    ("pbe0-uks", True, "", False),
    ("r2scan-rks", True, "", False),
    ("r2scan-uks", True, "", False),
    ("r2scan-3c", True, "def2-mtzvpp", False),
    ("r2scan-3c-uks", True, "def2-mtzvpp", False),
    ("gqc-rxn-3c-rks", True, "ma-def2-SVP-pol", False),
    ("gqc-rxn-3c-uks", True, "ma-def2-SVP-pol", False),
    ("wb97m-v-rks", True, "", False),
    ("wb97m-v-uks", True, "", False),
    ("wb97x-v-rks", True, "", False),
    ("wb97x-v-uks", True, "", False),
    ("cam-b3lyp-rks", True, "", False),
    ("cam-b3lyp-uks", True, "", False),
    ("m06-2x-rks", True, "", False),
    ("m06-2x-uks", True, "", False),
    ("lda-rks", True, "", False),
    ("lda-uks", True, "", False),
    ("blyp-rks", True, "", False),
    ("blyp-uks", True, "", False),
    ("bp86-rks", True, "", False),
    ("bp86-uks", True, "", False),
    ("tpss-rks", True, "", False),
    ("tpss-uks", True, "", False),
    ("tpssh-rks", True, "", False),
    ("tpssh-uks", True, "", False),
    ("rhf", False, "", False),
    ("uhf", False, "", False),
    ("mp2", False, "", False),
    ("ump2", False, "", False),
    ("rccsd", False, "", False),
    ("uccsd", False, "", False),
    ("rccsd(t)", False, "", False),
    ("uccsd(t)", False, "", False),
    ("df-rccsd(t)", False, "", True),
    ("gfn2-xtb", False, "", False),
    ("gfn1-xtb", False, "", False),
)

_CATALOG_BASES: tuple[str, ...] = (
    "sto-3g",
    "3-21g",
    "6-31g",
    "6-31g*",
    "6-31g**",
    "def2-svp",
    "def2-svpd",
    "def2-tzvp",
    "def2-tzvpd",
    "def2-tzvpp",
    "cc-pvdz",
    "cc-pvtz",
    "aug-cc-pvdz",
)


def _default_basis_dir() -> Path | None:
    """Locate examples/web/basis-data in a source checkout; return None in wheels."""
    try:
        candidate = (
            Path(__file__).resolve().parents[2] / "examples" / "web" / "basis-data"
        )
        return candidate if candidate.is_dir() else None
    except IndexError:
        return None


_CANONICAL_SCHEMES: dict[str, str] = {"http": "http", "https": "https"}
_CANONICAL_LOOPBACK_HOSTS: dict[str, str] = {
    "localhost": "localhost",
    "127.0.0.1": "127.0.0.1",
    "::1": "[::1]",
}


def _canonical_loopback_origin(origin: str) -> str | None:
    """Return a canonical untainted loopback origin string, or None if invalid.

    Rejects control characters and whitespace before calling `urlsplit` because
    Python's `urllib.parse.urlsplit` strips ASCII CR/LF/TAB characters per
    WHATWG URL parsing, which would otherwise allow CRLF response splitting if
    the raw `origin` header were echoed back.
    """
    if not origin or any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in origin):
        return None
    try:
        parsed = urllib.parse.urlsplit(origin)
        port = parsed.port  # Validates numeric port range when present.
    except ValueError:
        return None
    scheme = _CANONICAL_SCHEMES.get(parsed.scheme)
    if scheme is None:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path or parsed.query or parsed.fragment:
        return None
    host = _CANONICAL_LOOPBACK_HOSTS.get((parsed.hostname or "").lower())
    if host is None:
        return None
    canonical = (
        f"{scheme}://{host}:{int(port)}" if port is not None else f"{scheme}://{host}"
    )
    return canonical if origin.lower() == canonical else None


def is_loopback_origin(origin: str) -> bool:
    """Return True if *origin* is an HTTP(S) loopback origin on any port."""
    return _canonical_loopback_origin(origin) is not None


def resolve_cors_origin(
    origin: str | None, allow_origins: tuple[str, ...] | None
) -> str | None:
    """Return the CORS `Access-Control-Allow-Origin` header value, or None.

    Always returns either an allowlist constant or a canonically reconstructed
    loopback origin rather than echoing the raw client `Origin` header, so
    untrusted CR/LF characters can never reach HTTP response headers.
    """
    if not origin or "\r" in origin or "\n" in origin:
        return None
    if allow_origins is None:
        for candidate in DEFAULT_ALLOW_ORIGINS:
            if origin == candidate:
                return candidate
        return _canonical_loopback_origin(origin)
    if "*" in allow_origins:
        return "*"
    for candidate in allow_origins:
        if "\r" in candidate or "\n" in candidate:
            continue
        if origin == candidate:
            return candidate
    return None


def build_connect_url(
    backend_url: str,
    *,
    token: str | None = None,
    web_url: str = DEFAULT_WEB_URL,
) -> str:
    """Build a one-click workbench URL passing backend & optional token in the hash.

    Credentials are placed exclusively in the URL fragment (`#...`), never in
    the query string, so HTTP servers and CDNs never receive the Bearer token.
    """
    base = web_url.strip().rstrip("/") or DEFAULT_WEB_URL
    encoded_backend = urllib.parse.quote(backend_url.strip(), safe=":/")
    fragment = f"backend={encoded_backend}"
    if token:
        encoded_token = urllib.parse.quote(token, safe="-_.~")
        fragment += f"&token={encoded_token}"
    return f"{base}/#{fragment}"


class RequestError(ValueError):
    """Client input validation error mapped to an explicit HTTP status."""

    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = int(status)


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _resolve_device(requested: str) -> str:
    """Resolve 'auto', 'cpu', or 'cuda' without crashing when CUDA is absent."""
    choice = requested.strip().lower()
    if choice not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if choice == "cpu":
        return "cpu"
    try:
        gqc.Calculator("rhf", "sto-3g", device="cuda")
        return "cuda"
    except Exception:
        if choice == "cuda":
            raise
        return "cpu"


def _build_catalog(device: str) -> dict[str, Any]:
    """Query native method capabilities once so GET /catalog is fast and truthful."""
    methods: list[dict[str, Any]] = []
    for name, is_dft, fixed_basis, requires_aux in _CATALOG_METHODS:
        runnable = False
        has_forces = False
        reason = ""
        try:
            caps = gqc.method_capabilities(name)
            runnable = bool(caps.available)
            has_forces = "forces" in caps.supported_properties
            if not runnable:
                reason = "Unavailable in this native build"
        except (ValueError, RuntimeError, NotImplementedError, OSError) as exc:
            reason = str(exc)
        entry: dict[str, Any] = {
            "name": name,
            # The web frontend checks entry.cpu for runnable methods on the active backend.
            "cpu": runnable,
            "cuda": runnable and device == "cuda",
            "dft": is_dft,
            "forces": runnable and has_forces,
            "basis": fixed_basis,
            "reason": reason,
        }
        if requires_aux:
            entry["auxiliary"] = True
        methods.append(entry)
    return {"methods": methods, "bases": list(_CATALOG_BASES)}


def _is_dft_method(method: str) -> bool:
    low = method.strip().lower()
    if low in BUILTIN_BASIS_METHODS or low in {
        "rhf",
        "uhf",
        "mp2",
        "ump2",
        "rccsd",
        "uccsd",
        "rccsd(t)",
        "uccsd(t)",
        "df-rccsd(t)",
    }:
        return False
    return low.endswith(("-rks", "-uks")) or low.startswith(
        ("libxc", "r2scan-3c", "gqc-rxn-3c")
    )


def _format_diagnostics(result: gqc.Result) -> dict[str, Any]:
    """Translate a generativeqc.Result into the examples/web/worker.mjs schema."""
    diag: dict[str, Any] = {"electronicIterations": int(result.iterations)}
    if result.physical_residual_rms is not None:
        diag["scfPhysicalRms"] = _finite_or_none(result.physical_residual_rms)
    ks = result.ks_diagnostic
    if ks is not None:
        history = []
        for row in ks.history:
            comp = row.components
            term_sum = comp.nuclear + comp.one_electron + comp.hartree + comp.xc
            history.append(
                [
                    int(row.iteration),
                    _finite_or_none(term_sum),
                    _finite_or_none(row.energy_change),
                    _finite_or_none(row.density_change_max),
                    _finite_or_none(row.physical_residual_max),
                ]
            )
        diag["ks"] = {
            "gridPoints": int(ks.grid_points),
            "fockBuilds": int(ks.fock_builds),
            "requiredAoOrder": int(ks.ao_order),
            "electrons": [float(e) for e in ks.electrons],
            "nuclear": _finite_or_none(ks.components.nuclear),
            "oneElectron": _finite_or_none(ks.components.one_electron),
            "hartree": _finite_or_none(ks.components.hartree),
            "xc": _finite_or_none(ks.components.xc),
            "history": history,
        }
    corr = result.correlation
    if corr is not None:
        corr_payload: dict[str, Any] = {
            "referenceEnergy": _finite_or_none(corr.reference_energy),
            "referenceResidual": _finite_or_none(corr.reference_residual),
        }
        if corr.ccsd_iterations:
            corr_payload["ccIterations"] = int(corr.ccsd_iterations)
            corr_payload["ccCorrelation"] = _finite_or_none(
                corr.ccsd_correlation_energy
            )
            corr_payload["singlesResidual"] = _finite_or_none(
                corr.ccsd_singles_residual_max
            )
            corr_payload["doublesResidual"] = _finite_or_none(
                corr.ccsd_doubles_residual_max
            )
            if corr.ccsd_t_equation_hash:
                corr_payload["triples"] = _finite_or_none(corr.ccsd_t_triples_energy)
        else:
            corr_payload["oppositeSpin"] = _finite_or_none(corr.opposite_spin_energy)
            corr_payload["sameSpin"] = _finite_or_none(corr.same_spin_energy)
        diag["correlation"] = corr_payload
    return diag


def _compute_rrho_thermo(
    frequencies_cm1: np.ndarray,
    temperature_k: float,
    masses_amu: np.ndarray,
    coordinates_bohr: np.ndarray,
    multiplicity: int,
    linear: bool,
) -> dict[str, Any] | None:
    """Compute ideal-gas RRHO thermochemistry matching examples/web/vibrations.hpp."""
    if np.any(frequencies_cm1 <= 1.0):
        return None
    gas_constant = 8.31446261815324
    hc_over_k = 1.4387768775039338
    boltzmann = 1.380649e-23
    planck = 6.62607015e-34
    amu_kg = 1.66053906892e-27
    bohr_m = 5.29177210544e-11
    pressure_pa = 101325.0

    zpe = 0.0
    thermal = 0.0
    entropy = 0.0
    heat_capacity = 0.0
    for freq in frequencies_cm1:
        kelvin = hc_over_k * float(freq)
        zpe += gas_constant * kelvin / 2.0
        scaled = kelvin / temperature_k
        if scaled > 700.0:
            continue
        exponential = math.exp(-scaled)
        vacancy = -math.expm1(-scaled)
        occupation = exponential / vacancy
        thermal += gas_constant * kelvin * occupation
        entropy += gas_constant * (scaled * occupation - math.log(vacancy))
        heat_capacity += gas_constant * (scaled / vacancy) ** 2 * exponential

    internal_energy = zpe + thermal
    free_energy = (internal_energy - temperature_k * entropy) / 1000.0

    total_mass_amu = float(np.sum(masses_amu))
    mass_kg = total_mass_amu * amu_kg
    q_trans = (
        (2.0 * math.pi * mass_kg * boltzmann * temperature_k / (planck * planck)) ** 1.5
    ) * (boltzmann * temperature_k / pressure_pa)
    u_trans = 1.5 * gas_constant * temperature_k
    s_trans = gas_constant * (math.log(q_trans) + 2.5)

    com = np.sum(masses_amu[:, None] * coordinates_bohr, axis=0) / total_mass_amu
    shifted = coordinates_bohr - com[None, :]
    inertia = np.zeros((3, 3), dtype=np.float64)
    for mass, vec in zip(masses_amu, shifted, strict=True):
        r2 = float(np.dot(vec, vec))
        inertia += mass * (r2 * np.eye(3) - np.outer(vec, vec))
    moments = np.sort(np.linalg.eigvalsh(inertia))

    u_rot = 0.0
    s_rot = 0.0
    moment_scale = amu_kg * bohr_m * bohr_m
    rot_prefactor = planck * planck / (8.0 * math.pi * math.pi * boltzmann)
    if len(masses_amu) > 1:
        if linear:
            moment = 0.5 * float(moments[1] + moments[2]) * moment_scale
            theta_rot = rot_prefactor / moment
            q_rot = temperature_k / theta_rot
            u_rot = gas_constant * temperature_k
            s_rot = gas_constant * (math.log(q_rot) + 1.0)
        else:
            t0 = rot_prefactor / (float(moments[0]) * moment_scale)
            t1 = rot_prefactor / (float(moments[1]) * moment_scale)
            t2 = rot_prefactor / (float(moments[2]) * moment_scale)
            q_rot = math.sqrt(math.pi * (temperature_k**3) / (t0 * t1 * t2))
            u_rot = 1.5 * gas_constant * temperature_k
            s_rot = gas_constant * (math.log(q_rot) + 1.5)

    s_elec = gas_constant * math.log(float(max(1, multiplicity)))
    total_entropy = s_trans + s_rot + entropy + s_elec
    enthalpy_corr = (
        u_trans + u_rot + internal_energy + gas_constant * temperature_k
    ) / 1000.0
    gibbs_corr = enthalpy_corr - temperature_k * total_entropy / 1000.0

    values = (
        internal_energy,
        free_energy,
        entropy,
        heat_capacity,
        enthalpy_corr,
        gibbs_corr,
        total_entropy,
    )
    if not all(math.isfinite(v) for v in values):
        return None
    return {
        "zpeKJMol": zpe / 1000.0,
        "internalKJMol": internal_energy / 1000.0,
        "helmholtzKJMol": free_energy,
        "entropyJMolK": entropy,
        "cvJMolK": heat_capacity,
        "pressurePa": pressure_pa,
        "symmetryNumber": 1,
        "transInternalKJMol": u_trans / 1000.0,
        "transEntropyJMolK": s_trans,
        "rotInternalKJMol": u_rot / 1000.0,
        "rotEntropyJMolK": s_rot,
        "elecEntropyJMolK": s_elec,
        "totalEntropyJMolK": total_entropy,
        "enthalpyCorrectionKJMol": enthalpy_corr,
        "gibbsCorrectionKJMol": gibbs_corr,
    }


class ComputeEngine:
    """Thread-safe wrapper over generativeqc.Calculator for HTTP requests."""

    def __init__(
        self,
        *,
        device: str = "auto",
        basis_dir: Path | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        if basis_dir is not None:
            resolved = Path(basis_dir)
            self.basis_dir: Path | None = resolved if resolved.is_dir() else None
        else:
            self.basis_dir = _default_basis_dir()
        self._lock = threading.Lock()
        self._aux_cache: dict[str, gqc.BasisSet] = {}
        self._catalog = _build_catalog(self.device)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "generativeqc-web-compute-server",
            "version": getattr(gqc, "__version__", "dev"),
            "device": self.device,
            "cpu": True,
            "cuda": self.device == "cuda",
            "threads": os.cpu_count() or 1,
        }

    def catalog(self) -> dict[str, Any]:
        return self._catalog

    def _validate_geometry(
        self, payload: dict[str, Any]
    ) -> tuple[list[int], np.ndarray, int, int]:
        numbers = payload.get("numbers")
        coordinates = payload.get("coordinates")
        if (
            not isinstance(numbers, list)
            or not numbers
            or len(numbers) > 2000
            or any(type(z) is not int or not 1 <= z <= 118 for z in numbers)
        ):
            raise RequestError(
                "numbers must be a non-empty list of atomic numbers (1..118)."
            )
        if (
            not isinstance(coordinates, list)
            or len(coordinates) != 3 * len(numbers)
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in coordinates
            )
        ):
            raise RequestError(
                "coordinates must be a flat list of 3*N finite Ångström values."
            )
        charge = payload.get("charge", 0)
        multiplicity = payload.get("multiplicity", 1)
        if type(charge) is not int or not -1000 <= charge <= 1000:
            raise RequestError("charge must be an integer in [-1000, 1000].")
        if type(multiplicity) is not int or not 1 <= multiplicity <= 100:
            raise RequestError("multiplicity must be an integer >= 1.")
        coords_ang = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
        return numbers, coords_ang, charge, multiplicity

    def _load_bse_from_text(self, text: str) -> gqc.BasisSet:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=True
        ) as handle:
            handle.write(text)
            handle.flush()
            return gqc.import_bse(
                Path(handle.name),
                source="web-workbench-upload",
                source_version="1",
                license="user-provided",
            )

    def _resolve_auxiliary_basis(self, name: str) -> gqc.BasisSet | str:
        clean = name.strip().lower()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            raise RequestError("Invalid auxiliary basis name.")
        if clean in self._aux_cache:
            return self._aux_cache[clean]
        if self.basis_dir is not None:
            candidate = self.basis_dir / f"{clean}.json"
            if candidate.is_file():
                loaded = gqc.import_bse(
                    candidate,
                    source="examples/web/basis-data",
                    source_version="1",
                    license="BSD-3-Clause",
                )
                self._aux_cache[clean] = loaded
                return loaded
        # Wheel-safe fallback: pass selector string directly to native basis_pack.json.
        return clean

    def _build_calculator(self, payload: dict[str, Any]) -> tuple[gqc.Calculator, int]:
        method = payload.get("method")
        if not isinstance(method, str) or not method.strip():
            raise RequestError("method must be a non-empty string.")
        method = method.strip()

        raw_basis = payload.get("basis", "")
        basis_json = payload.get("basisJson")
        basis_rep = payload.get("basisRepresentation") or None
        if basis_rep is not None and basis_rep not in {"spherical", "cartesian"}:
            raise RequestError(
                "basisRepresentation must be 'spherical' or 'cartesian'."
            )

        basis_arg: Any = None
        is_bound_composite = method.lower() in BOUND_COMPOSITE_SELECTORS
        if method.lower() in BUILTIN_BASIS_METHODS or is_bound_composite:
            basis_arg = None
        elif isinstance(basis_json, str) and basis_json.strip():
            basis_arg = self._load_bse_from_text(basis_json)
        elif isinstance(raw_basis, str) and raw_basis.strip():
            normalized = WEB_BASIS_ALIASES.get(
                raw_basis.strip().lower(), raw_basis.strip()
            )
            basis_arg = normalized
        else:
            raise RequestError("basis is required for this method.")

        kwargs: dict[str, Any] = {"device": self.device}
        if basis_rep is not None and not is_bound_composite:
            kwargs["basis_representation"] = basis_rep

        if _is_dft_method(method):
            grid_level = payload.get("grid", 3)
            if type(grid_level) is not int or not 0 <= grid_level <= 9:
                raise RequestError("grid must be an integer from 0 to 9.")
            kwargs["ks_options"] = gqc.KsOptions(grid=gqc.GridSpec.treutler(grid_level))

        aux_name = payload.get("auxiliaryBasis")
        if isinstance(aux_name, str) and aux_name.strip():
            aux_basis = self._resolve_auxiliary_basis(aux_name)
            kwargs["density_fitting"] = self.device
            kwargs["auxiliary_basis"] = aux_basis

        solver = payload.get("solverOptions") or {}
        if not isinstance(solver, dict):
            raise RequestError("solverOptions must be a JSON object.")
        if "maxScfIterations" in solver and solver["maxScfIterations"] is not None:
            val = solver["maxScfIterations"]
            if type(val) is not int or not 1 <= val <= 2000:
                raise RequestError("maxScfIterations must be an integer in [1, 2000].")
            kwargs["max_iterations"] = val
        if "energyTolerance" in solver and solver["energyTolerance"] is not None:
            val = float(solver["energyTolerance"])
            if not math.isfinite(val) or not 0.0 < val < 1.0:
                raise RequestError("energyTolerance must be in (0, 1).")
            kwargs["energy_tolerance"] = val
        if "densityTolerance" in solver and solver["densityTolerance"] is not None:
            val = float(solver["densityTolerance"])
            if not math.isfinite(val) or not 0.0 < val < 1.0:
                raise RequestError("densityTolerance must be in (0, 1).")
            kwargs["density_tolerance"] = val
        max_opt_steps = 60
        if "maxOptSteps" in solver and solver["maxOptSteps"] is not None:
            val = solver["maxOptSteps"]
            if type(val) is not int or not 1 <= val <= 500:
                raise RequestError("maxOptSteps must be an integer in [1, 500].")
            max_opt_steps = val

        calc = gqc.Calculator(method, basis_arg, **kwargs)
        return calc, max_opt_steps

    def run_singlepoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        numbers, coords_ang, charge, multiplicity = self._validate_geometry(payload)
        with_forces = bool(payload.get("withForces", False))
        props = ("energy", "forces") if with_forces else ("energy",)
        coords_bohr = coords_ang * BOHR_PER_ANGSTROM
        atoms = [
            gqc.Atom(z, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
            for z, xyz in zip(numbers, coords_bohr, strict=True)
        ]
        started = time.perf_counter()
        with self._lock:
            calc, _ = self._build_calculator(payload)
            result = calc.singlepoint(
                atoms, charge=charge, multiplicity=multiplicity, properties=props
            )
        elapsed = time.perf_counter() - started
        forces_flat = (
            None
            if result.forces is None
            else [float(v) for v in np.asarray(result.forces, dtype=np.float64).ravel()]
        )
        return {
            "energy": float(result.energy),
            "iterations": int(result.iterations),
            "residual": float(result.density_rms),
            "optimized": False,
            "coordinates": [float(v) for v in coords_ang.ravel()],
            "forces": forces_flat,
            "diagnostics": _format_diagnostics(result),
            "orbitals": None,
            "wasmSeconds": elapsed,
            "backendSeconds": elapsed,
            "serverDevice": self.device,
        }

    def run_optimize(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Bounded Cartesian BFGS geometry optimizer using native analytic forces."""
        numbers, coords_ang, charge, multiplicity = self._validate_geometry(payload)
        x = (coords_ang * BOHR_PER_ANGSTROM).ravel().copy()
        n_dim = x.size
        solver = payload.get("solverOptions") or {}
        raw_force_tol = (
            solver.get("optForceTolerance") if isinstance(solver, dict) else None
        )
        if raw_force_tol is not None:
            force_tol = float(raw_force_tol)
            if not math.isfinite(force_tol) or not 1e-6 <= force_tol < 1.0:
                raise RequestError("optForceTolerance must be in [1e-6, 1).")
        else:
            force_tol = 3.0e-4
        max_step_bohr = 0.3

        started = time.perf_counter()
        with self._lock:
            calc, max_steps = self._build_calculator(payload)

            def evaluate(vec_bohr: np.ndarray) -> tuple[float, np.ndarray, gqc.Result]:
                pts = vec_bohr.reshape(-1, 3)
                atoms = [
                    gqc.Atom(z, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
                    for z, xyz in zip(numbers, pts, strict=True)
                ]
                res = calc.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy", "forces"),
                )
                if res.forces is None:
                    raise RuntimeError(
                        "Analytic forces were not returned by calculator."
                    )
                grad = -np.asarray(res.forces, dtype=np.float64).ravel()
                return float(res.energy), grad, res

            energy, grad, last_result = evaluate(x)
            max_force = float(np.max(np.linalg.norm(grad.reshape(-1, 3), axis=1)))
            evaluations: list[list[float]] = [[energy, max_force]]
            trajectory: list[dict[str, Any]] = [
                {
                    "step": 0,
                    "energy": float(energy),
                    "maxForce": float(max_force),
                    "coordinates": np.round(x / BOHR_PER_ANGSTROM, 6).tolist(),
                }
            ]
            inv_hess = np.eye(n_dim, dtype=np.float64)
            steps = 0

            while steps < max_steps and max_force > force_tol:
                direction = -(inv_hess @ grad)
                if float(np.dot(direction, grad)) >= 0.0:
                    inv_hess = np.eye(n_dim, dtype=np.float64)
                    direction = -grad
                atom_norms = np.linalg.norm(direction.reshape(-1, 3), axis=1)
                max_disp = float(np.max(atom_norms)) if atom_norms.size else 0.0
                if max_disp > max_step_bohr:
                    direction *= max_step_bohr / max_disp

                # Backtracking Armijo line search to guarantee monotone descent.
                alpha = 1.0
                slope = float(np.dot(grad, direction))
                accepted = False
                for _ in range(8):
                    trial_x = x + alpha * direction
                    trial_e, trial_g, trial_res = evaluate(trial_x)
                    trial_max_f = float(
                        np.max(np.linalg.norm(trial_g.reshape(-1, 3), axis=1))
                    )
                    evaluations.append([trial_e, trial_max_f])
                    if trial_e <= energy + 1.0e-4 * alpha * slope or (
                        trial_e <= energy and trial_max_f < max_force
                    ):
                        s = trial_x - x
                        y = trial_g - grad
                        sy = float(np.dot(s, y))
                        if sy > 1.0e-12:
                            rho = 1.0 / sy
                            # O(N^2) symmetric rank-2 BFGS update, algebraically
                            # equivalent to (I - rho s y^T) H (I - rho y s^T) + rho s s^T.
                            hy = inv_hess @ y
                            yhy = float(np.dot(y, hy))
                            inv_hess += (rho * (1.0 + rho * yhy)) * np.outer(
                                s, s
                            ) - rho * (np.outer(s, hy) + np.outer(hy, s))
                        x, energy, grad, last_result, max_force = (
                            trial_x,
                            trial_e,
                            trial_g,
                            trial_res,
                            trial_max_f,
                        )
                        steps += 1
                        if len(trajectory) < 500:
                            trajectory.append(
                                {
                                    "step": int(steps),
                                    "energy": float(energy),
                                    "maxForce": float(max_force),
                                    "coordinates": np.round(
                                        x / BOHR_PER_ANGSTROM, 6
                                    ).tolist(),
                                }
                            )
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break

        elapsed = time.perf_counter() - started
        diagnostics = _format_diagnostics(last_result)
        diagnostics["geometryEvaluations"] = evaluations
        coords_out_ang = (x / BOHR_PER_ANGSTROM).tolist()
        forces_out = (-grad).tolist()
        return {
            "energy": float(energy),
            "iterations": int(steps),
            "residual": float(max_force),
            "optimized": True,
            "coordinates": coords_out_ang,
            "forces": forces_out,
            "diagnostics": diagnostics,
            "trajectory": trajectory,
            "orbitals": None,
            "wasmSeconds": elapsed,
            "backendSeconds": elapsed,
            "serverDevice": self.device,
        }

    def run_vibrations(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Central-difference harmonic vibrations and RRHO thermochemistry."""
        numbers, coords_ang, charge, multiplicity = self._validate_geometry(payload)
        temperature = payload.get("temperature", 298.15)
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0.0
        ):
            raise RequestError("temperature must be a finite positive number (K).")
        temperature_k = float(temperature)

        masses = np.asarray(
            [float(standard_atomic_weight(z)) for z in numbers], dtype=np.float64
        )
        coords_bohr = coords_ang * BOHR_PER_ANGSTROM
        n_dim = coords_bohr.size
        step_bohr = 0.005
        force_tol = 1.0e-3

        with self._lock:
            calc, _ = self._build_calculator(payload)

            def forces_at(vec_bohr: np.ndarray) -> np.ndarray:
                pts = vec_bohr.reshape(-1, 3)
                atoms = [
                    gqc.Atom(z, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
                    for z, xyz in zip(numbers, pts, strict=True)
                ]
                res = calc.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy", "forces"),
                )
                if res.forces is None:
                    raise RuntimeError(
                        "Analytic forces are unavailable for vibrations."
                    )
                return np.asarray(res.forces, dtype=np.float64).ravel()

            center_vec = coords_bohr.ravel()
            center_forces = forces_at(center_vec)
            max_force = float(
                np.max(np.linalg.norm(center_forces.reshape(-1, 3), axis=1))
            )
            stationary = max_force <= force_tol

            hessian = np.zeros((n_dim, n_dim), dtype=np.float64)
            displaced = center_vec.copy()
            for col in range(n_dim):
                displaced[col] = center_vec[col] + step_bohr
                f_plus = forces_at(displaced)
                displaced[col] = center_vec[col] - step_bohr
                f_minus = forces_at(displaced)
                displaced[col] = center_vec[col]
                hessian[:, col] = (f_minus - f_plus) / (2.0 * step_bohr)

        asymmetry = float(np.max(np.abs(hessian - hessian.T)))
        sym_hessian = 0.5 * (hessian + hessian.T)
        analysis = gqc.analyze_harmonic_modes(
            sym_hessian,
            coordinates=coords_bohr,
            masses=masses,
            hessian_units="hartree/bohr^2",
            coordinate_units="bohr",
            mass_units="dalton",
            symmetrize=False,
        )
        modes = [
            {
                "frequencyCm1": float(freq),
                "displacements": [float(v) for v in mode.ravel()],
            }
            for freq, mode in zip(
                analysis.frequencies_cm1, analysis.cartesian_modes, strict=True
            )
        ]
        thermo = (
            _compute_rrho_thermo(
                analysis.frequencies_cm1,
                temperature_k,
                masses,
                coords_bohr,
                multiplicity,
                bool(analysis.linear),
            )
            if stationary
            else None
        )
        return {
            "temperatureK": temperature_k,
            "stepBohr": step_bohr,
            "rigidCount": int(analysis.rigid_mode_count),
            "asymmetry": asymmetry,
            "stationary": stationary,
            "maxForceEhBohr": max_force,
            "forceToleranceEhBohr": force_tol,
            "modes": modes,
            "thermo": thermo,
        }

    def run_ts_opt(self, payload: dict[str, Any]) -> dict[str, Any]:
        """First-order transition-state optimization via native saddle corrector + harmonic verification."""
        numbers, coords_ang, charge, multiplicity = self._validate_geometry(payload)
        raw_temp = payload.get("temperature", 298.15)
        if (
            isinstance(raw_temp, bool)
            or not isinstance(raw_temp, (int, float))
            or not math.isfinite(float(raw_temp))
            or float(raw_temp) <= 0.0
        ):
            raise RequestError("temperature must be a finite positive number (K).")
        temperature_k = float(raw_temp)
        coords_bohr = coords_ang * BOHR_PER_ANGSTROM
        masses = np.asarray(
            [float(standard_atomic_weight(z)) for z in numbers], dtype=np.float64
        )
        step_bohr = 0.005
        n_dim = coords_bohr.size

        started = time.perf_counter()
        evaluations: list[list[float]] = []
        trajectory: list[dict[str, Any]] = []
        last_result: gqc.Result | None = None

        with self._lock:
            calc, max_steps = self._build_calculator(payload)

            def eval_forces(pts_bohr: np.ndarray) -> tuple[float, np.ndarray]:
                nonlocal last_result
                atoms = [
                    gqc.Atom(z, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
                    for z, xyz in zip(numbers, pts_bohr, strict=True)
                ]
                res = calc.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy", "forces"),
                )
                if res.forces is None:
                    raise RuntimeError(
                        "Analytic forces are unavailable for TS optimization."
                    )
                last_result = res
                return float(res.energy), np.asarray(res.forces, dtype=np.float64)

            def energy_gradient(pts_bohr: np.ndarray) -> tuple[float, np.ndarray]:
                energy_val, forces_arr = eval_forces(pts_bohr)
                grad = -forces_arr
                max_f = float(np.max(np.linalg.norm(forces_arr, axis=1)))
                evaluations.append([energy_val, max_f])
                return energy_val, grad

            def numerical_hessian(pts_bohr: np.ndarray) -> np.ndarray:
                base = pts_bohr.ravel().copy()
                hess = np.zeros((n_dim, n_dim), dtype=np.float64)
                displaced = base.copy()
                for col in range(n_dim):
                    displaced[col] = base[col] + step_bohr
                    _, f_plus = eval_forces(displaced.reshape(-1, 3))
                    displaced[col] = base[col] - step_bohr
                    _, f_minus = eval_forces(displaced.reshape(-1, 3))
                    displaced[col] = base[col]
                    hess[:, col] = (f_minus.ravel() - f_plus.ravel()) / (
                        2.0 * step_bohr
                    )
                return 0.5 * (hess + hess.T)

            def on_progress(obs: SaddleProgress) -> None:
                rec = obs.receipt
                if not rec.get("has_valid_state", False):
                    return
                trajectory.append(
                    {
                        "step": int(rec["accepted_steps"]),
                        "attempts": int(rec["attempts"]),
                        "energy": _finite_or_none(rec["energy"]),
                        "gradRms": _finite_or_none(rec["gradient_rms"]),
                        "gradMax": _finite_or_none(rec["gradient_max"]),
                        "targetCurvature": _finite_or_none(rec["target_curvature"]),
                        "targetOverlap": _finite_or_none(rec["target_overlap"]),
                        "trustRadius": _finite_or_none(rec["trust_radius"]),
                        "coordinates": (
                            obs.coordinates.ravel() / BOHR_PER_ANGSTROM
                        ).tolist(),
                    }
                )

            options = SaddleOptions(
                project_rigid_motions=True,
                max_attempts=max(1, min(int(max_steps), 100)),
            )
            saddle_res = correct_saddle(
                coords_bohr,
                energy_gradient=energy_gradient,
                hessian=numerical_hessian,
                options=options,
                progress=on_progress,
            )

        elapsed = time.perf_counter() - started
        rec = saddle_res.receipt
        if not rec.get("has_valid_state", False) or saddle_res.gradient is None:
            raise RuntimeError(
                saddle_res.detail
                or "Transition state optimization failed before a valid state."
            )

        final_coords_bohr = np.asarray(saddle_res.coordinates, dtype=np.float64)
        final_forces = -np.asarray(saddle_res.gradient, dtype=np.float64)
        max_force_atom = float(np.max(np.linalg.norm(final_forces, axis=1)))

        vibrations_payload: dict[str, Any] | None = None
        imaginary_count = 0
        imaginary_mode_index = -1
        imaginary_freq_cm1: float | None = None
        if saddle_res.hessian is not None:
            raw_h = np.asarray(saddle_res.hessian, dtype=np.float64)
            asymmetry = float(np.max(np.abs(raw_h - raw_h.T)))
            sym_h = 0.5 * (raw_h + raw_h.T)
            analysis = gqc.analyze_harmonic_modes(
                sym_h,
                coordinates=final_coords_bohr,
                masses=masses,
                hessian_units="hartree/bohr^2",
                coordinate_units="bohr",
                mass_units="dalton",
                symmetrize=False,
            )
            modes = []
            for idx, (freq, mode) in enumerate(
                zip(analysis.frequencies_cm1, analysis.cartesian_modes, strict=True)
            ):
                freq_val = float(freq)
                if freq_val < -10.0:
                    imaginary_count += 1
                    if imaginary_mode_index < 0 or (
                        imaginary_freq_cm1 is not None and freq_val < imaginary_freq_cm1
                    ):
                        imaginary_mode_index = idx
                        imaginary_freq_cm1 = freq_val
                modes.append(
                    {
                        "frequencyCm1": freq_val,
                        "displacements": [float(v) for v in mode.ravel()],
                    }
                )
            stationary = max_force_atom <= 1.0e-3
            vibrations_payload = {
                "temperatureK": temperature_k,
                "stepBohr": step_bohr,
                "rigidCount": int(analysis.rigid_mode_count),
                "asymmetry": asymmetry,
                "stationary": stationary,
                "maxForceEhBohr": max_force_atom,
                "forceToleranceEhBohr": 1.0e-3,
                "modes": modes,
                "thermo": None,
            }

        diagnostics: dict[str, Any] = (
            _format_diagnostics(last_result)
            if last_result is not None
            else {"electronicIterations": 0}
        )
        diagnostics["geometryEvaluations"] = evaluations

        ts_payload: dict[str, Any] = {
            "status": str(rec["status"]),
            "stationaryVerified": bool(rec["stationary_verified"]),
            "negativeCurvatures": int(rec["negative_curvatures"]),
            "nearZeroCurvatures": int(rec["near_zero_curvatures"]),
            "targetCurvature": _finite_or_none(rec["target_curvature"]),
            "targetOverlap": _finite_or_none(rec["target_overlap"]),
            "gradientRms": _finite_or_none(rec["gradient_rms"]),
            "gradientMax": _finite_or_none(rec["gradient_max"]),
            "trustRadius": _finite_or_none(rec["trust_radius"]),
            "acceptedSteps": int(rec["accepted_steps"]),
            "attempts": int(rec["attempts"]),
            "hessianCalls": int(rec["hessian_calls"]),
            "energyGradientCalls": int(rec["energy_gradient_calls"]),
            "imaginaryCount": imaginary_count,
            "imaginaryModeIndex": imaginary_mode_index,
            "imaginaryFreqCm1": imaginary_freq_cm1,
            "failure": str(saddle_res.detail or ""),
            "trajectory": trajectory,
        }
        return {
            "energy": float(rec["energy"]),
            "iterations": int(rec["accepted_steps"]),
            "residual": float(rec["gradient_max"]),
            "optimized": True,
            "task": "ts",
            "coordinates": (final_coords_bohr.ravel() / BOHR_PER_ANGSTROM).tolist(),
            "forces": final_forces.ravel().tolist(),
            "diagnostics": diagnostics,
            "orbitals": None,
            "ts": ts_payload,
            "vibrations": vibrations_payload,
            "wasmSeconds": elapsed,
            "backendSeconds": elapsed,
            "serverDevice": self.device,
        }


class WebComputeHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying ComputeEngine and security configuration."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        engine: ComputeEngine,
        allow_origins: tuple[str, ...] | None,
        token: str | None,
        max_payload_bytes: int,
    ) -> None:
        self.engine = engine
        self.allow_origins = allow_origins
        self.token = token
        self.max_payload_bytes = max_payload_bytes
        super().__init__(server_address, WebComputeHandler)


class WebComputeHandler(BaseHTTPRequestHandler):
    """Minimal JSON HTTP handler matching examples/web/remote-engine.mjs."""

    server: WebComputeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _cors_origin(self) -> str | None:
        return resolve_cors_origin(
            self.headers.get("Origin"), self.server.allow_origins
        )

    def _send_cors_headers(self) -> None:
        allowed = self._cors_origin()
        if allowed is not None and "\r" not in allowed and "\n" not in allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")
            # Required by Chrome/Edge Private Network Access (PNA) so HTTPS sites
            # (e.g. https://qcweb.jinzhezeng.group) can reach 127.0.0.1 cleanly.
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = self.server.token
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(
                HTTPStatus.UNAUTHORIZED, {"error": "Missing or invalid Bearer token."}
            )
            return False
        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, expected):
            self._send_json(
                HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized Bearer token."}
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestError(
                "Missing Content-Length header.", HTTPStatus.LENGTH_REQUIRED
            )
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestError("Invalid Content-Length header.") from exc
        if length < 0 or length > self.server.max_payload_bytes:
            raise RequestError(
                f"Payload exceeds maximum limit ({self.server.max_payload_bytes} bytes).",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RequestError(f"Invalid JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RequestError("JSON request body must be an object.")
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(HTTPStatus.OK, self.server.engine.health())
        elif path == "/catalog":
            self._send_json(HTTPStatus.OK, self.server.engine.catalog())
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json_body()
            if path == "/run":
                result = self.server.engine.run_singlepoint(payload)
            elif path == "/optimize":
                result = self.server.engine.run_optimize(payload)
            elif path == "/ts":
                result = self.server.engine.run_ts_opt(payload)
            elif path == "/vibrations":
                result = self.server.engine.run_vibrations(payload)
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"}
                )
                return
            self._send_json(HTTPStatus.OK, result)
        except RequestError as exc:
            self._send_json(exc.status, {"error": str(exc)})
        except (
            ValueError,
            TypeError,
            RuntimeError,
            NotImplementedError,
            OSError,
            MemoryError,
            KeyError,
        ) as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    device: str = "auto",
    allow_origins: tuple[str, ...] | None = None,
    token: str | None = None,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    basis_dir: Path | None = None,
) -> WebComputeHTTPServer:
    """Create a configured WebComputeHTTPServer instance (used by CLI and tests).

    When *allow_origins* is None, defaults to `DEFAULT_ALLOW_ORIGINS` plus any
    loopback origin (`127.0.0.1`, `localhost`, `[::1]`).
    """
    engine = ComputeEngine(device=device, basis_dir=basis_dir)
    return WebComputeHTTPServer(
        (host, port),
        engine=engine,
        allow_origins=allow_origins,
        token=token,
        max_payload_bytes=max_payload_bytes,
    )


def _parse_origins(values: list[str] | None) -> tuple[str, ...] | None:
    if not values:
        return None
    origins: list[str] = []
    for item in values:
        for piece in item.split(","):
            cleaned = piece.strip()
            if cleaned:
                origins.append(cleaned)
    return tuple(origins) or None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generativeqc-serve",
        description=(
            "Zero-config local/remote native compute server for the "
            "GenerativeQC Web Workbench (https://qcweb.jinzhezeng.group)."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1 loopback only).",
    )
    parser.add_argument(
        "--port", type=int, default=8787, help="TCP listen port (default: 8787)."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute backend device (default: auto).",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        help=(
            "Override allowed CORS Origin(s) (repeatable or comma-separated; "
            "defaults to https://qcweb.jinzhezeng.group, GitHub Pages, and "
            "loopback origins; pass '*' explicitly to allow all)."
        ),
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Explicit Bearer token (default: auto-generated secure random token).",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable Bearer token authentication (for trusted local workflows only).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the Web Workbench one-click connect link in your browser on startup.",
    )
    parser.add_argument(
        "--web-url",
        default=DEFAULT_WEB_URL,
        help=f"Web Workbench base URL for one-click connect (default: {DEFAULT_WEB_URL}).",
    )
    parser.add_argument(
        "--max-payload-bytes",
        type=int,
        default=DEFAULT_MAX_PAYLOAD_BYTES,
        help=f"Maximum JSON request body size in bytes (default: {DEFAULT_MAX_PAYLOAD_BYTES}).",
    )
    parser.add_argument(
        "--basis-dir",
        type=Path,
        default=None,
        help="Optional directory of extra BSE JSON auxiliary bases.",
    )
    return parser


def resolve_cli_token(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> str | None:
    """Resolve the effective Bearer token for `generativeqc-serve`."""
    if args.no_auth and args.token:
        parser.error("--no-auth cannot be combined with --token.")
    if args.no_auth:
        return None
    if args.token:
        return str(args.token)
    return secrets.token_urlsafe(18)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    effective_token = resolve_cli_token(args, parser)
    server = create_server(
        host=args.host,
        port=args.port,
        device=args.device,
        allow_origins=_parse_origins(args.allow_origin),
        token=effective_token,
        max_payload_bytes=args.max_payload_bytes,
        basis_dir=args.basis_dir,
    )
    bound_host_raw, bound_port = server.server_address[:2]
    bound_host = (
        bound_host_raw.decode("ascii")
        if isinstance(bound_host_raw, (bytes, bytearray))
        else str(bound_host_raw)
    )
    try:
        is_unspecified = ipaddress.ip_address(bound_host).is_unspecified
    except ValueError:
        is_unspecified = not bound_host
    client_host = "127.0.0.1" if is_unspecified else bound_host
    backend_url = f"http://{client_host}:{bound_port}"
    connect_url = build_connect_url(
        backend_url, token=effective_token, web_url=args.web_url
    )
    threads = os.cpu_count() or 1
    print(
        f"GenerativeQC Native Compute Server listening on http://{bound_host}:{bound_port} "
        f"(device={server.engine.device}, threads={threads}, "
        f"auth={'on' if effective_token else 'off'})",
        flush=True,
    )
    if effective_token:
        print(f"Bearer token: {effective_token}", flush=True)
    print(f"One-click Web Workbench connect: {connect_url}", flush=True)
    if args.open:
        webbrowser.open(connect_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
