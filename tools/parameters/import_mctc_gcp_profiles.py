"""Parse pinned simple-dftd3 gCP Fortran parameter tables into canonical JSON.

Consumes the SHA-256 verified ``simple-dftd3`` (commit ``41d5a07b...``) files
``src/dftd3/gcp/param.f90``, ``src/dftd3/gcp.f90``, and ``src/dftd3/data/vdwrad.f90``
and emits:
  1. ``tools/parameters/gcp_profiles.json`` containing per-element Slater/emiss/xv
     tables and shared H-Ar van der Waals radii for 14 standard mctc-gcp profiles.
  2. Validated override entries ready to merge into
     ``tools/parameters/method_parameter_overrides.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_REVISION = "41d5a07b98ce15e97bec7a1815869725f6c7b0c2"
EXPECTED_SHA256 = {
    "src/dftd3/gcp/param.f90": "3edc7b569cff3cf47dffd06395de02b3d45aabb4d4be368debf87fbafd56fa4e",
    "src/dftd3/gcp.f90": "c1d69f640c9a7498618998a97b40a1629554ede31001ceab3060dc2f84c8be1e",
    "src/dftd3/data/vdwrad.f90": "3f08b5755bfd643d6dbb56fd544c117145473a4b27138978a25d0475af985575",
}


def _strip_fortran_comments_and_join(text: str) -> str:
    cleaned: list[str] = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].rstrip()
        if not line:
            continue
        if cleaned and cleaned[-1].endswith("&"):
            cleaned[-1] = (
                cleaned[-1][:-1].rstrip() + " " + line.lstrip().lstrip("&").lstrip()
            )
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _parse_real_array(joined: str, name: str) -> list[float]:
    m = re.search(
        rf"real\(wp\),\s*parameter\s*::\s*{re.escape(name)}\(\*\)\s*=\s*\[(.*?)\]",
        joined,
        re.IGNORECASE,
    )
    if m is None:
        raise ValueError(f"missing Fortran real array {name}")
    body = re.sub(r"^\s*real\(wp\)\s*::", "", m.group(1), flags=re.IGNORECASE)
    vals: list[float] = []
    for raw_tok in body.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        sm = re.fullmatch(r"([a-z0-9_]+)\((\d*):(\d*)\)", tok, re.IGNORECASE)
        if sm:
            ref = _parse_real_array(joined, sm.group(1))
            lo = int(sm.group(2)) - 1 if sm.group(2) else 0
            hi = int(sm.group(3)) if sm.group(3) else len(ref)
            vals.extend(ref[lo:hi])
            continue
        im = re.fullmatch(r"([a-z0-9_]+)\((\d+)\)", tok, re.IGNORECASE)
        if im:
            ref = _parse_real_array(joined, im.group(1))
            vals.append(ref[int(im.group(2)) - 1])
            continue
        num_str = (
            re.sub(r"_wp$", "", tok, flags=re.IGNORECASE)
            .replace("d", "e")
            .replace("D", "e")
        )
        vals.append(float(num_str))
    return vals


def _parse_int_array(joined: str, name: str) -> list[int]:
    m = re.search(
        rf"integer,\s*parameter\s*::\s*{re.escape(name)}\(\*\)\s*=\s*\[(.*?)\]",
        joined,
        re.IGNORECASE,
    )
    if m is None:
        raise ValueError(f"missing Fortran int array {name}")
    vals: list[int] = []
    for raw_tok in m.group(1).split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        sm = re.fullmatch(r"([a-z0-9_]+)\((\d*):(\d*)\)", tok, re.IGNORECASE)
        if sm:
            ref = _parse_int_array(joined, sm.group(1))
            lo = int(sm.group(2)) - 1 if sm.group(2) else 0
            hi = int(sm.group(3)) if sm.group(3) else len(ref)
            vals.extend(ref[lo:hi])
            continue
        im = re.fullmatch(r"([a-z0-9_]+)\((\d+)\)", tok, re.IGNORECASE)
        if im:
            ref = _parse_int_array(joined, im.group(1))
            vals.append(ref[int(im.group(2)) - 1])
            continue
        vals.append(int(tok))
    return vals


def _shell_for_z(z: int) -> int:
    if z <= 2:
        return 1
    if z <= 10:
        return 2
    if z <= 18:
        return 3
    raise ValueError(f"only H-Ar (Z=1..18) supported here, got Z={z}")


def _nel_for_z(z: int) -> int:
    # Matches number_of_electrons(izp, valence_minimal_basis=.false.) for Z=1..18
    return z


# Exact Grimme/simple-dftd3 (41d5a07b) profiles for H-Ar (Z=1..18)
PROFILE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "r2SCAN-3c",
        "cpp_symbol": "kR2scan3cGcp",
        "profile": "r2scan3c",
        "basis": "def2-mTZVPP",
        "emiss_arr": "emiss_hf_def2mtzvpp",
        "nbas_arr": "nbas_def2mtzvpp",
        "sigma": 1.0,
        "eta": 1.315,
        "eta_spec": 1.15,
        "alpha": 0.941,
        "beta": 1.4636,
        "damping": True,
        "damping_scale": 4.0,
        "damping_exponent": 6.0,
        "r2scan3c_xv_override": True,
    },
    {
        "name": "PBEh-3c",
        "cpp_symbol": "kPbeh3cGcp",
        "profile": "pbeh3c",
        "basis": "def2-mSVP",
        "emiss_arr": "emiss_hf_pbeh3c",
        "nbas_arr": "nbas_msvp",
        "sigma": 1.0,
        "eta": 1.32492,
        "eta_spec": 1.0,
        "alpha": 0.27649,
        "beta": 1.95600,
        "damping": True,
        "damping_scale": 4.0,
        "damping_exponent": 6.0,
    },
    {
        "name": "HSE-3c",
        "cpp_symbol": "kHse3cGcp",
        "profile": "hse3c",
        "basis": "def2-mSVP",
        "emiss_arr": "emiss_hf_pbeh3c",
        "nbas_arr": "nbas_msvp",
        "sigma": 1.0,
        "eta": 1.32378,
        "eta_spec": 1.0,
        "alpha": 0.28314,
        "beta": 1.94527,
        "damping": True,
        "damping_scale": 4.0,
        "damping_exponent": 6.0,
    },
    {
        "name": "HF-3c",
        "cpp_symbol": "kHf3cGcp",
        "profile": "hf3c",
        "basis": "MINIX",
        "emiss_arr": "emiss_hf_minix",
        "nbas_arr": "nbas_minix",
        "sigma": 0.1290,
        "eta": 1.1526,
        "eta_spec": 1.0,
        "alpha": 1.1549,
        "beta": 1.1763,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
        "srb_rscal": 0.7,
        "srb_qscal": 0.03,
    },
    {
        "name": "DFT/def2-SV(P)",
        "cpp_symbol": "kDftDef2SvpMinusGcp",
        "profile": "dft/sv(p)",
        "basis": "def2-SV(P)",
        "emiss_arr": "emiss_hf_sv_p",
        "nbas_arr": "nbas_sv_p",
        "sigma": 0.2424,
        "eta": 1.2371,
        "eta_spec": 1.0,
        "alpha": 0.6076,
        "beta": 1.4078,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "DFT/def2-SVP",
        "cpp_symbol": "kDftDef2SvpGcp",
        "profile": "dft/svp",
        "basis": "def2-SVP",
        "emiss_arr": "emiss_hf_svp",
        "nbas_arr": "nbas_svp",
        "sigma": 0.2990,
        "eta": 1.2605,
        "eta_spec": 1.0,
        "alpha": 0.6438,
        "beta": 1.3694,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "DFT/def2-TZVP",
        "cpp_symbol": "kDftDef2TzvpGcp",
        "profile": "dft/tz",
        "basis": "def2-TZVP",
        "emiss_arr": "emiss_hf_tz",
        "nbas_arr": "nbas_tz",
        "sigma": 0.2905,
        "eta": 2.2495,
        "eta_spec": 1.0,
        "alpha": 0.8120,
        "beta": 1.4412,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "DFT/6-31G*",
        "cpp_symbol": "kDft631gdGcp",
        "profile": "dft/631gd",
        "basis": "6-31G*",
        "emiss_arr": "emiss_hf_631gd",
        "nbas_arr": "nbas_631gd",
        "sigma": 0.3405,
        "eta": 1.6127,
        "eta_spec": 1.0,
        "alpha": 0.8589,
        "beta": 1.2830,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "DFT/cc-pVDZ",
        "cpp_symbol": "kDftCcPvdzGcp",
        "profile": "dft/ccdz",
        "basis": "cc-pVDZ",
        "emiss_arr": "emiss_hf_ccdz",
        "nbas_arr": "nbas_ccdz",
        "sigma": 0.5383,
        "eta": 1.6482,
        "eta_spec": 1.0,
        "alpha": 0.6230,
        "beta": 1.4523,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "DFT/aug-cc-pVDZ",
        "cpp_symbol": "kDftAugCcPvdzGcp",
        "profile": "dft/accdz",
        "basis": "aug-cc-pVDZ",
        "emiss_arr": "emiss_hf_accdz",
        "nbas_arr": "nbas_accdz",
        "sigma": 0.1465,
        "eta": 0.0500,
        "eta_spec": 1.0,
        "alpha": 0.6003,
        "beta": 0.8761,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "HF/def2-SVP",
        "cpp_symbol": "kHfDef2SvpGcp",
        "profile": "hf/svp",
        "basis": "def2-SVP",
        "emiss_arr": "emiss_hf_svp",
        "nbas_arr": "nbas_svp",
        "sigma": 0.2054,
        "eta": 1.3157,
        "eta_spec": 1.0,
        "alpha": 0.8136,
        "beta": 1.2572,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "HF/def2-TZVP",
        "cpp_symbol": "kHfDef2TzvpGcp",
        "profile": "hf/tz",
        "basis": "def2-TZVP",
        "emiss_arr": "emiss_hf_tz",
        "nbas_arr": "nbas_tz",
        "sigma": 0.3127,
        "eta": 1.9914,
        "eta_spec": 1.0,
        "alpha": 1.0216,
        "beta": 1.2833,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "HF/6-31G*",
        "cpp_symbol": "kHf631gdGcp",
        "profile": "hf/631gd",
        "basis": "6-31G*",
        "emiss_arr": "emiss_hf_631gd",
        "nbas_arr": "nbas_631gd",
        "sigma": 0.2048,
        "eta": 1.5652,
        "eta_spec": 1.0,
        "alpha": 0.9447,
        "beta": 1.2100,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
    {
        "name": "HF/MINIS",
        "cpp_symbol": "kHfMinisGcp",
        "profile": "hf/minis",
        "basis": "MINIS",
        "emiss_arr": "emiss_hf_minis",
        "nbas_arr": "nbas_minis",
        "sigma": 0.1290,
        "eta": 1.1526,
        "eta_spec": 1.0,
        "alpha": 1.1549,
        "beta": 1.1763,
        "damping": False,
        "damping_scale": 0.0,
        "damping_exponent": 0.0,
    },
)


def _resolve_source(source_dir: Path, rel_path: str) -> Path:
    nested = source_dir / rel_path
    if nested.is_file():
        return nested
    flat = source_dir / rel_path.replace("/", "_")
    if flat.is_file():
        return flat
    raise FileNotFoundError(
        f"missing pinned upstream file {rel_path!r} under {source_dir}"
    )


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tools/parameters/gcp_profiles.json",
    )
    args = parser.parse_args()

    param_path = _resolve_source(args.source_dir, "src/dftd3/gcp/param.f90")
    gcp_path = _resolve_source(args.source_dir, "src/dftd3/gcp.f90")
    vdw_path = _resolve_source(args.source_dir, "src/dftd3/data/vdwrad.f90")
    for path, key in (
        (param_path, "src/dftd3/gcp/param.f90"),
        (gcp_path, "src/dftd3/gcp.f90"),
        (vdw_path, "src/dftd3/data/vdwrad.f90"),
    ):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256[key]:
            raise RuntimeError(f"SHA-256 mismatch for {key}: {digest}")

    joined = _strip_fortran_comments_and_join(param_path.read_text(encoding="utf-8"))
    slater_s = _parse_real_array(joined, "slater_s")
    slater_p = _parse_real_array(joined, "slater_p")
    slater_base = slater_s[:2] + [
        (s + p) / 2.0 for s, p in zip(slater_s[2:18], slater_p[2:18], strict=True)
    ]
    emiss_sv = _parse_real_array(joined, "emiss_hf_sv")
    emiss_svp = _parse_real_array(joined, "emiss_hf_svp")
    nbas_sv = _parse_int_array(joined, "nbas_sv")
    nbas_svp = _parse_int_array(joined, "nbas_svp")

    # Reuse the exact verified H-Ar vdw_pair_radii_angstrom table from r2scan3c_gcp.json
    r2scan3c_ref = json.loads(
        (ROOT / "tools/parameters/r2scan3c_gcp.json").read_text(encoding="utf-8")
    )
    vdw_pair_radii = r2scan3c_ref["vdw_pair_radii_angstrom"]

    def _get_emiss(arr_name: str) -> list[float]:
        if arr_name == "emiss_hf_sv_p":
            return [emiss_sv[0], *emiss_svp[1:]]
        return _parse_real_array(joined, arr_name)

    def _get_nbas(arr_name: str) -> list[int]:
        if arr_name == "nbas_sv_p":
            return [nbas_sv[0], *nbas_svp[1:]]
        return _parse_int_array(joined, arr_name)

    profiles_out: dict[str, Any] = {}
    for spec in PROFILE_SPECS:
        emiss_arr = _get_emiss(spec["emiss_arr"])
        nbas_arr = _get_nbas(spec["nbas_arr"])
        elements = []
        for z in range(1, 19):
            slater = spec["eta"] * slater_base[z - 1]
            if spec["eta_spec"] != 1.0 and z > 10:
                slater *= spec["eta_spec"]
            if spec.get("r2scan3c_xv_override"):
                xv = {6: 3.0, 7: 0.5, 8: 0.5}.get(z, 1.0)
            else:
                xv = float(nbas_arr[z - 1]) - 0.5 * _nel_for_z(z)
            elements.append(
                {
                    "atomic_number": z,
                    "emiss": emiss_arr[z - 1],
                    "shell": _shell_for_z(z),
                    "slater": slater,
                    "xv": xv,
                }
            )
        entry: dict[str, Any] = {
            "name": spec["name"],
            "cpp_symbol": spec["cpp_symbol"],
            "profile": spec["profile"],
            "basis": spec["basis"],
            "supported_atomic_numbers": list(range(1, 19)),
            "parameters": {
                "sigma": spec["sigma"],
                "eta": spec["eta"],
                "eta_spec": spec["eta_spec"],
                "alpha": spec["alpha"],
                "beta": spec["beta"],
                "damping": spec["damping"],
                "damping_scale": spec["damping_scale"],
                "damping_exponent": spec["damping_exponent"],
            },
            "elements": elements,
        }
        if "srb_rscal" in spec:
            entry["srb"] = {
                "rscal": spec["srb_rscal"],
                "qscal": spec["srb_qscal"],
            }
        profiles_out[spec["name"]] = entry

    # Cross-check r2SCAN-3c elements match tools/parameters/r2scan3c_gcp.json exactly
    for got, ref in zip(
        profiles_out["r2SCAN-3c"]["elements"], r2scan3c_ref["elements"], strict=True
    ):
        assert got["atomic_number"] == ref["atomic_number"]
        assert got["shell"] == ref["shell"]
        assert abs(got["emiss"] - ref["emiss"]) < 1e-15
        assert abs(got["slater"] - ref["slater"]) < 1e-14
        assert abs(got["xv"] - ref["xv"]) < 1e-15

    payload = {
        "schema": "generativeqc.gcp-profiles",
        "schema_version": 1,
        "upstream": {
            "source": "dftd3/simple-dftd3",
            "revision": EXPECTED_REVISION,
            "license": "LGPL-3.0-or-later",
            "files": EXPECTED_SHA256,
        },
        "vdw_pair_radii_angstrom": vdw_pair_radii,
        "profiles": profiles_out,
    }
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    data_sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(
        f"Wrote {_display_path(args.output)} ({len(profiles_out)} profiles, sha256={data_sha})"
    )


if __name__ == "__main__":
    main()
