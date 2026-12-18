#!/usr/bin/env python3
"""Repair macOS (delocate) and Windows (delvewheel) GenerativeQC CPU wheels.

Uses the persistent reviewed ``scipy-openblas32`` provider environment prepared
before ``cibuildwheel`` so wheel repair can locate and bundle the OpenBLAS
runtime after PEP 517 removes its temporary build isolation directory.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def _resolve_provider_dir(project_dir: Path, provider_python: Path) -> Path:
    resolver = project_dir / "tools" / "xtb" / "resolve-openblas-wheel.py"
    manifest = project_dir / "tools" / "xtb" / "scipy_openblas32_manifest.json"
    output = subprocess.check_output(
        [str(provider_python), str(resolver), "--manifest", str(manifest)],
        text=True,
    )
    payload = json.loads(output)
    provider_path = Path(payload["provider_path"]).resolve()
    if not provider_path.is_file():
        msg = f"Resolved OpenBLAS provider does not exist: {provider_path}"
        raise FileNotFoundError(msg)
    return provider_path.parent


def _pe_imported_dlls(dll_bytes: bytes) -> list[str]:
    """Return DLL filenames imported by a PE binary without invoking Windows APIs."""
    import pefile

    pe = pefile.PE(data=dll_bytes, fast_load=True)
    try:
        pe.parse_data_directories(
            directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]]
        )
        imports = getattr(pe, "DIRECTORY_ENTRY_IMPORT", None) or []
        names: list[str] = []
        for entry in imports:
            raw = getattr(entry, "dll", b"")
            if raw:
                names.append(raw.decode("utf-8", errors="replace"))
        return names
    finally:
        pe.close()


def _record_entry(member: str, data: bytes) -> list[str]:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return [member, f"sha256={digest.decode('ascii')}", str(len(data))]


def _bundle_windows_ctypes_dlls(
    repaired_wheel: Path, search_dirs: list[Path]
) -> list[str]:
    """Bundle provider DLLs imported by ctypes-loaded generativeqc.dll.

    ``delvewheel repair`` only inspects CPython ``.pyd`` extension modules, so
    a pure-ctypes wheel carrying ``generativeqc/bin/generativeqc.dll`` skips
    bundling its direct OpenBLAS import DLL unless we inspect its PE import
    table and place matching provider DLLs alongside ``generativeqc.dll``.
    """
    available: dict[str, Path] = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.glob("*.dll")):
            available.setdefault(candidate.name.lower(), candidate)

    with zipfile.ZipFile(repaired_wheel, "r") as zf:
        names = set(zf.namelist())
        dll_member = "generativeqc/bin/generativeqc.dll"
        if dll_member not in names:
            msg = f"Expected {dll_member} in Windows wheel {repaired_wheel}"
            raise FileNotFoundError(msg)
        existing_bin = {
            Path(name).name.lower()
            for name in names
            if name.startswith("generativeqc/bin/") and name.lower().endswith(".dll")
        }
        queue: list[tuple[str, bytes]] = [(dll_member, zf.read(dll_member))]
        seen: set[str] = {Path(dll_member).name.lower()}
        to_add: dict[str, bytes] = {}
        while queue:
            owner, payload = queue.pop(0)
            imported = _pe_imported_dlls(payload)
            print(f"[repair-desktop-wheel] {owner} imports: {imported}")
            for dll_name in imported:
                key = dll_name.lower()
                if key in seen or key in existing_bin:
                    continue
                seen.add(key)
                provider_file = available.get(key)
                if provider_file is None:
                    continue
                data = provider_file.read_bytes()
                member = f"generativeqc/bin/{dll_name}"
                to_add[member] = data
                queue.append((member, data))

    if not to_add:
        return []

    tmp_wheel = repaired_wheel.with_suffix(".whl.tmp")
    with (
        zipfile.ZipFile(repaired_wheel, "r") as src,
        zipfile.ZipFile(tmp_wheel, "w", compression=zipfile.ZIP_DEFLATED) as dst,
    ):
        record_name = next(
            (n for n in src.namelist() if n.endswith(".dist-info/RECORD")), None
        )
        if record_name is None:
            msg = f"Missing .dist-info/RECORD in wheel {repaired_wheel}"
            raise RuntimeError(msg)
        for item in src.infolist():
            if item.filename == record_name:
                continue
            dst.writestr(item, src.read(item.filename))
        for member, data in sorted(to_add.items()):
            dst.writestr(member, data)
        old_record = src.read(record_name).decode("utf-8")
        rows = list(csv.reader(io.StringIO(old_record)))
        existing_rows = [row for row in rows if row and row[0] not in to_add]
        for member, data in sorted(to_add.items()):
            existing_rows.append(_record_entry(member, data))
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        for row in existing_rows:
            writer.writerow(row)
        dst.writestr(record_name, buf.getvalue().encode("utf-8"))
    tmp_wheel.replace(repaired_wheel)
    print(f"[repair-desktop-wheel] bundled Windows ctypes DLLs: {sorted(to_add)}")
    return sorted(to_add)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(
            "usage: repair-desktop-wheel.py <dest_dir> <wheel>",
            file=sys.stderr,
        )
        return 2
    dest_dir = Path(args[0]).resolve()
    wheel = Path(args[1]).resolve()
    project_dir = Path(__file__).resolve().parents[2]
    provider_python = Path(
        os.environ.get("GQC_OPENBLAS_PROVIDER_PYTHON", sys.executable)
    )
    provider_dir = _resolve_provider_dir(project_dir, provider_python)

    if sys.platform == "darwin":
        env = os.environ.copy()
        extra_paths = [str(provider_dir)]
        dylibs_dir = provider_dir.parent / ".dylibs"
        if dylibs_dir.is_dir():
            extra_paths.append(str(dylibs_dir))
        if existing := env.get("DYLD_FALLBACK_LIBRARY_PATH"):
            extra_paths.append(existing)
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(extra_paths)
        delocate_archs = os.environ.get("GQC_DELOCATE_ARCHS", "arm64")
        delocate_exe = provider_python.parent / "delocate-wheel"
        delocate_cmd = str(delocate_exe) if delocate_exe.is_file() else "delocate-wheel"
        subprocess.run(
            [
                delocate_cmd,
                "--require-archs",
                delocate_archs,
                # CMake pre-stages the private OpenBLAS support libs in
                # generativeqc/.dylibs; use a distinct delocate subdirectory
                # so delocate-wheel does not abort on the existing directory.
                "--lib-sdir",
                ".delocate-dylibs",
                "-w",
                str(dest_dir),
                "-v",
                str(wheel),
            ],
            env=env,
            check=True,
        )
        return 0

    if sys.platform == "win32":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "delvewheel",
                "repair",
                "--add-path",
                str(provider_dir),
                "-w",
                str(dest_dir),
                str(wheel),
            ],
            check=True,
        )
        repaired_wheel = dest_dir / wheel.name
        search_dirs = [provider_dir, provider_dir.parent / ".libs"]
        _bundle_windows_ctypes_dlls(repaired_wheel, search_dirs)
        return 0

    msg = (
        f"repair-desktop-wheel.py supports macOS and Windows only (got {sys.platform})"
    )
    raise RuntimeError(msg)


if __name__ == "__main__":
    raise SystemExit(main())
