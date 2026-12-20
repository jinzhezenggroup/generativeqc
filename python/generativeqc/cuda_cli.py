"""Command-line interface for managing GenerativeQC CUDA native backends.

Registered as the ``generativeqc-cuda`` console script so users who install
``pip install "generativeqc[cuda]"`` from PyPI can inspect detected GPUs,
pre-download a verified single-architecture CUDA backend for offline or cluster
nodes, or clear cached backends.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .cuda_backend import (
    DEFAULT_BACKEND_VARIANT,
    HESSIAN_SLIM_BACKEND_VARIANT,
    SUPPORTED_BACKEND_ARCHES,
    SUPPORTED_BACKEND_VARIANTS,
    CudaBackendStatus,
    backend_status,
    clear_cuda_backend_cache,
    install_cuda_backend,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generativeqc-cuda",
        description=(
            "Inspect host NVIDIA GPUs and manage verified single-architecture "
            "CUDA native backends for GenerativeQC."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status",
        help="Show detected GPUs, NVIDIA runtime providers, and active CUDA backend.",
    )
    status_parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="Visible CUDA device ordinal to evaluate (default: 0).",
    )
    status_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON status.",
    )

    install_parser = subparsers.add_parser(
        "install",
        help="Download, SHA-256 verify, and cache a single-architecture CUDA backend.",
    )
    install_parser.add_argument(
        "--arch",
        default="auto",
        help=(
            "Target CUDA SM architecture: 'auto' (detect host GPU) or one of "
            + ", ".join(SUPPORTED_BACKEND_ARCHES)
            + "."
        ),
    )
    install_parser.add_argument(
        "--variant",
        choices=SUPPORTED_BACKEND_VARIANTS,
        default=None,
        help=(
            "CUDA backend flavor: 'standard' (default, energy/forces) or "
            "'hessian-slim' (opt-in slim max-angular=2 CUDA Hessian AOT)."
        ),
    )
    install_parser.add_argument(
        "--hessian",
        action="store_true",
        help="Shorthand for --variant hessian-slim (opt-in slim CUDA Hessian AOT backend).",
    )
    install_parser.add_argument(
        "--version",
        default=None,
        help="GenerativeQC X.Y.Z release version (default: installed package version).",
    )
    install_parser.add_argument(
        "--mirror",
        default=None,
        help=(
            "Optional mirror override (github, ghfast, gh-proxy, or custom base URL). "
            "By default the fastest reachable mirror is selected automatically."
        ),
    )
    install_parser.add_argument(
        "--manifest",
        default=None,
        help="Local path or HTTP(S) URL to cuda-backends-manifest.json.",
    )
    install_parser.add_argument(
        "--url",
        default=None,
        help="Direct HTTP(S) URL or local path to a packaged CUDA backend archive.",
    )
    install_parser.add_argument(
        "--sha256",
        default=None,
        help="Expected SHA-256 hex digest when installing directly via --url.",
    )
    install_parser.add_argument(
        "--dir",
        dest="cache_dir",
        default=None,
        help="Override destination cache root directory.",
    )
    install_parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="Visible CUDA device ordinal when --arch=auto (default: 0).",
    )
    install_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite an existing cached backend.",
    )
    install_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary after installation.",
    )

    clear_parser = subparsers.add_parser(
        "clear-cache",
        help="Remove cached single-architecture CUDA backends.",
    )
    clear_parser.add_argument(
        "--version",
        default=None,
        help="Only clear cached backends for a specific X.Y.Z version.",
    )
    clear_parser.add_argument(
        "--dir",
        dest="cache_dir",
        default=None,
        help="Override cache root directory.",
    )
    clear_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    return parser


def _format_status(status: CudaBackendStatus) -> str:
    lines = [
        f"GenerativeQC version : {status.package_version}",
        (
            f"Bundled native lib   : {status.bundled_library or '(none)'} "
            f"(cuda={status.bundled_has_cuda})"
        ),
        (
            f"CUDA backend cache   : {status.cache_root} "
            f"(auto_fetch={status.auto_fetch_enabled})"
        ),
    ]
    providers = status.cuda_runtime_providers
    loaded = [name for name, ok in providers.items() if ok]
    missing = [name for name, ok in providers.items() if not ok]
    lines.append(
        f"NVIDIA providers     : {len(loaded)}/{len(providers)} loaded"
        + (f" (missing: {', '.join(missing)})" if missing else "")
    )
    if status.detected_devices:
        for dev in status.detected_devices:
            mem_gib = dev.total_memory_bytes / (1024**3)
            mem_label = f", {mem_gib:.1f} GiB" if mem_gib > 0 else ""
            lines.append(
                f"Detected GPU [{dev.device_id}]     : {dev.name} "
                f"({dev.arch}{mem_label})"
            )
    else:
        lines.append("Detected GPUs        : none visible")
    lines.append(
        f"Recommended backend  : {status.recommended_arch or '(unsupported/none)'}"
    )
    if status.requested_variant is not None:
        lines.append(f"Requested variant    : {status.requested_variant}")
    active = status.active_backend
    if active is not None:
        if active.has_hessian_aot:
            profile_suffix = (
                f"/{active.hessian_aot_profile}" if active.hessian_aot_profile else ""
            )
            hessian_label = f"v{active.hessian_aot_version}{profile_suffix}"
        else:
            hessian_label = "unavailable"
        lines.append(
            f"Active CUDA backend  : {active.library_path} "
            f"(origin={active.origin}, arch={active.arch}, "
            f"variant={active.variant}, hessian_aot={hessian_label})"
        )
    else:
        lines.append("Active CUDA backend  : not installed")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``generativeqc-cuda`` command-line tool."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "status":
            status = backend_status(device_id=args.device_id)
            if args.as_json:
                print(json.dumps(status.to_dict(), indent=2, sort_keys=True))
            else:
                print(_format_status(status))
            return 0

        if args.command == "install":
            if args.hessian and args.variant == DEFAULT_BACKEND_VARIANT:
                msg = "--hessian cannot be combined with --variant standard"
                raise ValueError(msg)
            selected_variant = (
                HESSIAN_SLIM_BACKEND_VARIANT
                if args.hessian
                else (args.variant or DEFAULT_BACKEND_VARIANT)
            )
            installed = install_cuda_backend(
                arch=args.arch,
                version=args.version,
                variant=selected_variant,
                manifest=args.manifest,
                url=args.url,
                sha256=args.sha256,
                mirror=args.mirror,
                cache_root=None if args.cache_dir is None else Path(args.cache_dir),
                force=args.force,
                device_id=args.device_id,
            )
            if args.as_json:
                print(json.dumps(installed.to_dict(), indent=2, sort_keys=True))
            else:
                print(
                    f"Installed verified CUDA backend ({installed.arch}, "
                    f"variant={installed.variant}, v{installed.version}) "
                    f"at {installed.root}"
                )
            return 0

        if args.command == "clear-cache":
            removed = clear_cuda_backend_cache(
                version=args.version,
                cache_root=None if args.cache_dir is None else Path(args.cache_dir),
            )
            if args.as_json:
                print(
                    json.dumps(
                        {"removed": [str(path) for path in removed]},
                        indent=2,
                        sort_keys=True,
                    )
                )
            elif removed:
                print("Removed cached CUDA backend directories:")
                for path in removed:
                    print(f"  - {path}")
            else:
                print("CUDA backend cache is already empty.")
            return 0
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"generativeqc-cuda error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
