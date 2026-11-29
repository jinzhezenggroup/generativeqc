"""Emit stationary CUDA force wrappers or the qualified primitive inventory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.integral.first_derivative_native import (
    emit_first_derivative_cuda,
)
from generativeqc_compiler.integral.first_derivative_schedule import (
    CUDA_REQUESTS_PER_UNIT,
    cached_derivative_cuda_source,
    derivative_cuda_sources,
    derivative_requests,
)
from generativeqc_compiler.method.stationary_cuda import (
    AVAILABLE_STATIONARY_AOT_PROFILE_NAMES,
    QUALIFIED_SPD_AOT_SHARD_WIDTH,
    QUALIFIED_SPD_AOT_SHARDS,
    QUALIFIED_SPD_COMPONENTS,
    emit_stationary_aot_cuda,
    emit_stationary_bundled_wrapper_cuda,
    emit_stationary_component_aot_wrapper_cuda,
    emit_stationary_profile_aot_cuda,
    emit_stationary_profile_aot_wrapper_cuda,
    emit_stationary_profile_component_aot_wrapper_cuda,
    qualified_sp_requests,
)

from tools.generate_df_kernels import write_if_changed


def _component_aot_sources(source_cache: Path | None = None) -> tuple[str, ...]:
    if source_cache is None:
        sources = tuple(
            source for _, source in derivative_cuda_sources(QUALIFIED_SPD_COMPONENTS)
        )
    else:
        cached, _ = cached_derivative_cuda_source(
            derivative_requests(QUALIFIED_SPD_COMPONENTS),
            component_domain=QUALIFIED_SPD_COMPONENTS,
            cache=source_cache,
        )
        assert isinstance(cached, tuple)
        sources = cached
    if (
        CUDA_REQUESTS_PER_UNIT != QUALIFIED_SPD_AOT_SHARD_WIDTH
        or len(sources) != QUALIFIED_SPD_AOT_SHARDS
    ):
        raise RuntimeError("stationary s/p/d AOT shard contract drift")
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output source file, or destination directory with --all-shards",
    )
    parser.add_argument("--functional", type=int, choices=(0, 1, 2))
    parser.add_argument("--spin", choices=("unpolarized", "polarized"))
    parser.add_argument("--profile", choices=AVAILABLE_STATIONARY_AOT_PROFILE_NAMES)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--component-domain", choices=("sp", "spd"), default="sp")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument(
        "--source-cache",
        type=Path,
        help="Share verified target-independent split sources across build directories",
    )
    split = parser.add_mutually_exclusive_group()
    split.add_argument(
        "--primitive-only", action="store_true", help="Emit the shared s/p primitive TU"
    )
    split.add_argument(
        "--wrapper-only", action="store_true", help="Emit an s/p profile wrapper only"
    )
    split.add_argument(
        "--bundle-wrapper",
        action="store_true",
        help="Emit a namespaced package wrapper",
    )
    parser.add_argument(
        "--all-shards",
        action="store_true",
        help="Emit all shared s/p/d primitive shards in one generation pass",
    )
    args = parser.parse_args()
    if args.bundle_wrapper:
        if (
            args.profile is None
            or args.functional is not None
            or args.spin is not None
            or args.shard_index is not None
        ):
            parser.error("--bundle-wrapper requires exactly one --profile")
        source = emit_stationary_bundled_wrapper_cuda(
            args.profile,
            component=args.component_domain == "spd",
            iterations=args.iterations,
            source_cache=args.source_cache,
        )
        write_if_changed(args.output, source)
        return
    if args.source_cache is not None and not (
        args.primitive_only or args.wrapper_only or args.component_domain == "spd"
    ):
        parser.error(
            "--source-cache requires split primitives/wrappers or the spd domain"
        )

    if args.primitive_only or args.wrapper_only:
        if (
            args.component_domain != "sp"
            or args.all_shards
            or args.shard_index is not None
        ):
            parser.error("s/p split emission cannot be combined with component shards")
        if args.primitive_only:
            if (
                args.profile is not None
                or args.functional is not None
                or args.spin is not None
            ):
                parser.error(
                    "s/p primitives are shared across functionals/spins/profiles"
                )
            if args.source_cache is None:
                source = emit_first_derivative_cuda(qualified_sp_requests())
            else:
                source, _ = cached_derivative_cuda_source(
                    qualified_sp_requests(), cache=args.source_cache
                )
                assert isinstance(source, str)
        else:
            if (
                args.profile is None
                or args.functional is not None
                or args.spin is not None
            ):
                parser.error(
                    "--wrapper-only requires --profile without --functional/--spin"
                )
            source = emit_stationary_profile_aot_wrapper_cuda(
                args.profile, iterations=args.iterations, source_cache=args.source_cache
            )
        write_if_changed(args.output, source)
        return

    if args.all_shards:
        if (
            args.component_domain != "spd"
            or args.shard_index is not None
            or args.functional is not None
            or args.spin is not None
            or args.profile is not None
        ):
            parser.error(
                "--all-shards requires --component-domain spd without "
                "--shard-index, --functional, --spin, or --profile"
            )
        # CMake owns all outputs in one command so the full inventory is lowered
        # once, with the existing per-unit and aggregate source budgets intact.
        for shard_index, source in enumerate(_component_aot_sources(args.source_cache)):
            write_if_changed(
                args.output / f"generativeqc_stationary_spd_primitive_{shard_index}.cu",
                source,
            )
        return

    if args.component_domain == "sp":
        if args.shard_index is not None:
            parser.error("--shard-index requires --component-domain spd")
        if args.profile is None and (args.functional is None or args.spin is None):
            parser.error(
                "--profile or --functional/--spin is required for stationary wrappers"
            )
        if args.profile is not None and (
            args.functional is not None or args.spin is not None
        ):
            parser.error("--profile cannot be combined with --functional/--spin")
        primitive_source = emit_first_derivative_cuda(qualified_sp_requests())
        source = (
            emit_stationary_profile_aot_cuda(
                args.profile,
                primitive_source=primitive_source,
                iterations=args.iterations,
            )
            if args.profile is not None
            else emit_stationary_aot_cuda(
                args.functional,
                primitive_source=primitive_source,
                spin=args.spin,
                iterations=args.iterations,
            )
        )
    elif args.shard_index is not None:
        if (
            args.functional is not None
            or args.spin is not None
            or args.profile is not None
        ):
            parser.error(
                "component primitive shards are shared across functionals/spins/profiles"
            )
        if not 0 <= args.shard_index < QUALIFIED_SPD_AOT_SHARDS:
            parser.error(f"--shard-index must be in [0,{QUALIFIED_SPD_AOT_SHARDS - 1}]")
        sources = _component_aot_sources(args.source_cache)
        source = sources[args.shard_index]
    else:
        if args.profile is None and (args.functional is None or args.spin is None):
            parser.error(
                "--profile or --functional/--spin is required for stationary wrappers"
            )
        if args.profile is not None and (
            args.functional is not None or args.spin is not None
        ):
            parser.error("--profile cannot be combined with --functional/--spin")
        source = (
            emit_stationary_profile_component_aot_wrapper_cuda(
                args.profile, iterations=args.iterations, source_cache=args.source_cache
            )
            if args.profile is not None
            else emit_stationary_component_aot_wrapper_cuda(
                args.functional,
                spin=args.spin,
                iterations=args.iterations,
                source_cache=args.source_cache,
            )
        )

    write_if_changed(args.output, source)


if __name__ == "__main__":
    main()
