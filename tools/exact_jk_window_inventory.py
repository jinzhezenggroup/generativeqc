"""Qualify exact J/K host inventories against a compatible pre-E2 commit."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "src/dft/cuda_wb97mv_nuclear_jk.cu"
NATIVE_TESTS = ROOT / "tests/native"


def baseline_planner(source: str) -> str:
    # Compile the production host region and bind packing verbatim. The one
    # intervening CUDA-only helper requires the actual device compiler.
    begin = source.index("namespace generativeqc::dft {")
    end = source.index("bool disjoint(", begin)
    host = source[begin:end]
    first = host.index("// This is a sticky failure flag")
    last = host.index("// A closure key", first)
    host = host[:first] + host[last:]
    bind = source[
        source.index("void stage_schedule(") : source.index(
            "cudaError_t upload_schedule("
        )
    ]
    host = host.replace(
        "namespace generativeqc::dft {", "namespace generativeqc::dft::baseline {"
    )
    # The original CUDA host build assumes the Linux LP64 typedef. macOS
    # spells uint64_t differently from size_t, with the same width.
    host = host.replace("bool add(std::size_t& value,", "bool add(auto& value,")
    return host + bind + "}\n}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        required=True,
        metavar="COMMIT",
        help="pre-E2 Git commit to compare",
    )
    parser.add_argument("--benchmark", type=int, metavar="REPEATS")
    parser.add_argument(
        "--horm-shape",
        choices=("946", "24151"),
        help="use the HORM basis shell widths and primitive counts without geometry",
    )
    args = parser.parse_args()
    if args.benchmark is not None and args.benchmark < 1:
        parser.error("--benchmark requires a positive repeat count")
    revision = subprocess.run(
        [
            "git",
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{args.baseline}^{{commit}}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if revision.returncode:
        parser.error(f"invalid baseline commit {args.baseline!r}")
    cache_names = (
        (os.environ["CCACHE"],) if "CCACHE" in os.environ else ("sccache", "ccache")
    )
    cache = next(
        (
            path
            for name in cache_names
            if (path := shutil.which(name))
            and subprocess.run([path, "--version"], check=False).returncode == 0
        ),
        None,
    )
    if cache is None:
        parser.error("a working sccache or ccache is required (or set CCACHE)")
    with tempfile.TemporaryDirectory(prefix="exact-jk-host-") as directory:
        temp = Path(directory)
        baseline = subprocess.check_output(
            ["git", "show", f"{revision.stdout.strip()}:{SOURCE}"], cwd=ROOT, text=True
        )
        (temp / "baseline.hpp").write_text(baseline_planner(baseline))
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/generate_wb97mv_nuclear_jk.py"),
                "--output",
                str(temp / "response/wb97mv_nuclear_jk.cuh"),
            ],
            cwd=ROOT,
            check=True,
        )
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        flags = [
            "-std=c++20",
            "-O3",
            f"-I{temp}",
            f"-I{NATIVE_TESTS}",
            f"-I{NATIVE_TESTS / 'fixtures/exact_jk_window'}",
            f"-I{ROOT / 'src'}",
        ]
        sources = (
            Path(__file__).with_suffix(".cpp"),
            ROOT / "src/dft/hessian_aot.cpp",
        )
        objects = []
        for source in sources:
            obj = temp / f"{source.stem}.o"
            subprocess.run(
                [cache, *compiler, *flags, "-c", str(source), "-o", str(obj)],
                cwd=ROOT,
                check=True,
            )
            objects.append(obj)
        executable = temp / "inventory"
        subprocess.run(
            [*compiler, *map(str, objects), "-o", str(executable)],
            cwd=ROOT,
            check=True,
        )
        if args.benchmark:
            topology = [args.horm_shape] if args.horm_shape else []
            arms = ("baseline", "candidate", "streamed")
            for repeat in range(args.benchmark):
                for arm in arms if repeat % 2 == 0 else reversed(arms):
                    subprocess.run([str(executable), arm, *topology], check=True)
        elif args.horm_shape:
            subprocess.run([str(executable), "verify", args.horm_shape], check=True)
        else:
            subprocess.run([str(executable)], check=True)
            subprocess.run([str(executable), "missing-closure"], check=True)


if __name__ == "__main__":
    main()
