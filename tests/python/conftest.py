"""Cached native probes and shared numerical-policy owners for Python tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import ctypes
    from collections.abc import Callable, Iterable, Sequence


def pytest_addoption(parser: pytest.Parser) -> None:
    """Select the historical suite explicitly in a checkout with the original inputs."""
    parser.addoption(
        "--archive-replay",
        action="store_true",
        help="Run only tests that replay retained benchmark records",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "archive_replay: requires the original benchmark results and their replay tools",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep independent tests in normal CI and report the separate replay population."""
    replay = config.getoption("--archive-replay")
    if (
        replay
        and not (
            Path(__file__).resolve().parents[2] / "benchmarks" / "results"
        ).is_dir()
    ):
        raise pytest.UsageError(
            "Archive replay requires the original benchmark results"
        )
    selected, deselected = [], []
    for item in items:
        historical = item.get_closest_marker("archive_replay") is not None
        (selected if historical == replay else deselected).append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


@pytest.fixture(scope="session")
def compiled_probe(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[str, Callable[[Path], Path]], Path]:
    """Publish one immutable probe image per local POSIX xdist run and variant.

    Each worker still loads the image and owns its own test state. The builder
    returns a successfully linked staging image; a failed build cannot publish
    it. Other platforms keep the ordinary private pytest temp directory.
    """

    def load_or_build(name: str, build: Callable[[Path], Path]) -> Path:
        if not hasattr(request.config, "workerinput") or os.name != "posix":
            return build(tmp_path_factory.mktemp(name))

        import fcntl

        directory = tmp_path_factory.getbasetemp().parent / f"shared-{name}"
        directory.mkdir(exist_ok=True)
        published = directory / "probe.so"
        with (directory / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not published.is_file():
                build(directory).replace(published)
        return published

    return load_or_build


@pytest.fixture(scope="session")
def cpu_hessian_jit_cache(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Share generated CPU kernels, not Hessian state, within one pytest run."""
    worker = getattr(request.config, "workerinput", None)
    base = tmp_path_factory.getbasetemp()
    if os.name == "posix" and worker and base.name == f"popen-{worker['workerid']}":
        # Local xdist workers have sibling temp roots. The compiler publishes
        # completed artifacts atomically and checks their content identities.
        cache = base.parent / "shared-cpu-hessian-jit"
        cache.mkdir(exist_ok=True)
        return cache
    return tmp_path_factory.mktemp("cpu-hessian-jit")


def cuda_force_limits_query(
    atoms: int, fitted: int, all_electron: int, output: Any, count: int
) -> int:
    """Model the shape-only ABI for Python tests that inject a fake library."""
    if atoms <= 0 or fitted not in (0, 1) or all_electron not in (0, 1) or count != 5:
        return 1
    direct_expanded = bool(all_electron and atoms >= 96)
    expanded = bool(all_electron and atoms >= (48 if fitted else 96))
    values = (
        (1 << 30) if expanded else (512 << 20),
        (512 << 20) if expanded else (256 << 20),
        1 << 30,
        512 << 20,
        int(direct_expanded),
    )
    for index, value in enumerate(values):
        output[index] = value
    return 0


@dataclass(frozen=True)
class NativeCxx:
    """Compile standalone native test probes through ccache, then link normally."""

    compiler: str
    cache: str
    base_dir: Path

    def _env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {**os.environ, "CCACHE_BASEDIR": str(self.base_dir)}
        if extra:
            env.update(extra)
        return env

    @staticmethod
    def _absolute_include_args(args: Sequence[str]) -> list[str]:
        """Keep include directories relative to the caller when changing cwd."""

        def absolute(directory: str) -> str:
            if directory == "-" or directory.startswith(("=", "$SYSROOT")):
                return directory
            return str(Path(directory).absolute())

        options = ("-I", "-isystem", "-iquote", "-idirafter")
        result = []
        directory_next = False
        for arg in args:
            if directory_next:
                result.append(absolute(arg))
                directory_next = False
            elif arg in options:
                result.append(arg)
                directory_next = True
            else:
                option = next((item for item in options if arg.startswith(item)), None)
                if option and len(arg) > len(option):
                    result.append(option + absolute(arg[len(option) :]))
                else:
                    result.append(arg)
        return result

    def compile_object(
        self,
        source: Path,
        output: Path,
        *,
        args: Sequence[str] = (),
        timeout: int = 120,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Compile one translation unit so ccache can cache it."""
        return subprocess.run(
            [
                self.cache,
                self.compiler,
                *self._absolute_include_args(args),
                "-c",
                str(source.absolute()),
                "-o",
                str(output.absolute()),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._env(env),
            # ccache rewrites paths relative to cwd, not to CCACHE_BASEDIR.
            # Both must be this worker's pytest temporary root for generated
            # probes to reuse objects across session and worker directories.
            cwd=self.base_dir,
        )

    def link(
        self,
        objects: Iterable[Path],
        output: Path,
        *,
        args: Sequence[str] = (),
        timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Link cached objects without routing the non-cacheable link through ccache."""
        return subprocess.run(
            [self.compiler, *map(str, objects), *args, "-o", str(output)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )

    def build_executable(
        self,
        sources: Sequence[Path],
        output: Path,
        *,
        compile_args: Sequence[str] = (),
        link_args: Sequence[str] = (),
        compile_timeout: int = 120,
        link_timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> Path:
        """Compile each source independently through ccache and link an executable."""
        objects = []
        for index, source in enumerate(sources):
            obj = output.parent / f".{output.name}.{index}.o"
            self.compile_object(
                source,
                obj,
                args=compile_args,
                timeout=compile_timeout,
                env=env,
            )
            objects.append(obj)
        self.link(objects, output, args=link_args, timeout=link_timeout, env=env)
        return output

    def build_shared(
        self,
        sources: Sequence[Path],
        output: Path,
        *,
        compile_args: Sequence[str] = (),
        link_args: Sequence[str] = (),
        compile_timeout: int = 120,
        link_timeout: int = 60,
        env: dict[str, str] | None = None,
        jobs: int = 1,
    ) -> Path:
        """Compile cached PIC objects with bounded parallelism, then link in order."""

        def compile_one(item: tuple[int, Path]) -> Path:
            index, source = item
            obj = output.parent / f".{output.name}.{index}.o"
            self.compile_object(
                source,
                obj,
                args=(*compile_args, "-fPIC"),
                timeout=compile_timeout,
                env=env,
            )
            return obj

        if jobs > 1:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                objects = list(pool.map(compile_one, enumerate(sources)))
        else:
            objects = list(map(compile_one, enumerate(sources)))
        self.link(
            objects,
            output,
            args=("-shared", *link_args),
            timeout=link_timeout,
            env=env,
        )
        return output


def _native_cxx(
    tmp_path_factory: pytest.TempPathFactory, *, required: bool
) -> NativeCxx:
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    cache = shutil.which(os.environ.get("CCACHE", "ccache"))
    if compiler is None or cache is None:
        message = "native probe requires a host C++ compiler and ccache"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    # which() may retain a relative spelling. Preserve the executable basename
    # (e.g. clang++), but make it independent of the probe compilation cwd.
    compiler = os.path.abspath(compiler)
    cache = os.path.abspath(cache)
    subprocess.run([cache, "--version"], check=True, capture_output=True, text=True)
    return NativeCxx(compiler, cache, tmp_path_factory.getbasetemp())


@pytest.fixture(scope="session")
def generated_classical_headers(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Materialize production scalar headers for probes built outside CMake."""
    root = Path(__file__).resolve().parents[2]
    directory = tmp_path_factory.mktemp("generated-classical-headers")
    for name, generator_cmd in (
        ("nuclear_repulsion", [str(root / "tools" / "generate_nuclear_repulsion.py")]),
        (
            "dispersion_scalar",
            [str(root / "tools" / "codegen.py"), "dispersion_scalar"],
        ),
        ("gcp_scalar", [str(root / "tools" / "codegen.py"), "gcp_scalar"]),
    ):
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                *generator_cmd,
                "--output",
                str(directory / f"generated_{name}.hpp"),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    return directory


@pytest.fixture(scope="session")
def native_cxx(tmp_path_factory: pytest.TempPathFactory) -> NativeCxx:
    """Provide a cached host compiler for probes with optional prerequisites."""
    return _native_cxx(tmp_path_factory, required=False)


@pytest.fixture(scope="session")
def required_native_cxx(tmp_path_factory: pytest.TempPathFactory) -> NativeCxx:
    """Fail mandatory native gates when compiler/cache prerequisites are absent."""
    return _native_cxx(tmp_path_factory, required=True)


@pytest.fixture(scope="module")
def policy_library() -> ctypes.CDLL:
    """Borrow actual host policy queries without executing molecular work.

    Molecular doubles are shared across test modules, so their native owner
    must remain visible when a consumer is collected or sharded independently.
    """
    from generativeqc import _native

    return _native.load_library(device="cpu", device_id=0)
