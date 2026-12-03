"""Built-in AOT-first execution and installed-wheel toolchain isolation contracts.

Ordinary built-in CPU and CUDA endpoints must execute in a fresh process with an
empty writable JIT/artifact cache and no local C++/CUDA compiler, PTXAS, toolkit
headers, or compiler-cache launcher. Explicit JIT requests and corrupt or missing
packaged AOT artifacts must fail closed without degrading subsequent built-ins.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

_SITECUSTOMIZE_GUARD = """
import os
import shutil
import subprocess
from pathlib import Path

_TOOLCHAIN_NAMES = frozenset(
    {
        "cc",
        "c++",
        "gcc",
        "g++",
        "clang",
        "clang++",
        "clang-cl",
        "cl",
        "cl.exe",
        "nvcc",
        "ptxas",
        "sccache",
        "ccache",
        "cmake",
        "ninja",
    }
)
_real_which = shutil.which


def _which_without_toolchain(command, *args, **kwargs):
    name = Path(os.fsdecode(command)).name.lower()
    if name in _TOOLCHAIN_NAMES:
        return None
    return _real_which(command, *args, **kwargs)


def _forbid_subprocess(*args, **kwargs):
    command = args[0] if args else kwargs.get("args")
    raise AssertionError(
        f"toolchain-free execution attempted to launch a subprocess: {command!r}"
    )


shutil.which = _which_without_toolchain
subprocess.Popen = _forbid_subprocess
""".lstrip()


def _toolchain_free_env(
    tmp_path: Path,
    *,
    include_source_tree: bool = True,
    extra_pythonpath: tuple[Path, ...] = (),
) -> tuple[dict[str, str], Path]:
    """Build an environment with blocked compilers and an empty writable cache."""
    guard_dir = tmp_path / "toolchain_guard"
    guard_dir.mkdir(parents=True, exist_ok=True)
    (guard_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_GUARD, encoding="utf-8")

    empty_cache = tmp_path / "empty_jit_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    empty_xdg = tmp_path / "empty_xdg_cache"
    empty_xdg.mkdir(parents=True, exist_ok=True)
    missing = tmp_path / "missing_toolchain"
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    for key in (
        "CUDA_PATH",
        "CUDA_HOME",
        "CUDAToolkit_ROOT",
        "GENERATIVEQC_NVCC",
        "CUDACXX",
        "NVCC_CCBIN",
        "GENERATIVEQC_COMPILER_CACHE",
        "GENERATIVEQC_JIT_SCCACHE_ROOT",
    ):
        env.pop(key, None)
    if not include_source_tree:
        env.pop("GENERATIVEQC_LIBRARY", None)

    pythonpath_entries: list[str] = [str(guard_dir)]
    pythonpath_entries.extend(str(p) for p in extra_pythonpath)
    if include_source_tree:
        pythonpath_entries.append(str(_ROOT / "python"))
        existing = os.environ.get("PYTHONPATH")
        if existing:
            pythonpath_entries.append(existing)

    env.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath_entries),
            "PATH": str(empty_bin),
            "CC": str(missing / "cc"),
            "CXX": str(missing / "c++"),
            "NVCC": str(missing / "nvcc"),
            "CUDACXX": str(missing / "nvcc"),
            "GENERATIVEQC_NVCC": str(missing / "nvcc"),
            "CMAKE_CUDA_COMPILER": str(missing / "nvcc"),
            "CUDA_PATH": str(missing / "cuda"),
            "CUDA_HOME": str(missing / "cuda"),
            "CUDAToolkit_ROOT": str(missing / "cuda"),
            "GENERATIVEQC_STATIONARY_CACHE": str(empty_cache),
            "GENERATIVEQC_TENSOR_CACHE": str(empty_cache / "tensor"),
            "XDG_CACHE_HOME": str(empty_xdg),
        }
    )
    return env, empty_cache


def _has_usable_cuda_device() -> bool:
    """Return whether the selected native library sees a live CUDA device."""
    try:
        from generativeqc import _native
        from generativeqc.profiles import probe_device

        library = _native.load_library(device="cuda")
        info = probe_device(library, 0)
        return bool(info and info.get("device"))
    except (OSError, RuntimeError, NotImplementedError, ValueError, AttributeError):
        return False


@pytest.mark.parametrize(
    "method,legacy_pruning,expected_energy",
    (
        ("rhf", None, -1.11671432506255),
        # Independent PySCF 2.14.0, exact native basis, Treutler level 3.
        ("pbe-rks", None, -1.1520643724196136),
        ("pbe-rks", "none", -1.1520643753396715),
        ("pbe-rks", "radial-v1", -1.1520643723572155),
    ),
)
def test_builtin_method_runs_without_toolchain_activation(
    tmp_path: Path, method: str, legacy_pruning: str | None, expected_energy: float
) -> None:
    """Default and legacy-grid built-ins need no compiler and retain oracle energies."""
    env, empty_cache = _toolchain_free_env(tmp_path)
    properties = ("energy", "forces") if method == "rhf" else ("energy",)
    code = f"""
from generativeqc import Calculator, GridPolicy, KsOptions

atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
options = KsOptions(grid=GridPolicy(pruning={legacy_pruning!r}).resolve("pbe-rks")) if {legacy_pruning!r} is not None else None
result = Calculator(method={method!r}, basis="sto-3g", device="cpu", ks_options=options).singlepoint(atoms, properties={properties!r})
assert result.converged
assert result.executed_backend == "cpu_reference"
assert abs(result.energy - ({expected_energy!r})) < 2.0e-9
if "forces" in {properties!r}:
    assert result.forces is not None
    assert len(result.forces) == 2
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert list(empty_cache.rglob("*")) == []


def test_builtin_cpu_endpoints_and_explicit_jit_refusal_without_toolchain(
    tmp_path: Path,
) -> None:
    """Ordinary CPU built-in E+F runs without compilers; explicit JIT fails closed."""
    env, empty_cache = _toolchain_free_env(tmp_path)
    code = """
import sys
import numpy as np
from generativeqc import Calculator
from generativeqc.extensions import tensor, xc

atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
for method in ("rhf", "pbe-rks", "pbe0-rks", "r2scan-rks"):
    res = Calculator(method=method, basis="sto-3g", device="cpu").singlepoint(
        atoms, properties=("energy", "forces")
    )
    assert res.converged, method
    assert res.executed_backend == "cpu_reference", method
    assert res.forces is not None and res.forces.shape == (2, 3), method
    assert np.all(np.isfinite(res.forces)), method

# Fitted CPU built-in E+F also executes without runtime compilation.
df_res = Calculator(
    method="pbe-rks",
    basis="sto-3g",
    auxiliary_basis="def2-svp",
    density_fitting="cpu",
    device="cpu",
).singlepoint(atoms, properties=("energy", "forces"))
assert df_res.converged
assert df_res.forces is not None and np.all(np.isfinite(df_res.forces))

for forbidden in (
    "generativeqc_compiler.common.cpp_adapter",
    "generativeqc_compiler.common.cuda_adapter",
    "generativeqc_compiler.common.compiler_cache",
):
    assert forbidden not in sys.modules, f"built-in execution imported {forbidden}"

# Toolchain-free capability inspection works without activating a compiler.
i = tensor.Index("i", tensor.IndexSpace("ao", "ao", 2))
spec = tensor.TensorSpec((i,), role="input")
a = tensor.input_tensor("a", spec)
b = tensor.input_tensor("b", spec)
prog = tensor.Program({"value": tensor.add(a, b)})
cap = tensor.compile_capabilities(prog, target="cpu")
assert cap["compilable"] is True
assert cap["toolchain_checked"] is False
assert cap["identity"] is not None

# Explicit JIT fails closed when no compiler/toolchain is present.
for target, extra in (("cpu", {}), ("cuda", {"cuda_arch": "sm_120"})):
    try:
        tensor.compile(prog, target=target, **extra)
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError, OSError):
        pass
    else:
        raise AssertionError(f"explicit {target} JIT unexpectedly succeeded without toolchain")

# Uncompiled user XC expression is refused fail-closed without invoking a compiler.
formula = xc.expression("rho_a**2 + rho_b**2", name="uncompiled-check")
try:
    Calculator(method=formula, basis="sto-3g", device="cpu")
except (TypeError, ValueError):
    pass
else:
    raise AssertionError("uncompiled UserExpression was not refused")

# Explicit JIT / custom-XC refusals must never degrade subsequent built-ins.
after = Calculator(method="pbe0-rks", basis="sto-3g", device="cpu").singlepoint(
    atoms, properties=("energy", "forces")
)
assert after.converged
assert after.forces is not None and np.all(np.isfinite(after.forces))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert list(empty_cache.rglob("*")) == []


def test_corrupt_or_missing_packaged_aot_fails_closed_without_degrading_builtins(
    tmp_path: Path,
) -> None:
    """Corrupt or missing packaged AOT artifacts fail closed without JIT fallback."""
    env, empty_cache = _toolchain_free_env(tmp_path)
    code = f"""
import hashlib
import json
from pathlib import Path
from generativeqc import Calculator
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.stationary_cuda import (
    STATIONARY_AOT_BUNDLE_SCHEMA,
    STATIONARY_AOT_LIBRARY_STEM,
    load_stationary_aot_artifact,
    stationary_aot_profile_contract_identity,
    stationary_aot_symbol_prefix,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)

plan = StationaryGradientPlan(
    resolve_method("PBE0", spin="unpolarized"),
    StationaryMeanField(SCF_POINT_MODEL),
)

# 1. Missing packaged artifact fails closed without probing compilers.
empty_pkg = Path({str(tmp_path / "missing_pkg")!r})
empty_pkg.mkdir(parents=True, exist_ok=True)
try:
    load_stationary_aot_artifact(
        empty_pkg,
        functional=1,
        spin="unpolarized",
        plan=plan,
        architecture="sm_120",
    )
except FileNotFoundError:
    pass
else:
    raise AssertionError("missing packaged AOT artifact did not fail closed")

# 2. Corrupt binary bytes fail SHA-256 verification closed without JIT fallback.
corrupt_pkg = Path({str(tmp_path / "corrupt_pkg")!r})
corrupt_pkg.mkdir(parents=True, exist_ok=True)
dso_path = corrupt_pkg / f"lib{{STATIONARY_AOT_LIBRARY_STEM}}.so"
dso_path.write_bytes(b"corrupted-binary-payload")
name = "pbe0_rks"
manifest = {{
    "schema": STATIONARY_AOT_BUNDLE_SCHEMA,
    "symbol_prefix": stationary_aot_symbol_prefix(name),
    "functional": 1,
    "spin": "unpolarized",
    "plan_identity": plan.identity,
    "partition_iterations": 3,
    "contract_identity": stationary_aot_profile_contract_identity("pbe0_rks", iterations=3),
    "compile_contract": {{"fp64": True, "fmad": False}},
    "architectures": ["sm_120"],
    "code_objects": [{{"architecture": "sm_120", "kind": "cubin"}}],
    "weight_programs": ["nuclear", "overlap", "kinetic", "electron_nuclear", "coulomb", "exact_exchange"],
    "binary_sha256": hashlib.sha256(b"expected-uncorrupted-bytes").hexdigest(),
}}
manifest_path = corrupt_pkg / f"generativeqc_stationary_{{name}}.json"
manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
try:
    load_stationary_aot_artifact(
        corrupt_pkg,
        functional=1,
        spin="unpolarized",
        plan=plan,
        architecture="sm_120",
    )
except ValueError as err:
    assert "mismatch" in str(err).lower() or "identity" in str(err).lower() or "hash" in str(err).lower() or "weight" in str(err).lower()
else:
    raise AssertionError("corrupt packaged AOT artifact did not fail closed")

# 3. Malformed manifest JSON fails closed.
manifest_path.write_text("{{not-valid-json", encoding="utf-8")
try:
    load_stationary_aot_artifact(
        corrupt_pkg,
        functional=1,
        spin="unpolarized",
        plan=plan,
        architecture="sm_120",
    )
except ValueError:
    pass
else:
    raise AssertionError("malformed AOT manifest did not fail closed")

# 4. Subsequent built-in calculation stays completely unaffected.
atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
res = Calculator(method="pbe0-rks", basis="sto-3g", device="cpu").singlepoint(
    atoms, properties=("energy", "forces")
)
assert res.converged and res.forces is not None
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert list(empty_cache.rglob("*")) == []


def test_builtin_cuda_endpoints_without_toolchain_activation(tmp_path: Path) -> None:
    """Admitted built-in CUDA E+F runs without NVCC/host compilers or JIT cache writes."""
    if not _has_usable_cuda_device():
        pytest.skip("usable CUDA device unavailable in this environment")
    env, empty_cache = _toolchain_free_env(tmp_path)
    code = """
import sys
import numpy as np
from generativeqc import Calculator
from generativeqc.extensions import tensor

atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
for method in ("rhf", "pbe-rks", "pbe0-rks", "wb97m-v-rks"):
    res = Calculator(method=method, basis="sto-3g", device="cuda").singlepoint(
        atoms, properties=("energy", "forces")
    )
    assert res.converged, method
    assert res.executed_backend == "cuda", method
    assert res.forces is not None and res.forces.shape == (2, 3), method
    assert np.all(np.isfinite(res.forces)), method

for forbidden in (
    "generativeqc_compiler.common.cpp_adapter",
    "generativeqc_compiler.common.cuda_adapter",
    "generativeqc_compiler.common.compiler_cache",
):
    assert forbidden not in sys.modules, f"CUDA built-in imported {forbidden}"

# Explicit CUDA JIT fails closed without NVCC and leaves built-ins intact.
i = tensor.Index("i", tensor.IndexSpace("ao", "ao", 2))
spec = tensor.TensorSpec((i,), role="input")
a = tensor.input_tensor("a", spec)
b = tensor.input_tensor("b", spec)
prog = tensor.Program({"value": tensor.add(a, b)})
try:
    tensor.compile(prog, target="cuda", cuda_arch="sm_120")
except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError, OSError):
    pass
else:
    raise AssertionError("explicit CUDA JIT unexpectedly succeeded without NVCC")

after = Calculator(method="pbe-rks", basis="sto-3g", device="cuda").singlepoint(
    atoms, properties=("energy", "forces")
)
assert after.converged and after.executed_backend == "cuda"
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert list(empty_cache.rglob("*")) == []


def test_installed_wheel_builtin_aot_no_toolchain_and_fail_closed(
    tmp_path: Path,
) -> None:
    """Verify an actual installed wheel in an isolated venv without compilers or checkout.

    Set ``GENERATIVEQC_TEST_WHEEL=/path/to/generativeqc-*.whl`` to run this
    installed-wheel acceptance gate on CPU (and CUDA when a GPU is visible).
    """
    wheel_spec = os.environ.get("GENERATIVEQC_TEST_WHEEL", "").strip()
    if not wheel_spec:
        pytest.skip(
            "set GENERATIVEQC_TEST_WHEEL to a built .whl to run installed-wheel acceptance"
        )
    wheel_path = Path(wheel_spec).resolve()
    assert wheel_path.is_file(), f"wheel not found: {wheel_path}"

    venv_dir = tmp_path / "installed_venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    venv_python = venv_dir / "bin" / "python"
    subprocess.run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--force-reinstall",
            str(wheel_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )

    # Confirm the native wheel CLI executes cleanly with no compilers on PATH.
    env, empty_cache = _toolchain_free_env(tmp_path, include_source_tree=False)
    cli_path = venv_dir / "bin" / "generativeqc"
    assert cli_path.is_file(), "installed wheel missing native generativeqc CLI"
    cli_res = subprocess.run(
        [str(cli_path), "--version"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert cli_res.returncode == 0, cli_res.stderr

    expect_cuda = _has_usable_cuda_device()
    code = f"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import generativeqc
from generativeqc import Calculator, _native

venv_root = Path({str(venv_dir.resolve())!r})
pkg_file = Path(generativeqc.__file__).resolve()
assert pkg_file.is_relative_to(venv_root), f"imported outside installed wheel: {{pkg_file}}"

cpu_lib = Path(str(_native.load_library(device="cpu")._name)).resolve()
assert cpu_lib.is_relative_to(venv_root), f"native library loaded outside wheel: {{cpu_lib}}"

atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
for method in ("rhf", "pbe-rks", "pbe0-rks", "r2scan-rks"):
    res = Calculator(method=method, basis="sto-3g", device="cpu").singlepoint(
        atoms, properties=("energy", "forces")
    )
    assert res.converged and res.executed_backend == "cpu_reference", method
    assert res.forces is not None and np.all(np.isfinite(res.forces)), method

if {expect_cuda!r}:
    for method in ("rhf", "pbe-rks", "pbe0-rks", "wb97m-v-rks"):
        res = Calculator(method=method, basis="sto-3g", device="cuda").singlepoint(
            atoms, properties=("energy", "forces")
        )
        assert res.converged and res.executed_backend == "cuda", method
        assert res.forces is not None and np.all(np.isfinite(res.forces)), method

for forbidden in (
    "generativeqc_compiler.common.cpp_adapter",
    "generativeqc_compiler.common.cuda_adapter",
    "generativeqc_compiler.common.compiler_cache",
):
    assert forbidden not in sys.modules, f"installed wheel imported {{forbidden}}"

# Explicit JIT fails closed without toolchain.
from generativeqc.extensions import tensor

i = tensor.Index("i", tensor.IndexSpace("ao", "ao", 2))
spec = tensor.TensorSpec((i,), role="input")
a = tensor.input_tensor("a", spec)
b = tensor.input_tensor("b", spec)
prog = tensor.Program({{"value": tensor.add(a, b)}})
for target, extra in (("cpu", {{}}), ("cuda", {{"cuda_arch": "sm_120"}})):
    try:
        tensor.compile(prog, target=target, **extra)
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError, OSError):
        pass
    else:
        raise AssertionError(f"installed wheel {{target}} JIT succeeded without toolchain")

# Corrupt packaged AOT manifest/binary fails closed without falling back to JIT.
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.stationary_cuda import (
    STATIONARY_AOT_LIBRARY_STEM,
    load_stationary_aot_artifact,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
corrupt_dir = Path({str(tmp_path / "wheel_corrupt_aot")!r})
corrupt_dir.mkdir(parents=True, exist_ok=True)
(corrupt_dir / f"lib{{STATIONARY_AOT_LIBRARY_STEM}}.so").write_bytes(b"bad-bytes")
(corrupt_dir / "generativeqc_stationary_pbe0_rks.json").write_text(
    json.dumps({{"binary_sha256": hashlib.sha256(b"other").hexdigest()}}),
    encoding="utf-8",
)
plan = StationaryGradientPlan(
    resolve_method("PBE0", spin="unpolarized"),
    StationaryMeanField(SCF_POINT_MODEL),
)
try:
    load_stationary_aot_artifact(
        corrupt_dir, functional=1, spin="unpolarized", plan=plan, architecture="sm_120"
    )
except ValueError:
    pass
else:
    raise AssertionError("corrupt AOT package did not fail closed")

# Built-in remains unaffected after explicit JIT and corrupt-package refusals.
after = Calculator(method="pbe0-rks", basis="sto-3g", device="cpu").singlepoint(
    atoms, properties=("energy", "forces")
)
assert after.converged and after.forces is not None
"""
    run = subprocess.run(
        [str(venv_python), "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert run.returncode == 0, run.stderr
    assert list(empty_cache.rglob("*")) == []
