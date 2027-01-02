"""Compiler package ownership, bootstrap and canonical import regressions."""

import os
import subprocess
import sys
import typing
from pathlib import Path

import pytest
from generativeqc_compiler.common.structure import (
    audit_external_compiler_public_api,
    audit_structure,
)

ROOT = Path(__file__).resolve().parents[2]


def test_grid_native_generator_matches_jit_policy(tmp_path: typing.Any) -> None:
    """Native and JIT builds must compile exactly one scientific grid policy."""
    from generativeqc_compiler.dft.ao_cuda import (
        emit_grid_source,
        emit_native_xc_contraction_kernels,
    )

    output = tmp_path / "grid.cu"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/generate_grid_kernels.py"),
            "--output",
            str(output),
        ],
        check=True,
        cwd=tmp_path,
    )
    native = emit_grid_source(native_ks=True)[0]
    assert output.read_text() == native
    # Resident KS adds only a consumer of the shared AO/ingredient policy.
    # Keep the independently compiled JIT owner's ABI free of that extension.
    source, _, headers = emit_grid_source()
    native_contractions = emit_native_xc_contraction_kernels()
    assert native == source + native_contractions + '#include "cuda_xc_kernels.cuh"\n'
    assert (
        "template <bool Mixed>\n__global__ void density_product" in native_contractions
    )
    assert "__double2float_rn" in native_contractions
    assert "__fmul_rn" in native_contractions
    assert "__dadd_rn" in native_contractions
    assert (
        "template <bool Mixed, class Arithmetic = double>\n"
        "__global__ void tiled_density_product" in native
    )
    assert "tiled_density_product<Mixed, Arithmetic>" in native
    assert "density_product<Mixed>" in native
    assert "launch_density_product<true,false>" in native
    assert "launch_density_product<true,true>" in native
    runtime = source.index('#include "cuda_grid.cu"')
    for scientific in (
        "__global__ void ao_kernel",
        "__global__ void ao_kernel_fp32",
        "__global__ void feature_kernel",
        "__device__ GridXcPoint evaluate_xc_point",
        "__global__ void xc_points_kernel",
        "__global__ void xc_local_potential_kernel",
    ):
        assert scientific in source
        assert source.index(scientific) < runtime
    for scientific in (
        "__global__ void density_product",
        "__global__ void density_features",
        "struct DevicePointValue",
        "__device__ inline DevicePointValue response_point",
        "__device__ inline DevicePointValue evaluate_semilocal_point",
        "__global__ void evaluate_points",
        "__global__ void assemble_potential",
        "__global__ void accumulate_totals",
    ):
        assert scientific in native_contractions
        assert scientific not in source
    native_template = (ROOT / "src/dft/cuda_grid.cu").read_text()
    assert "__global__ void ao_kernel" not in native_template
    assert "__device__ GridXcPoint evaluate_xc_point" not in native_template
    resident_template = (ROOT / "src/dft/cuda_xc_kernels.cuh").read_text()
    for retired in (
        "__global__ void density_product",
        "__global__ void density_features",
        "struct DevicePointValue",
        "__device__ inline DevicePointValue response_point",
        "__device__ inline DevicePointValue evaluate_semilocal_point",
        "__global__ void evaluate_points",
        "__global__ void assemble_potential",
        "__global__ void accumulate_totals",
    ):
        assert retired not in resident_template
    assert headers[-1] == ROOT / "include/generativeqc/generativeqc.h"


def test_dependency_directions() -> None:
    assert audit_structure()["errors"] == []


@pytest.mark.parametrize(
    "target,allowed", (("expr", True), ("weighted_eri", False), ("cuda", False))
)
def test_stationary_grid_ad_may_only_consume_neutral_integral_algebra(
    tmp_path: typing.Any,
    target: str,
    allowed: bool,
) -> None:
    method = tmp_path / "method"
    method.mkdir()
    (method / "stationary_grid_second.py").write_text(
        f"import generativeqc_compiler.integral.{target}\n"
    )
    assert (not audit_structure(tmp_path)["errors"]) == allowed


@pytest.mark.parametrize("owner", ("xc", "dft"))
def test_method_composition_is_above_xc_and_dft(
    tmp_path: typing.Any,
    owner: str,
) -> None:
    method = tmp_path / "method"
    method.mkdir()
    (method / "ok.py").write_text(
        "from generativeqc_compiler.xc.spec import FunctionalSpec\n"
    )
    (method / "geometry_ok.py").write_text(
        "from generativeqc_compiler.geometry.ir import GeometryIR\n"
    )
    assert audit_structure(tmp_path)["errors"] == []

    lower = tmp_path / owner
    lower.mkdir()
    (lower / "bad.py").write_text("import generativeqc_compiler.method\n")
    errors = audit_structure(tmp_path)["errors"]
    assert any(f"forbidden {owner} -> method import" in error for error in errors)


@pytest.mark.parametrize(
    "module,target,allowed",
    [
        ("ao_cuda", "expr", True),
        ("ao_cuda", "cuda", True),
        ("ao_cuda", "df_cuda", False),
        ("feature_policy", "expr", True),
        ("feature_policy", "cuda", True),
        ("feature_policy", "scalar_c", True),
        ("feature_policy", "df_cuda", False),
        ("spatial", "expr", False),
    ],
)
def test_ao_lowering_scalar_dependency_is_narrow(
    tmp_path: typing.Any, module: typing.Any, target: typing.Any, allowed: typing.Any
) -> None:
    dft = tmp_path / "dft"
    dft.mkdir()
    (dft / (module + ".py")).write_text(
        f"import generativeqc_compiler.integral.{target}\n"
    )
    assert (not audit_structure(tmp_path)["errors"]) == allowed


def test_installed_package_does_not_consume_neighbor_checkout(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    """A wheel placed under another checkout must use its own bundled inputs."""
    from generativeqc_compiler.common import paths

    (tmp_path / "CMakeLists.txt").touch()
    foreign = tmp_path / "src/tensor/cuda_runtime.cuh"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("different checkout")
    package = tmp_path / "site/generativeqc_compiler"
    bundled = package / "assets/src/tensor/cuda_runtime.cuh"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("installed template")
    monkeypatch.setattr(paths, "PACKAGE", package)
    with pytest.raises(ValueError, match="source checkout"):
        paths.source_root()
    assert paths.asset_path("src/tensor/cuda_runtime.cuh") == bundled


@pytest.mark.parametrize(
    "code",
    [
        "from ..tensor import Program",
        "import benchmarks.aot_shell_batch_gate",
        "from generativeqc import Calculator",
        "def run():\n    import tools.generate_shell_kernels",
    ],
)
def test_generic_code_rejects_upward_dependencies(
    tmp_path: typing.Any, code: typing.Any
) -> None:
    common = tmp_path / "common"
    common.mkdir()
    (common / "bad.py").write_text(code + "\n")
    assert audit_structure(tmp_path)["errors"]


def test_all_compiler_imports_are_independent_of_runtime_and_references() -> None:
    code = f"""
import importlib, importlib.abc, pkgutil, sys
sys.path.insert(0, {str(ROOT / "python")!r})
class RejectRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'generativeqc', 'tools', 'benchmarks', 'pyscf', 'torch', 'cupy'}}:
            raise AssertionError('compiler imported ' + fullname)
sys.meta_path.insert(0, RejectRuntime())
import generativeqc_compiler
for item in pkgutil.walk_packages(generativeqc_compiler.__path__, generativeqc_compiler.__name__ + '.'):
    importlib.import_module(item.name)
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        cwd="/",
        capture_output=True,
        text=True,
    )


def test_checkout_generator_needs_no_installation_or_runtime(
    tmp_path: typing.Any,
) -> None:
    # Bootstrap the checkout with the existing NumPy dependency, without a
    # native library, editable installation or inherited PYTHONPATH.
    output = tmp_path / "weighted.cuh"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "tools/generate_weighted_eri_kernels.py"),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.stat().st_size > 0


def test_method_custom_derivatives_may_emit_tensor_graphs_but_not_the_reverse(
    tmp_path: typing.Any,
) -> None:
    method = tmp_path / "method"
    method.mkdir()
    (method / "rule.py").write_text("from generative_compiler.tensor import Program\n")
    assert audit_structure(tmp_path)["errors"] == []
    tensor = tmp_path / "tensor"
    tensor.mkdir()
    (tensor / "bad.py").write_text("import generativeqc_compiler.method\n")
    assert any(
        "forbidden tensor -> method import" in e
        for e in audit_structure(tmp_path)["errors"]
    )


def test_rccsd_generator_imports_canonical_equations_without_tools_package() -> None:
    import ast

    source = (ROOT / "tools/generate_rccsd_native.py").read_text()
    imports = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert {
        "generativeqc_compiler.cc.doubles",
        "generativeqc_compiler.cc.gradient_equations",
        "generativeqc_compiler.cc.lambda_equations",
        "generativeqc_compiler.cc.triples_tiles",
        "generative_compiler.tensor.native_dynamic",
    } <= imports
    assert not any(name.startswith("tools.generativeqc_cc") for name in imports)
    assert 'types.ModuleType("tools.generativeqc_cc")' not in source


def test_generators_consume_canonical_dynamic_tensor_backend_not_rccsd_script() -> None:
    import ast

    for script in sorted((ROOT / "tools").glob("generate_*.py")):
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "tools.generate_rccsd_native"
            ):
                raise AssertionError(
                    f"{script.name} imports from tools.generate_rccsd_native; "
                    "use generative_compiler.tensor.native_dynamic or cc.native_support"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "tools.generate_rccsd_native":
                        raise AssertionError(
                            f"{script.name} imports tools.generate_rccsd_native directly"
                        )


def test_xc_source_metadata_import_is_independent_of_method_composition() -> None:
    code = f"""
import importlib.abc, sys
sys.path.insert(0, {str(ROOT / "python")!r})
class RejectMethod(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'generativeqc_compiler.method' or fullname.startswith('generativeqc_compiler.method.'):
            raise AssertionError('XC metadata imported method composition: ' + fullname)
sys.meta_path.insert(0, RejectMethod())
from generativeqc_compiler.xc import spec, _generated_libxc_methods
assert spec.LIBXC_METHODS is _generated_libxc_methods.LIBXC_METHODS
assert spec.SOURCE_NONLOCAL_COMPONENTS
assert all(isinstance(name, str) for name in spec.SOURCE_NONLOCAL_COMPONENTS)
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        cwd="/",
        capture_output=True,
        text=True,
    )


def test_external_compiler_public_api_boundary_is_clean() -> None:
    """Production python/ and tools/ must use only public generative_compiler APIs."""
    assert (
        audit_external_compiler_public_api(
            (ROOT / "python", ROOT / "tools"), base_dir=ROOT
        )
        == []
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from generative_compiler.common.cuda_runtime import _Metrics\n",
            "private generative_compiler symbol import",
        ),
        (
            "import generative_compiler.array_api._symbolic_int\n",
            "private generative_compiler module import",
        ),
        (
            "from generative_compiler.array_api._symbolic_int import DeferredIntGather\n",
            "private generative_compiler module import",
        ),
        (
            "from generative_compiler.tensor import ad_program\nad_program._rebuild_node(1, 2)\n",
            "private generative_compiler attribute access",
        ),
    ],
)
def test_external_compiler_public_api_gate_rejects_private_usage(
    tmp_path: Path, source: str, expected: str
) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text(source, encoding="utf-8")
    errors = audit_external_compiler_public_api((tmp_path,), base_dir=tmp_path)
    assert any(expected in err for err in errors), errors
