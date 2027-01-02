"""Lightweight source-level enforcement of compiler ownership directions."""

from __future__ import annotations

import ast
import importlib.util
import typing

if typing.TYPE_CHECKING:
    from pathlib import Path

from .paths import PACKAGE

# Generic backend services never reach into a scientific subsystem. TensorIR
# and IntegralIR stay independent; the bounded Array API frontend may depend on
# TensorIR but TensorIR never depends on that frontend. Periodic cell identity
# is shared across method stacks but only depends on common services. XC reuses
# scalar algebra and DFT ingredients. Method composition sits above XC/TensorIR;
# custom derivative rules emit tensor graphs and may compose geometry lowerings.
# DFT panel contractions lower through TensorIR; the tensor owner still depends
# only on common services and never imports DFT policy.
ALLOWED = {
    "common": {"common"},
    "integral": {"integral", "common"},
    "tensor": {"tensor", "common"},
    "cc": {"cc", "tensor", "common"},
    "mp2": {"mp2", "array_api", "tensor", "common"},
    "array_api": {"array_api", "tensor"},
    "geometry": {"geometry", "tensor", "common"},
    "periodic": {"periodic", "common"},
    "dft": {"dft", "tensor", "common"},
    "xc": {"xc", "integral", "dft", "common"},
    "method": {"method", "geometry", "xc", "dft", "tensor", "common"},
}

# These existing adapters consume the public molecular/native ABI only when
# invoked. Neither importing them nor generating mathematical source loads it.
RUNTIME_ADAPTERS = {
    "dft.ao": {"Calculator", "Primitive", "Shell", "_native"},
    "dft.grid": {"Atom"},
    "dft.fixtures": {"Primitive", "Shell"},
}

# Scalar algebra/emission still has its original IntegralIR package location.
# Scientific scalar clients reuse exactly these neutral facilities, as XC does;
# it must not acquire integral recurrence, SCF, or schedule dependencies.
SCALAR_CLIENTS = {
    "method.scalar_graph_ad": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_python",
    },
    "dft.ao_response_ad": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_python",
    },
    "dft.density_bilinear_ad": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_python",
    },
    "dft.grid": {
        "generativeqc_compiler.integral.quadrature",
        "generativeqc_compiler.integral.scalar_python",
    },
    "dft.treutler": {
        "generativeqc_compiler.integral.quadrature",
        "generativeqc_compiler.integral.scalar_python",
    },
    "dft.ao_axis": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_c",
        "generativeqc_compiler.integral.shell_spec",
    },
    "geometry.chg_dispersion": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_c",
    },
    "geometry.dispersion_scalar": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_c",
        "generativeqc_compiler.integral.scalar_python",
    },
    "geometry.d3_column": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.graph_composition",
    },
    "geometry.gcp_scalar": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_c",
    },
    "geometry.gfn2_pair": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_python",
    },
    "method.nuclear_repulsion": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_c",
    },
    "method.host_hessian_aot": {"generativeqc_compiler.integral.scalar_c"},
    "method.host_nuclear_integrals": {"generativeqc_compiler.integral.expr"},
    "method.nonlocal_pair_ad": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.scalar_ad",
    },
    "method.radial_kernel_ad": {"generativeqc_compiler.integral.expr"},
    "method.stationary_grid_second": {"generativeqc_compiler.integral.expr"},
    "method.wb97mv_grid_response": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.graph_composition",
    },
    "method.wb97mv_nuclear_grid": {"generativeqc_compiler.integral.expr"},
    "method.nuclear_integral_response": {"generativeqc_compiler.integral.expr"},
    "dft.xc_bilinear": {"generativeqc_compiler.integral.expr"},
    "dft.xc_contraction_cuda": {"generativeqc_compiler.integral.cuda"},
    "dft.ao_cuda": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.cuda",
    },
    "dft.feature_policy": {
        "generativeqc_compiler.integral.expr",
        "generativeqc_compiler.integral.cuda",
        "generativeqc_compiler.integral.scalar_c",
    },
}

_COMPILER_PREFIXES = ("generativeqc_compiler.", "generative_compiler.")


def audit_structure(package: Path = PACKAGE) -> dict:
    """Report forbidden import edges and module sizes without importing code.

    A nested import still counts as a dependency. The only user-runtime
    exceptions are the enumerated lazy native adapters above. Relative imports
    are resolved before checking, so spelling changes cannot evade the gate.
    """
    errors, edges, modules = [], set(), []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        parts = list(relative.with_suffix("").parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts.pop()
        if not parts:
            continue
        owner = parts[0]
        if owner not in ALLOWED:
            errors.append(f"{relative}: unknown compiler owner {owner}")
            continue
        name = ".".join(parts)
        parent = "generativeqc_compiler." + ".".join(
            parts if is_package else parts[:-1]
        )
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        modules.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "lines": len(text.splitlines()),
            }
        )

        # Track whether each import lives inside an explicit operation. Class
        # bodies and conditionals at module scope still execute during import.
        def visit(
            node: typing.Any,
            lazy: typing.Any = False,
            *,
            parent: typing.Any = parent,
            relative: typing.Any = relative,
            owner: typing.Any = owner,
            name: typing.Any = name,
        ) -> None:
            lazy = lazy or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    target = importlib.util.resolve_name(
                        "." * node.level + target, parent
                    )
                targets = [target]
                if target in ("generativeqc_compiler", "generative_compiler"):
                    targets = [target + "." + alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            else:
                targets = []
            for target in targets:
                location = f"{relative}:{node.lineno}"
                if target.startswith(_COMPILER_PREFIXES):
                    destination = target.split(".")[1]
                    edges.add((owner, destination))
                    if destination not in ALLOWED[
                        owner
                    ] and target not in SCALAR_CLIENTS.get(name, set()):
                        errors.append(
                            f"{location}: forbidden {owner} -> {destination} import"
                        )
                elif target.split(".")[0] in {
                    "tools",
                    "benchmarks",
                    "pyscf",
                    "torch",
                    "cupy",
                }:
                    errors.append(
                        f"{location}: compiler imports script/reference dependency {target}"
                    )
                elif target.split(".")[0] == "generativeqc":
                    allowed = RUNTIME_ADAPTERS.get(name, set())
                    if not (
                        lazy
                        and isinstance(node, ast.ImportFrom)
                        and target == "generativeqc"
                        and {a.name for a in node.names} <= allowed
                    ):
                        errors.append(
                            f"{location}: compiler imports user runtime outside a lazy native adapter"
                        )
            for child in ast.iter_child_nodes(node):
                visit(child, lazy)

        visit(tree)
    return {"errors": errors, "edges": sorted(edges), "modules": modules}
