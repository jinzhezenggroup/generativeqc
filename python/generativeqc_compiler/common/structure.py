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


def _is_private_identifier(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def audit_external_compiler_public_api(
    roots: typing.Iterable[Path],
    *,
    base_dir: Path | None = None,
) -> list[str]:
    """Reject private imports and private attribute accesses on ``generative_compiler``.

    Downstream code in ``generativeqc`` must consume only public APIs exported
    by ``generative_compiler``. If a needed capability is private upstream,
    promote it cleanly in ``generative_compiler`` rather than reaching across
    the package boundary.
    """
    errors: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in files:
            rel = (
                path.relative_to(base_dir).as_posix()
                if base_dir is not None and path.is_relative_to(base_dir)
                else path.as_posix()
            )
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            gc_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "generative_compiler" or alias.name.startswith(
                            "generative_compiler."
                        ):
                            gc_aliases.add(alias.asname or alias.name.split(".")[0])
                            if any(
                                _is_private_identifier(part)
                                for part in alias.name.split(".")
                            ):
                                errors.append(
                                    f"{rel}:{node.lineno}: private generative_compiler module import {alias.name!r}"
                                )
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module is not None
                    and (
                        node.module == "generative_compiler"
                        or node.module.startswith("generative_compiler.")
                    )
                ):
                    if any(
                        _is_private_identifier(part) for part in node.module.split(".")
                    ):
                        errors.append(
                            f"{rel}:{node.lineno}: private generative_compiler module import {node.module!r}"
                        )
                    for alias in node.names:
                        if _is_private_identifier(alias.name):
                            errors.append(
                                f"{rel}:{node.lineno}: private generative_compiler symbol import {node.module}.{alias.name}"
                            )
                        elif alias.name != "*":
                            gc_aliases.add(alias.asname or alias.name)
            if gc_aliases:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id in gc_aliases
                        and _is_private_identifier(node.attr)
                    ):
                        errors.append(
                            f"{rel}:{node.lineno}: private generative_compiler attribute access {node.value.id}.{node.attr}"
                        )
    return errors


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
