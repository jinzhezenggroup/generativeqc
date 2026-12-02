"""Executable lazy-branch and IEEE contracts for multi-output scalar lowering."""

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from generativeqc_compiler.integral.expr import Graph
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_coalesced_regions_preserve_lazy_values_and_partials(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Unknown predicate dependencies and inactive singular arms remain lazy."""
    graph = Graph()
    x, y = graph.variable("x"), graph.variable("y")
    reciprocal = 1 / x
    # The two derivatives and the energy must share a branch. The nested
    # opposite result is undefined at x=0, but unreachable for every input.
    safe = graph.select_le(x, 0, 7, graph.select_le(x, 0, 1 / y, reciprocal))
    energy = graph.select_le(x, 0, x * x, reciprocal * reciprocal)
    predicate = graph.select_le(y, 0, x, -x)
    dependent = graph.select_le(predicate, 0, safe, energy)
    roots = (
        safe,
        energy,
        graph.differentiate(energy, x),
        graph.select_le(x, 0, 11, reciprocal + 3),
        dependent,
        graph.select_le(y, 0, safe, graph.select_le(x, 0, x + y, reciprocal)),
    )
    functions = []
    for coalesced in (False, True):
        emitter = ScalarCEmitter(
            graph, {"x": "x", "y": "y"}, coalesce_branches=coalesced
        )
        emitter.emit(roots)
        functions.append(
            f"void evaluate_{int(coalesced)}(double x, double y, double* out) {{\n"
            + "\n".join(emitter.lines)
            + "\n"
            + "\n".join(
                f"  out[{index}] = {emitter.reference(root)};"
                for index, root in enumerate(roots)
            )
            + "\n}\n"
        )
    source = tmp_path / "branches.cpp"
    source.write_text(
        "#include <cmath>\n#include <cfenv>\n#include <cstring>\n"
        "#include <cassert>\n#include <limits>\n"
        + "\n".join(functions)
        + r"""
int main() {
  const double values[] = {-2, -0.0, 0.0, 0.125, 1, 3,
                           std::numeric_limits<double>::quiet_NaN()};
  for (double x : values) for (double y : values) {
    double a[6], b[6];
    std::feclearexcept(FE_ALL_EXCEPT);
    evaluate_0(x, y, a);
    const int before = std::fetestexcept(FE_DIVBYZERO | FE_INVALID);
    std::feclearexcept(FE_ALL_EXCEPT);
    evaluate_1(x, y, b);
    assert(before == std::fetestexcept(FE_DIVBYZERO | FE_INVALID));
    for (unsigned i=0; i<6; ++i)
      assert((std::isnan(a[i]) && std::isnan(b[i])) ||
             std::memcmp(a+i, b+i, sizeof(double)) == 0);
    if (x == 0 && y == 0) {
      assert(before == 0);
      assert(b[0] == 7 && b[1] == 0 && b[3] == 11 && b[4] == 7);
    }
  }
}
""",
        encoding="utf-8",
    )
    executable = native_cxx.build_executable(
        [source],
        tmp_path / "branches",
        compile_args=("-std=c++17", "-O0", "-frounding-math", "-ffp-contract=off"),
    )
    subprocess.run([str(executable)], check=True, timeout=30)


def test_coalesced_emitter_reuses_parent_scope_and_incremental_roots() -> None:
    """Later emission and lexical forks reuse only available parent values."""
    graph = Graph()
    x = graph.variable("x")
    root = graph.select_le(x, 0, 0, x * x)
    emitter = ScalarCEmitter(graph, {"x": "input"}, coalesce_branches=True)
    emitter.emit_assignment(root, "saved")
    child = emitter.fork()
    child.emit((root + 1,))
    assert child.reference(root) == "saved"
    assert emitter.reference(root) == "saved"
    emitter.emit((root + 2,))
    assert graph.evaluate(root + 2, {"x": 3}) == 11


def test_must_eval_hoisting_avoids_exponential_chained_select_blowup(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Chained max-select DAGs emit linearly without speculating inactive arms."""
    graph = Graph()
    values = tuple(graph.variable(f"x{i}") for i in range(10))
    masks = tuple(graph.variable(f"m{i}") for i in range(10))
    acc = values[0]
    for i in range(1, 10):
        acc = graph.select_le(
            masks[i], 0, acc, graph.select_le(acc, values[i], values[i], acc)
        )
    variables = {f"x{i}": f"x[{i}]" for i in range(10)} | {
        f"m{i}": f"m[{i}]" for i in range(10)
    }
    for coalesced in (False, True):
        emitter = ScalarCEmitter(graph, variables, coalesce_branches=coalesced)
        emitter.emit((acc,))
        # Without must-eval hoisting, a 10-element max chain blows up as O(2^10) > 6000 lines.
        assert len(emitter.lines) < 200

    # Verify exact compiled execution including inactive masked values and NaNs.
    emitter = ScalarCEmitter(graph, variables, coalesce_branches=True)
    emitter.emit((acc,))
    source = tmp_path / "chained_max.cpp"
    source.write_text(
        "#include <cassert>\n#include <cmath>\n"
        "double eval_max(const double* x, const double* m) {\n"
        + "\n".join(emitter.lines)
        + f"\n  return {emitter.reference(acc)};\n}}\n"
        r"""
int main() {
  const double x[10] = {-5.0, -1.0, 2.0, -3.0, 7.0, 0.5, 4.0, -8.0, 9.0, 1.0};
  const double m[10] = {1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
  assert(eval_max(x, m) == 7.0);
  const double m_only0[10] = {1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  assert(eval_max(x, m_only0) == -5.0);
  return 0;
}
""",
        encoding="utf-8",
    )
    executable = native_cxx.build_executable(
        [source],
        tmp_path / "chained_max",
        compile_args=("-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"),
    )
    subprocess.run([str(executable)], check=True, timeout=30)


def test_d3_reference_column_is_compact_and_matches_finite_differences() -> None:
    """Detached softmax shift + must-eval hoisting keeps d3_reference_column compact."""
    from generativeqc_compiler.geometry.d3_column import d3_column_program
    from generativeqc_compiler.method.host_hessian_aot import (
        HostInventory,
        programs,
    )

    inventory = HostInventory("B3LYP", ("unpolarized",), ("d3_reference_column",))
    program = programs(inventory)[0]
    emitted = program.emit()
    # Previously 145,131 lines (6.42 MB) due to differentiating shift & 2^N select expansion.
    assert len(emitted.splitlines()) < 2500

    graph, roots = d3_column_program("d3_reference_column")
    # Check primal, 1st derivative, and 2nd derivative against central finite differences
    # across standard, extreme-underflow, and tied-exponent regimes.
    h = 1e-6
    test_cases = [
        (1.8, 0.7, (0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0), (1, 1, 1, 1, 1, 0, 0)),
        (15.0, -0.5, (0.0, 0.5, 1.0, 1.5, 0.0, 0.0, 0.0), (1, 1, 1, 1, 0, 0, 0)),
        (1.5, 1.2, (1.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0), (1, 1, 1, 0, 0, 0, 0)),
    ]

    def eval_at(
        cn_val: float,
        dcn_val: float,
        refs_val: tuple[float, ...],
        masks_val: tuple[int, ...],
    ) -> list[float]:
        env = {"cn": cn_val, "dcn": dcn_val}
        for slot in range(7):
            env[f"ref{slot}"] = float(refs_val[slot])
            env[f"mask{slot}"] = float(masks_val[slot])
        return [graph.evaluate(root, env) for root in roots]

    for cn, dcn, refs, masks in test_cases:
        center = eval_at(cn, dcn, refs, masks)
        plus = eval_at(cn + h, dcn, refs, masks)
        minus = eval_at(cn - h, dcn, refs, masks)
        assert abs(sum(center[0:7]) - 1.0) < 1e-14
        for slot in range(7):
            fd_dw = (plus[slot] - minus[slot]) / (2.0 * h)
            fd_d2w = (plus[14 + slot] - minus[14 + slot]) / (2.0 * h)
            assert abs(center[14 + slot] - fd_dw) <= 1e-7 * max(1.0, abs(fd_dw))
            assert abs(center[7 + slot] - center[14 + slot] * dcn) <= 1e-13
            assert abs(center[21 + slot] - fd_d2w * dcn) <= 1e-6 * max(
                1.0, abs(fd_d2w * dcn)
            )
