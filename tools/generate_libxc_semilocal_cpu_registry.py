"""Generate sharded CPU SemilocalPointProgram registry for automatic Libxc."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from generativeqc_compiler.xc._generated_semilocal_compositions import COMPOSITIONS
from generativeqc_compiler.xc.automatic_point import emit_automatic_point
from generativeqc_compiler.xc.automatic_semilocal import (
    AUTOMATIC_SCF_DOMAIN,
    automatic_scf_domain,
)
from generativeqc_compiler.xc.automatic_semilocal import (
    AutomaticRegistryEntry as RegistryEntry,
)
from generativeqc_compiler.xc.automatic_semilocal import (
    automatic_registry_entries as registry_entries,
)
from generativeqc_compiler.xc.bulk_runtime import build_bulk_runtime_program
from generativeqc_compiler.xc.density_work import (
    DENSITY_WORK_DOMAIN,
    DENSITY_WORK_DOMAIN_VERSION,
)
from generativeqc_compiler.xc.libxc_work import (
    LIBXC_WORK_DOMAIN_VERSION,
)
from generativeqc_compiler.xc.restricted_point_program import (
    bind_runtime_restricted_semilocal_point_program,
)

SHARD_COUNT = 8


def _point_program_source(entry: RegistryEntry) -> str:
    """Bind the common point lowering to the existing CPU registry descriptor."""
    point = emit_automatic_point(entry.name)
    stem = entry.stem
    density_only = automatic_scf_domain(entry.name) == DENSITY_WORK_DOMAIN
    domain_version = (
        DENSITY_WORK_DOMAIN_VERSION if density_only else LIBXC_WORK_DOMAIN_VERSION
    )
    restricted = ""
    if density_only and entry.name in COMPOSITIONS:
        unpolarized = emit_automatic_point(entry.name, spin="unpolarized")
        restricted = f"""
namespace restricted_{stem} {{
{unpolarized.source}
RestrictedSemilocalPointValue evaluate(double rho, const double (&)[3], double) {{
  const double paired[2]{{0.5 * rho, 0.5 * rho}};
  const double gradient[2][3]{{}};
  const double tau[2]{{}};
  const auto point = {unpolarized.function_name}(paired, gradient, tau);
  RestrictedSemilocalPointValue value{{}};
  value.energy = point.energy;
  value.rho = point.rho[0];
  return value;
}}
const RestrictedSemilocalPointProgram kPointProgram{{
  "{entry.name}", "{unpolarized.expression_identity}", 1U,
  {DENSITY_WORK_DOMAIN_VERSION}U, evaluate}};
}}
"""
    elif density_only:
        binding = bind_runtime_restricted_semilocal_point_program(
            build_bulk_runtime_program(
                entry.name, spin="unpolarized", order=1, domain=DENSITY_WORK_DOMAIN
            )
        )
        restricted = (
            f"namespace restricted_{stem} {{\n" + binding.emit_declarations() + "}\n"
        )
    return "\n".join(
        [
            point.source,
            f'inline constexpr const char* kAutomatic_{stem}_ExpressionIdentity = "{point.expression_identity}";',
            f"const SemilocalPointProgram kAutomatic_{stem}_Program{{",
            f'    "{entry.name}", kAutomatic_{stem}_ExpressionIdentity, {point.ingredient_mask}U,',
            f"    {domain_version}U, {point.function_name}}};",
            restricted,
            "",
        ]
    )


def emit_header() -> str:
    return f"""// Generated automatic Libxc CPU registry; do not edit.
#pragma once
#include <cstdint>
#include <string_view>
#include "dft/xc.hpp"
#include "generativeqc/generativeqc.h"

namespace generativeqc::dft::generated {{
inline constexpr const char* kAutomaticLibxcScfDomain =
    "{AUTOMATIC_SCF_DOMAIN}";
inline constexpr const char* kAutomaticDensityLibxcScfDomain =
    "{DENSITY_WORK_DOMAIN}";
struct AutomaticLibxcEntry {{
  const SemilocalPointProgram* program{{}};
  std::uint32_t functional_code{{}};
  constexpr explicit operator bool() const noexcept {{ return program != nullptr; }}
}};
AutomaticLibxcEntry automatic_libxc_entry(std::string_view name) noexcept;
AutomaticLibxcEntry automatic_libxc_entry(std::uint32_t functional_code) noexcept;
// Match the complete rational recipe after ABI coefficients are converted to double.
AutomaticLibxcEntry automatic_libxc_composition(const generativeqc_ks_options&) noexcept;
const RestrictedSemilocalPointProgram* automatic_restricted_libxc_program(
    std::string_view name) noexcept;
}}  // namespace generativeqc::dft::generated
"""


def emit_shard(index: int, entries: tuple[RegistryEntry, ...]) -> str:
    selected = entries[index::SHARD_COUNT]
    declarations = "\n".join(_point_program_source(entry) for entry in selected)
    cases = "\n".join(
        [
            f'  if (name == "{entry.name}") return {{&kAutomatic_{entry.stem}_Program, 0x{entry.code:x}U}};'
            for entry in selected
        ]
    )
    restricted_cases = "\n".join(
        f'  if (name == "{entry.name}") return &restricted_{entry.stem}::kPointProgram;'
        for entry in selected
        if automatic_scf_domain(entry.name) == DENSITY_WORK_DOMAIN
    )
    return "\n".join(
        [
            "// Generated automatic Libxc CPU point programs; do not edit.",
            "#include <cmath>",
            "#include <stdexcept>",
            "#include <string_view>",
            '#include "generated_libxc_semilocal_registry.hpp"',
            "",
            "namespace generativeqc::dft::generated {",
            "namespace {",
            declarations,
            "}  // namespace",
            f"AutomaticLibxcEntry automatic_libxc_entry_shard_{index}(std::string_view name) noexcept {{",
            "  try {",
            cases,
            "  } catch (...) {",
            "    return {};",
            "  }",
            "  return {};",
            "}",
            f"const RestrictedSemilocalPointProgram* automatic_restricted_libxc_program_shard_{index}(std::string_view name) noexcept {{",
            "  (void)name;",
            restricted_cases,
            "  return nullptr;",
            "}",
            "}  // namespace generativeqc::dft::generated",
            "",
        ]
    )


def emit_registry() -> str:
    composition_cases = []
    for entry in registry_entries():
        if entry.name not in COMPOSITIONS:
            continue
        conditions = [
            f"input.semilocal_component_count == {len(entry.components)}U",
            f"exchange == {float(entry.exact_exchange).hex()}",
        ]
        conditions += [
            f'matches("{name}", {float(weight).hex()})'
            for name, weight in entry.components
        ]
        composition_cases.append(
            "  if ("
            + " && ".join(conditions)
            + f') return automatic_libxc_entry("{entry.name}");'
        )
    composition_source = (
        """
AutomaticLibxcEntry automatic_libxc_composition(const generativeqc_ks_options& input) noexcept {
  if (!input.semilocal_components || !input.semilocal_component_count ||
      input.semilocal_range_omega != 0.0 || input.has_nonlocal_correlation ||
      input.exchange_term_count > 1) return {};
  double exchange = 0.0;
  if (input.exchange_term_count) {
    if (!input.exchange_terms) return {};
    const auto& term = input.exchange_terms[0];
    if (term.operator_kind != GENERATIVEQC_KS_EXCHANGE_FULL_RANGE || term.omega != 0.0)
      return {};
    exchange = term.coefficient;
  }
  const auto matches = [&](std::string_view name, double coefficient) {
    unsigned count = 0;
    for (std::uint32_t i = 0; i < input.semilocal_component_count; ++i) {
      const auto& term = input.semilocal_components[i];
      if (term.component_id && std::string_view(term.component_id) == name &&
          term.coefficient == coefficient) ++count;
    }
    return count == 1;
  };
"""
        + "\n".join(composition_cases)
        + "\n  return {};\n}\n"
    )
    code_cases = "\n".join(
        [
            f'    case 0x{entry.code:x}U: return automatic_libxc_entry("{entry.name}");'
            for entry in registry_entries()
        ]
    )
    declarations = "\n".join(
        f"AutomaticLibxcEntry automatic_libxc_entry_shard_{index}(std::string_view) noexcept;"
        for index in range(SHARD_COUNT)
    )
    calls = "\n".join(
        [
            f"  if (const auto entry = automatic_libxc_entry_shard_{index}(name); entry) return entry;"
            for index in range(SHARD_COUNT)
        ]
    )
    restricted_declarations = "\n".join(
        f"const RestrictedSemilocalPointProgram* automatic_restricted_libxc_program_shard_{index}(std::string_view) noexcept;"
        for index in range(SHARD_COUNT)
    )
    restricted_calls = "\n".join(
        f"  if (const auto* program = automatic_restricted_libxc_program_shard_{index}(name)) return program;"
        for index in range(SHARD_COUNT)
    )
    return "\n".join(  # noqa: FLY002
        [
            "// Generated automatic Libxc CPU registry dispatcher; do not edit.",
            '#include "generated_libxc_semilocal_registry.hpp"',
            "",
            "namespace generativeqc::dft::generated {",
            composition_source,
            declarations,
            restricted_declarations,
            "",
            "AutomaticLibxcEntry automatic_libxc_entry(std::string_view name) noexcept {",
            calls,
            "  return {};",
            "}",
            "const RestrictedSemilocalPointProgram* automatic_restricted_libxc_program(std::string_view name) noexcept {",
            restricted_calls,
            "  return nullptr;",
            "}",
            "",
            "AutomaticLibxcEntry automatic_libxc_entry(std::uint32_t functional_code) noexcept {",
            "  switch (functional_code) {",
            code_cases,
            "    default: return {};",
            "  }",
            "}",
            "}  // namespace generativeqc::dft::generated",
            "",
        ]
    )


def write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")


def _resolve_worker_count(requested: int | None, task_count: int) -> int:
    """Resolve deterministic worker parallelism without oversubscribing tiny tasks."""
    if task_count <= 1:
        return 1
    if requested is None:
        raw = os.environ.get("GENERATIVEQC_CODEGEN_JOBS", "").strip()
        if raw:
            try:
                requested = int(raw)
            except ValueError:
                requested = 0
        else:
            requested = 0
    if requested <= 0:
        requested = min(os.cpu_count() or 1, 8)
    return max(1, min(requested, task_count))


def _emit_shard_worker(index: int) -> tuple[int, str]:
    """Worker entrypoint for rendering one independent Libxc CPU shard."""
    return index, emit_shard(index, registry_entries())


def _emit_all_shards(entries: tuple[RegistryEntry, ...], workers: int) -> list[str]:
    """Render all shards deterministically, keeping shard 0 in-process for depfiles."""
    rendered: list[str | None] = [None] * SHARD_COUNT
    if workers <= 1 or SHARD_COUNT <= 1:
        return [emit_shard(index, entries) for index in range(SHARD_COUNT)]

    # Run shard 0 in-process first so tools/run_codegen.py records every transitive
    # compiler import in its Ninja depfile before fanning out remaining shards.
    rendered[0] = emit_shard(0, entries)
    remaining = list(range(1, SHARD_COUNT))
    # Resolve worker via its module path so runpy.run_path(__main__) remains picklable.
    worker = (
        _emit_shard_worker
        if __name__ == "tools.generate_libxc_semilocal_cpu_registry"
        else importlib.import_module(
            "tools.generate_libxc_semilocal_cpu_registry"
        )._emit_shard_worker
    )

    prior_pythonpath = os.environ.get("PYTHONPATH")
    required_paths = [str(ROOT / "python"), str(ROOT)]
    existing_paths = prior_pythonpath.split(os.pathsep) if prior_pythonpath else []
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [*required_paths, *[p for p in existing_paths if p and p not in required_paths]]
    )
    try:
        methods = multiprocessing.get_all_start_methods()
        start_method = "forkserver" if "forkserver" in methods else "spawn"
        mp_context = multiprocessing.get_context(start_method)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(remaining)),
            mp_context=mp_context,
        ) as executor:
            for index, content in executor.map(worker, remaining):
                rendered[index] = content
    finally:
        if prior_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prior_pythonpath
    return [content for content in rendered if content is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()
    entries = registry_entries()
    output = args.output_directory
    write_if_changed(output / "generated_libxc_semilocal_registry.hpp", emit_header())
    write_if_changed(output / "generated_libxc_semilocal_registry.cpp", emit_registry())
    workers = _resolve_worker_count(args.jobs, SHARD_COUNT)
    for index, content in enumerate(_emit_all_shards(entries, workers)):
        write_if_changed(output / f"generated_libxc_semilocal_{index}.cpp", content)


if __name__ == "__main__":
    main()
