"""Tests for the unified build-time codegen CLI (`tools/codegen.py`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODEGEN = ROOT / "tools" / "codegen.py"
RUNNER = ROOT / "tools" / "run_codegen.py"


def test_codegen_list_reports_sorted_targets() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(CODEGEN), "--list"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    targets = result.stdout.splitlines()
    assert targets == sorted(targets)
    assert "gcp_scalar" in targets
    assert "direct_recurrence" in targets
    assert len(targets) >= 25


def test_codegen_preserves_narrow_depfile_imports(tmp_path: Path) -> None:
    """Running one target must not eagerly import unrelated compiler subsystems."""
    output = tmp_path / "generated_gcp_scalar.hpp"
    depfile = tmp_path / "generated_gcp_scalar.hpp.d"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_codegen.py"),
            "--depfile",
            str(depfile),
            "--target",
            str(output),
            "--source-root",
            str(ROOT),
            str(CODEGEN),
            "gcp_scalar",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert output.is_file()
    deps = depfile.read_text(encoding="utf-8")
    assert "gcp_scalar.py" in deps
    assert "cuda_gmres.py" not in deps
    assert "d4_derivative.py" not in deps


def test_codegen_directory_target_is_idempotent(tmp_path: Path) -> None:
    out_dir = tmp_path / "direct_pair_support"
    cmd = [
        sys.executable,
        str(CODEGEN),
        "direct_pair_support",
        "--output-directory",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    files = sorted(out_dir.iterdir())
    assert files
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in files}
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in sorted(out_dir.iterdir())}
    assert mtimes_before == mtimes_after


def _run_codegen(
    source_root: Path,
    generator: Path,
    depfile: Path,
    targets: list[Path],
    extra_args: list[str],
    *,
    cache_dir: Path | None = None,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(RUNNER),
        "--depfile",
        str(depfile),
        "--source-root",
        str(source_root),
    ]
    for target in targets:
        cmd.extend(["--target", str(target)])
    if cache_dir is not None:
        cmd.extend(["--cache-dir", str(cache_dir)])
    cmd.append(str(generator))
    cmd.extend(extra_args)
    env = {k: v for k, v in os.environ.items() if k != "GENERATIVEQC_AOT_SOURCE_CACHE"}
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        cmd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_run_codegen_cache_hits_across_build_dirs_and_invalidates_on_any_input(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "data").mkdir(parents=True)
    cache_dir = tmp_path / "cache"

    (repo / "pkg" / "helper.py").write_text('TOKEN = "v1"\n', encoding="utf-8")
    (repo / "data" / "table.txt").write_text("42\n", encoding="utf-8")
    generator = repo / "gen.py"
    generator.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "from pkg import helper\n"
        "out = Path(sys.argv[1])\n"
        "data = (Path(__file__).resolve().parent / 'data' / 'table.txt').read_text().strip()\n"
        "print('GENERATOR_EXECUTED')\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(f'// {helper.TOKEN}:{data}\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    build_a = tmp_path / "build_a"
    out_a = build_a / "gen.hpp"
    dep_a = build_a / "gen.hpp.d"
    first = _run_codegen(
        repo, generator, dep_a, [out_a], [str(out_a)], cache_dir=cache_dir
    )
    assert out_a.read_text(encoding="utf-8") == "// v1:42\n"
    assert "GENERATOR_EXECUTED" in first.stdout
    assert "helper.py" in dep_a.read_text(encoding="utf-8")

    # Different build directory must hit cache without re-running generator.
    build_b = tmp_path / "build_b"
    out_b = build_b / "gen.hpp"
    dep_b = build_b / "gen.hpp.d"
    second = _run_codegen(
        repo,
        generator,
        dep_b,
        [out_b],
        [str(out_b)],
        env_extra={"GENERATIVEQC_AOT_SOURCE_CACHE": str(cache_dir)},
    )
    assert out_b.read_text(encoding="utf-8") == "// v1:42\n"
    assert "GENERATOR_EXECUTED" not in second.stdout
    assert "helper.py" in dep_b.read_text(encoding="utf-8")

    # Editing an opened data file must immediately invalidate cache.
    (repo / "data" / "table.txt").write_text("99\n", encoding="utf-8")
    third = _run_codegen(
        repo, generator, dep_b, [out_b], [str(out_b)], cache_dir=cache_dir
    )
    assert out_b.read_text(encoding="utf-8") == "// v1:99\n"
    assert "GENERATOR_EXECUTED" in third.stdout

    # Editing a transitive Python module must immediately invalidate cache.
    (repo / "pkg" / "helper.py").write_text('TOKEN = "v2-updated"\n', encoding="utf-8")
    fourth = _run_codegen(
        repo, generator, dep_a, [out_a], [str(out_a)], cache_dir=cache_dir
    )
    assert out_a.read_text(encoding="utf-8") == "// v2-updated:99\n"
    assert "GENERATOR_EXECUTED" in fourth.stdout


def test_run_codegen_cache_skips_nonportable_or_subprocess_generators(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cache_dir = tmp_path / "cache"

    gen_abs = repo / "gen_abs.py"
    gen_abs.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(str(out.parent) + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "b1" / "x.hpp"
    out2 = tmp_path / "b2" / "x.hpp"
    _run_codegen(
        repo,
        gen_abs,
        out1.with_suffix(".hpp.d"),
        [out1],
        [str(out1)],
        cache_dir=cache_dir,
    )
    _run_codegen(
        repo,
        gen_abs,
        out2.with_suffix(".hpp.d"),
        [out2],
        [str(out2)],
        cache_dir=cache_dir,
    )
    assert out1.read_text(encoding="utf-8").strip() == str(out1.parent)
    assert out2.read_text(encoding="utf-8").strip() == str(out2.parent)

    gen_sub = repo / "gen_sub.py"
    gen_sub.write_text(
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1])\n"
        "msg = subprocess.check_output([sys.executable, '-c', 'print(123)'], text=True)\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(msg, encoding='utf-8')\n",
        encoding="utf-8",
    )
    out3 = tmp_path / "b3" / "s.hpp"
    _run_codegen(
        repo,
        gen_sub,
        out3.with_suffix(".hpp.d"),
        [out3],
        [str(out3)],
        cache_dir=cache_dir,
    )
    assert out3.read_text(encoding="utf-8").strip() == "123"
    assert not list((cache_dir / "run_codegen_v1" / "slots").glob("*/*.json"))


def test_run_codegen_cache_recovers_from_corrupted_blob(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cache_dir = tmp_path / "cache"
    gen = repo / "gen.py"
    gen.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('good-payload\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "b1" / "a.hpp"
    _run_codegen(
        repo, gen, out1.with_suffix(".hpp.d"), [out1], [str(out1)], cache_dir=cache_dir
    )
    blobs = list((cache_dir / "run_codegen_v1" / "blobs").glob("*/*"))
    assert len(blobs) == 1
    blobs[0].write_text("CORRUPTED", encoding="utf-8")

    out2 = tmp_path / "b2" / "a.hpp"
    _run_codegen(
        repo, gen, out2.with_suffix(".hpp.d"), [out2], [str(out2)], cache_dir=cache_dir
    )
    assert out2.read_text(encoding="utf-8") == "good-payload\n"


def test_run_codegen_forwards_child_source_option_without_abbrev_conflict(
    tmp_path: Path,
) -> None:
    """Child generators passing `--source` must not collide with `--source-root`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    gen = repo / "gen_src_flag.py"
    gen.write_text(
        "import argparse\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--source', required=True)\n"
        "p.add_argument('--output', type=Path, required=True)\n"
        "a = p.parse_args()\n"
        "a.output.parent.mkdir(parents=True, exist_ok=True)\n"
        "a.output.write_text(a.source + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    out = tmp_path / "b" / "out.hpp"
    _run_codegen(
        repo,
        gen,
        out.with_suffix(".hpp.d"),
        [out],
        ["--source", "method_parameters.json", "--output", str(out)],
        cache_dir=tmp_path / "cache",
    )
    assert out.read_text(encoding="utf-8") == "method_parameters.json\n"


def test_run_codegen_cache_skips_build_tree_inputs_and_uncached_generators(
    tmp_path: Path,
) -> None:
    """Build-tree inputs under /tmp, --no-cache, reference/manifest tools, and child --source-cache must not poison cache."""
    repo = tmp_path / "repo"
    repo.mkdir()
    cache_dir = tmp_path / "cache"

    # 1. Generator reading a pre-existing build-tree file under target_root (in /tmp)
    #    must never replay stale output when that build-tree file changes.
    gen_sym = repo / "gen_implib.py"
    gen_sym.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "syms = Path(sys.argv[1]).read_text(encoding='utf-8').strip()\n"
        "out = Path(sys.argv[2])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(f'SYMBOLS={syms}\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    build_dir = tmp_path / "wheel_build"
    build_dir.mkdir()
    sym_file = build_dir / "cuda.symbols"
    out_file = build_dir / "trampoline.c"
    sym_file.write_text("cuInit\n", encoding="utf-8")
    _run_codegen(
        repo,
        gen_sym,
        build_dir / "trampoline.c.d",
        [out_file],
        [str(sym_file), str(out_file)],
        cache_dir=cache_dir,
    )
    assert out_file.read_text(encoding="utf-8") == "SYMBOLS=cuInit\n"
    sym_file.write_text("cuInit,cuLaunchKernel\n", encoding="utf-8")
    _run_codegen(
        repo,
        gen_sym,
        build_dir / "trampoline.c.d",
        [out_file],
        [str(sym_file), str(out_file)],
        cache_dir=cache_dir,
    )
    assert out_file.read_text(encoding="utf-8") == "SYMBOLS=cuInit,cuLaunchKernel\n"
    assert not list((cache_dir / "run_codegen_v1" / "slots").glob("*/*.json"))

    # 2. Generator reading a sibling build artifact outside target_root (under /tmp)
    #    must hash it as an external dependency and invalidate on modification.
    gen_ext = repo / "gen_ext.py"
    gen_ext.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "data = Path(sys.argv[1]).read_text(encoding='utf-8').strip()\n"
        "out = Path(sys.argv[2])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(f'EXT={data}\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    ext_lib = tmp_path / "sibling_lib.so"
    ext_out = build_dir / "sub" / "meta.json"
    ext_lib.write_text("rev1", encoding="utf-8")
    _run_codegen(
        repo,
        gen_ext,
        ext_out.with_suffix(".json.d"),
        [ext_out],
        [str(ext_lib), str(ext_out)],
        cache_dir=cache_dir,
    )
    assert ext_out.read_text(encoding="utf-8") == "EXT=rev1\n"
    ext_lib.write_text("rev2", encoding="utf-8")
    _run_codegen(
        repo,
        gen_ext,
        ext_out.with_suffix(".json.d"),
        [ext_out],
        [str(ext_lib), str(ext_out)],
        cache_dir=cache_dir,
    )
    assert ext_out.read_text(encoding="utf-8") == "EXT=rev2\n"

    # 3. Independent verification generator (write_stationary_aot_reference.py) and
    #    child generators with their own --source-cache must bypass run_codegen cache.
    cache_dir_2 = tmp_path / "cache2"
    ref_gen = repo / "write_stationary_aot_reference.py"
    ref_gen.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "print('REF_LIVE')\n"
        "out = Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('ref\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    ref_out = tmp_path / "ref_build" / "expected_primitives.json"
    first_ref = _run_codegen(
        repo,
        ref_gen,
        ref_out.with_suffix(".json.d"),
        [ref_out],
        [str(ref_out)],
        cache_dir=cache_dir_2,
    )
    second_ref = _run_codegen(
        repo,
        ref_gen,
        ref_out.with_suffix(".json.d"),
        [ref_out],
        [str(ref_out)],
        cache_dir=cache_dir_2,
    )
    assert "REF_LIVE" in first_ref.stdout and "REF_LIVE" in second_ref.stdout
    assert not list((cache_dir_2 / "run_codegen_v1" / "slots").glob("*/*.json"))

    child_cached = repo / "gen_child_cached.py"
    child_cached.write_text(
        "import argparse\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--source-cache', type=Path)\n"
        "p.add_argument('--output', type=Path, required=True)\n"
        "a = p.parse_args()\n"
        "print('CHILD_LIVE')\n"
        "a.output.parent.mkdir(parents=True, exist_ok=True)\n"
        "a.output.write_text('ok\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    c_out = tmp_path / "c_build" / "out.hpp"
    c1 = _run_codegen(
        repo,
        child_cached,
        c_out.with_suffix(".hpp.d"),
        [c_out],
        ["--source-cache", str(tmp_path / "sem_cache"), "--output", str(c_out)],
        cache_dir=cache_dir_2,
    )
    c2 = _run_codegen(
        repo,
        child_cached,
        c_out.with_suffix(".hpp.d"),
        [c_out],
        ["--source-cache", str(tmp_path / "sem_cache"), "--output", str(c_out)],
        cache_dir=cache_dir_2,
    )
    assert "CHILD_LIVE" in c1.stdout and "CHILD_LIVE" in c2.stdout
    assert not list((cache_dir_2 / "run_codegen_v1" / "slots").glob("*/*.json"))
