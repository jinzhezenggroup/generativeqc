"""Execute generated affine arithmetic with a serial host CUDA launch shim."""

import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    multiply,
)
from generativeqc_compiler.tensor.cuda_affine import emit_affine_cuda


@pytest.mark.parametrize(
    ("coefficients", "input_value", "expected"),
    (
        ((1,), "-0", 0.0),
        ((Fraction(1, 3),), "-0x0.0000000000001p-1022", 0.0),
        ((Fraction(-2, 3), Fraction(5, 7)), "21", 1.0),
    ),
)
def test_affine_cuda_add_preserves_seeded_accumulation(
    tmp_path: Path,
    coefficients: tuple[int | Fraction, ...],
    input_value: str,
    expected: float,
) -> None:
    """Retain signed-zero semantics without requiring a CUDA device/compiler."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)
    scalar = input_tensor("scalar", TensorSpec(role="input"))
    program = Program(
        {"value": add(*(scalar for _ in coefficients), coefficients=coefficients)}
    )
    generated = emit_affine_cuda(
        {"seeded_add": program}, namespace="test_affine", extents={}
    )
    # One host thread executes each kernel's complete grid-stride loop. Only
    # launch syntax changes; the emitted arithmetic and publication are intact.
    generated = re.sub(r"<<<.*?>>>", "", generated)
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\nusing std::isfinite;\n"
        "#define __global__\n"
        "struct Dim { unsigned x; };\n"
        "static Dim blockIdx{0}, threadIdx{0}, blockDim{1}, gridDim{1};\n"
        "using cudaError_t = int; using cudaStream_t = void*;\n"
        "constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;\n"
        "inline int cudaGetLastError() { return 0; }\n"
        "inline int atomicAdd(int* p, int v) { int old = *p; *p += v; return old; }\n"
        "inline int atomicExch(int* p, int v) { int old = *p; *p = v; return old; }\n"
    )
    (tmp_path / "generated.hpp").write_text(generated)
    source = tmp_path / "seeded_add.cpp"
    executable, object_file = tmp_path / "seeded_add", tmp_path / "seeded_add.o"
    source.write_text(
        '#include "generated.hpp"\n#include <cstdlib>\n#include <iomanip>\n'
        "#include <iostream>\n#include <vector>\n"
        "int main(int argc, char** argv) {\n"
        "if (argc != 2) return 2;\n"
        "const double x = std::strtod(argv[1], nullptr);\n"
        "test_affine::Extents shape{}; std::size_t bytes = 0;\n"
        "if (test_affine::workspace_seeded_add(shape, bytes)) return 3;\n"
        "std::vector<double> workspace(bytes / sizeof(double));\n"
        "int status = 0; double value = 99.0;\n"
        "if (test_affine::launch_seeded_add(shape, &x, &value, workspace.data(),\n"
        "bytes, &status, nullptr) || status) return 4;\n"
        "std::cout << std::signbit(value) << ' ' << std::setprecision(17) << value;\n"
        "}\n"
    )
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++17",
            "-ffp-contract=off",
            "-I",
            str(tmp_path),
            "-c",
            str(source),
            "-o",
            str(object_file),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [launcher, compiler, str(object_file), "-o", str(executable)],
        check=True,
        timeout=60,
    )
    result = subprocess.run(
        [str(executable), input_value], text=True, capture_output=True, check=True
    )
    signbit, actual = result.stdout.split()
    assert float(actual) == pytest.approx(expected)
    assert signbit == "0"


@pytest.mark.parametrize("vector", (False, True))
@pytest.mark.parametrize("schedule", ("fusion", "inplace"))
def test_affine_cuda_schedule_preserves_checks_outputs_and_duplicate_operands(
    tmp_path: Path,
    vector: bool,
    schedule: str,
) -> None:
    """Retain live values and atomic publication through the optimized schedule."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)
    indices = (Index("sample", IndexSpace("sample", "batch", 3)),) if vector else ()
    first = input_tensor("first", TensorSpec(indices, role="input"))
    second = input_tensor("second", TensorSpec(indices, role="input"))
    retained = add(first, second, coefficients=(Fraction(-2, 3), Fraction(5, 7)))
    nested = multiply(add(first, second), add(retained, coefficients=(Fraction(1, 3),)))
    contracted = einsum("p,p->p" if vector else ",->", nested, nested)
    program = Program({"retained": retained, "square": add(contracted, first)})
    for optimized in (False, True):
        fused = optimized and schedule == "fusion"
        reuse = optimized and schedule == "inplace"
        generated = emit_affine_cuda(
            {"evaluate": program},
            namespace=f"affine_{int(optimized)}",
            extents={"sample": "samples"} if vector else {},
            fuse_elementwise=fused,
            fuse_contraction_epilogues=fused,
            reuse_intermediate_storage=reuse,
            inplace_add=reuse,
        )
        (tmp_path / f"generated_{int(optimized)}.hpp").write_text(
            re.sub(r"<<<.*?>>>", "", generated)
        )
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\nusing std::isfinite;\n#define __global__\n"
        "struct Dim { unsigned x; };\n"
        "static Dim blockIdx{0}, threadIdx{0}, blockDim{1}, gridDim{1};\n"
        "using cudaError_t = int; using cudaStream_t = void*;\n"
        "constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;\n"
        "inline int cudaGetLastError() { return 0; }\n"
        "inline int atomicAdd(int* pointer, int value) { auto old = *pointer; *pointer += value; return old; }\n"
        "inline int atomicExch(int* pointer, int value) { auto old = *pointer; *pointer = value; return old; }\n"
    )
    source, executable = tmp_path / "fusion.cpp", tmp_path / "fusion"
    source.write_text(
        '#include "generated_0.hpp"\n#include "generated_1.hpp"\n'
        "#include <array>\n#include <limits>\n#include <vector>\n"
        "int main() {\n"
        "for (double first : {0.0, -0.0, 21.0, -1e-310, std::numeric_limits<double>::max()}) {\n"
        " const double second = first;\n"
        " std::array<double, 3> first_input{first, first, first}, second_input{second, second, second};\n"
        " std::array<std::array<double, 6>, 2> result;\n"
        " for (auto& values : result) values.fill(77.);\n"
        " int status[2]{};\n"
        " for (int fused = 0; fused < 2; ++fused) {\n"
        "  std::size_t bytes = 0;\n"
        "  if (fused ? affine_1::workspace_evaluate(SHAPE, bytes) : affine_0::workspace_evaluate(SHAPE, bytes)) return 2;\n"
        "  std::vector<double> workspace(bytes / sizeof(double));\n"
        "  auto error = fused\n"
        "   ? affine_1::launch_evaluate(SHAPE, first_input.data(), second_input.data(), &result[fused][0], &result[fused][3], workspace.data(), bytes, &status[fused], nullptr)\n"
        "   : affine_0::launch_evaluate(SHAPE, first_input.data(), second_input.data(), &result[fused][0], &result[fused][3], workspace.data(), bytes, &status[fused], nullptr);\n"
        "  if (error) return 3;\n"
        " }\n"
        " if (status[0] != status[1]) return 4;\n"
        " for (int output = 0; output < 6; ++output)\n"
        "  if (result[0][output] != result[1][output] || std::signbit(result[0][output]) != std::signbit(result[1][output])) return 5;\n"
        " if (first == std::numeric_limits<double>::max() && (!status[1] || result[1][0] != 77. || result[1][3] != 77.)) return 6;\n"
        "}\n}\n".replace("SHAPE", "{3}" if vector else "{}")
    )
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++17",
            "-ffp-contract=off",
            "-I",
            str(tmp_path),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, timeout=10)


def test_affine_cuda_publication_overlap_covers_right_lanes(tmp_path: Path) -> None:
    """Serialize publication when any two right lanes alias, never otherwise."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)
    scalar = input_tensor("scalar", TensorSpec(role="input"))
    program = Program({"value": multiply(scalar, scalar)})
    generated = emit_affine_cuda(
        {"square": program}, namespace="test_affine", extents={}, fuse_io=True
    )
    start = generated.index("struct IoPanel {")
    stop = generated.index("template <bool Publish, unsigned Count>\n__global__")
    (tmp_path / "io.hpp").write_text(
        "#pragma once\n#include <cstddef>\n" + generated[start:stop]
    )
    source = tmp_path / "overlap.cpp"
    executable, object_file = tmp_path / "overlap", tmp_path / "overlap.o"
    # Each case is (rights, panels); a panel is input, output, size, input
    # stride, output stride as offsets into one buffer.
    source.write_text(
        '#include "io.hpp"\n#include <iostream>\n'
        "static double buffer[256];\n"
        "IoPanel panel(int input, int output, std::size_t size, std::size_t in_stride,\n"
        "              std::size_t out_stride) {\n"
        "  return {buffer + input, buffer + output, size, 0, in_stride, out_stride};\n"
        "}\n"
        "int main() {\n"
        "  const auto two = [](unsigned rights, IoPanel a, IoPanel b) {\n"
        "    return io_requires_serial(IoPanels<2>{{a, b}}, rights);\n"
        "  };\n"
        "  const auto one = [](unsigned rights, IoPanel a) {\n"
        "    return io_requires_serial(IoPanels<1>{{a}}, rights);\n"
        "  };\n"
        # Disjoint outputs and inputs in every lane.
        "  std::cout << two(1, panel(0, 100, 8, 0, 0), panel(8, 108, 8, 0, 0))\n"
        # One shared destination, one lane (the historical check).
        "            << two(1, panel(0, 100, 8, 0, 0), panel(8, 100, 8, 0, 0))\n"
        # The same shared destination with two right lanes.
        "            << two(2, panel(0, 100, 2, 16, 16), panel(8, 100, 2, 16, 16))\n"
        # Lane 1 of the first panel writes lane 0 of the second.
        "            << two(2, panel(0, 100, 8, 16, 8), panel(32, 108, 8, 16, 16))\n"
        # Lane 1 of the second panel reads lane 0 of the first's output.
        "            << two(2, panel(0, 100, 8, 16, 16), panel(84, 140, 8, 16, 16))\n"
        # Interleaved lanes that never touch.
        "            << two(4, panel(0, 100, 8, 16, 16), panel(8, 108, 8, 16, 16))\n"
        # An invariant panel publishes lane 0 only.
        "            << two(4, panel(0, 100, 8, 0, 0), panel(8, 140, 8, 16, 8))\n"
        "            << two(4, panel(0, 100, 8, 0, 0), panel(8, 84, 8, 16, 8))\n"
        # Lanes of one panel overlapping each other.
        "            << one(2, panel(0, 100, 8, 16, 4)) << one(2, panel(0, 100, 8, 16, 8))\n"
        # An empty panel never serializes.
        "            << two(4, panel(0, 100, 8, 16, 16), panel(0, 100, 0, 16, 16))\n"
        "            << '\\n';\n"
        "}\n"
    )
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++17",
            "-I",
            str(tmp_path),
            "-c",
            str(source),
            "-o",
            str(object_file),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [launcher, compiler, str(object_file), "-o", str(executable)],
        check=True,
        timeout=60,
    )
    result = subprocess.run(
        [str(executable)], text=True, capture_output=True, check=True
    )
    assert result.stdout.strip() == "01111001100"


def test_affine_cuda_multi_axis_epilogue_interleaving_and_hoisting(
    tmp_path: Path,
) -> None:
    """Interleave matching multi-axis epilogue sums, hoist invariant loads, and keep bit-exactness."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)

    from generativeqc_compiler.tensor import (
        AFFINE_BASELINE_POLICY,
        AFFINE_STANDARD_CUDA_POLICY,
        plan_affine_schedule,
    )

    pts = IndexSpace("point", "batch", 5)
    ao = IndexSpace("ao", "ao", 4)
    a = input_tensor("a", TensorSpec((Index("p", pts), Index("i", ao)), role="input"))
    b = input_tensor("b", TensorSpec((Index("p", pts), Index("i", ao)), role="input"))
    d = input_tensor("d", TensorSpec((Index("i", ao), Index("j", ao)), role="input"))
    t0 = einsum("pi,ij,pj->p", a, d, b)
    t1 = einsum("pi,ij,pj->p", b, d, a)
    t2 = einsum("pi,ij,pj->p", a, d, a, coefficient=Fraction(1, 2))
    total = add(add(t0, t1), t2, coefficients=(1, Fraction(-1, 3)))
    program = Program({"bilinear": total})
    extents = {"point": "n_point", "ao": "n_ao"}

    plan = plan_affine_schedule(
        program,
        name="bilinear",
        extents=extents,
        backend="cuda",
        policy=AFFINE_STANDARD_CUDA_POLICY,
    )
    root = plan.program.outputs["bilinear"]
    assert root in plan.epilogue_splits
    split = plan.epilogue_splits[root]
    assert split.total_interleaved_sums == 3
    assert split.chunk_counts_by_extent["shape.n_ao, shape.n_ao"] == (3,)

    base_code = emit_affine_cuda(
        {"bilinear": program},
        namespace="base_bi",
        extents=extents,
        schedule=AFFINE_BASELINE_POLICY,
    )
    opt_code = emit_affine_cuda(
        {"bilinear": program},
        namespace="opt_bi",
        extents=extents,
        schedule=AFFINE_STANDARD_CUDA_POLICY,
    )

    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\nusing std::isfinite;\n"
        "#define __global__\n#define __host__\n#define __device__\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1) : x(x_), y(y_), z(z_) {} };\n"
        "static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};\n"
        "using cudaError_t = int; using cudaStream_t = void*;\n"
        "constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;\n"
        "inline int cudaGetLastError() { return 0; }\n"
        "inline int atomicAdd(int* p, int v) { int old = *p; *p += v; return old; }\n"
        "inline int atomicExch(int* p, int v) { int old = *p; *p = v; return old; }\n"
    )
    (tmp_path / "base.hpp").write_text(re.sub(r"<<<.*?>>>", "", base_code))
    (tmp_path / "opt.hpp").write_text(re.sub(r"<<<.*?>>>", "", opt_code))
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include "base.hpp"\n#include "opt.hpp"\n'
        "#include <cstring>\n#include <vector>\n"
        "int main() {\n"
        "  const std::size_t n_ao = 4, n_point = 5;\n"
        "  std::vector<double> a(n_point * n_ao), b(n_point * n_ao), d(n_ao * n_ao);\n"
        "  for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.17 * (i + 1) - 1.1;\n"
        "  for (std::size_t i = 0; i < b.size(); ++i) b[i] = -0.11 * (i + 2) + 0.7;\n"
        "  for (std::size_t i = 0; i < d.size(); ++i) d[i] = 0.09 * (i + 1) - 0.4;\n"
        "  base_bi::Extents sb{n_ao, n_point}; opt_bi::Extents so{n_ao, n_point};\n"
        "  std::size_t wb = 0, wo = 0;\n"
        "  if (base_bi::workspace_bilinear(sb, wb) || opt_bi::workspace_bilinear(so, wo)) return 2;\n"
        "  std::vector<double> wsb(wb / 8), wso(wo / 8), ob(n_point), oo(n_point);\n"
        "  int stb = 0, sto = 0;\n"
        "  if (base_bi::launch_bilinear(sb, a.data(), b.data(), d.data(), ob.data(), wsb.data(), wb, &stb, nullptr) || stb) return 3;\n"
        "  if (opt_bi::launch_bilinear(so, a.data(), b.data(), d.data(), oo.data(), wso.data(), wo, &sto, nullptr) || sto) return 4;\n"
        "  for (std::size_t i = 0; i < n_point; ++i)\n"
        "    if (std::memcmp(&ob[i], &oo[i], sizeof(double)) != 0) return 5;\n"
        "  // Zero-extent inner reduction with nullptr inputs must publish exact zeros safely.\n"
        "  base_bi::Extents zb{0, n_point}; opt_bi::Extents zo{0, n_point};\n"
        "  std::size_t zwb = 0, zwo = 0;\n"
        "  if (base_bi::workspace_bilinear(zb, zwb) || opt_bi::workspace_bilinear(zo, zwo)) return 6;\n"
        "  std::vector<double> zwsb(zwb / 8), zwso(zwo / 8), zob(n_point, 99.0), zoo(n_point, 99.0);\n"
        "  int zstb = 0, zsto = 0;\n"
        "  if (base_bi::launch_bilinear(zb, nullptr, nullptr, nullptr, zob.data(), zwsb.data(), zwb, &zstb, nullptr) || zstb) return 7;\n"
        "  if (opt_bi::launch_bilinear(zo, nullptr, nullptr, nullptr, zoo.data(), zwso.data(), zwo, &zsto, nullptr) || zsto) return 8;\n"
        "  for (std::size_t i = 0; i < n_point; ++i)\n"
        "    if (zob[i] != 0.0 || std::memcmp(&zob[i], &zoo[i], sizeof(double)) != 0) return 9;\n"
        "  return 0;\n"
        "}\n"
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wno-unused-parameter",
            "-Werror",
            "-ffp-contract=off",
            "-I",
            str(tmp_path),
            str(driver),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(exe)], check=True, timeout=10)


def test_affine_cuda_matrix_kernel_parity_and_division_free_lowering(
    tmp_path: Path,
) -> None:
    """Compile and execute contiguous, transposed, and non-contiguous matrix kernels with bit-exact parity."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)

    from dataclasses import replace

    from generativeqc_compiler.tensor import (
        AFFINE_BASELINE_POLICY,
        AFFINE_STANDARD_CUDA_POLICY,
        AffineTargetConfig,
    )

    s = IndexSpace("spin", "batch", 2)
    o = IndexSpace("orb", "orbital", 4)
    q = IndexSpace("aux", "auxiliary", 5)

    def idx(name: str, space: IndexSpace) -> Index:
        return Index(name, space)

    # 3D-by-3D batched-row/column contraction (matches DF response pattern).
    a = input_tensor(
        "a", TensorSpec((idx("s", s), idx("i", o), idx("k", o)), role="input")
    )
    b = input_tensor(
        "b", TensorSpec((idx("k", o), idx("j", o), idx("q", q)), role="input")
    )
    ab = einsum("sik,kjq->sijq", a, b)
    # Transposed A^T * B^T contraction with scalar operand and non-unit rational coefficient.
    p = input_tensor("p", TensorSpec((idx("k", o), idx("i", o)), role="input"))
    r = input_tensor("r", TensorSpec((idx("j", o), idx("k", o)), role="input"))
    sc = input_tensor("sc", TensorSpec((), role="input"))
    at_bt = einsum(",ki,jk->ij", sc, p, r, coefficient=Fraction(-3, 7))
    # Non-contiguous/permuted 5D batch, row, column, and inner groups.
    b1 = IndexSpace("b1", "batch", 2)
    b2 = IndexSpace("b2", "batch", 2)
    k1 = IndexSpace("k1", "orbital", 3)
    k2 = IndexSpace("k2", "auxiliary", 3)
    lhs_nc = input_tensor(
        "lhs_nc",
        TensorSpec(
            (idx("u", b2), idx("x", k1), idx("i", o), idx("t", b1), idx("y", k2)),
            role="input",
        ),
    )
    rhs_nc = input_tensor(
        "rhs_nc",
        TensorSpec(
            (idx("t", b1), idx("y", k2), idx("j", o), idx("u", b2), idx("x", k1)),
            role="input",
        ),
    )
    nc = einsum("uxity,tyjux->tuij", lhs_nc, rhs_nc)

    programs = {
        "contig": Program({"out": ab}),
        "transposed": Program({"out": at_bt}),
        "noncontig": Program({"out": nc}),
    }
    extents = {
        "spin": "n_spin",
        "orb": "n_orb",
        "aux": "n_aux",
        "b1": "n_b1",
        "b2": "n_b2",
        "k1": "n_k1",
        "k2": "n_k2",
    }
    # Use matrix_tile=2 so a lightweight 4-thread C++17 block barrier executes
    # every tiled matrix kernel (including odd tail tiles) directly on CPU CI.
    tiled_policy = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        target=AffineTargetConfig(matrix_tile=2),
    )
    base_code = emit_affine_cuda(
        programs,
        namespace="base_mat",
        extents=extents,
        schedule=AFFINE_BASELINE_POLICY,
    )
    opt_code = emit_affine_cuda(
        programs,
        namespace="opt_mat",
        extents=extents,
        schedule=tiled_policy,
    )
    # Contiguous 3D-by-3D kernel eliminates all K-loop integer divisions/modulos.
    contig_start = opt_code.index("void contig_node_")
    contig_end = opt_code.index("\n}\n", contig_start)
    contig_kernel = opt_code[contig_start:contig_end]
    k_loop = contig_kernel[contig_kernel.index("for (std::size_t begin = 0;") :]
    assert "/" not in k_loop
    assert "%" not in k_loop

    def rewrite_launches(code: str) -> str:
        def repl(match: re.Match[str]) -> str:
            kernel, cfg, args = match.group(1), match.group(2), match.group(3)
            grid_expr, threads_expr = (part.strip() for part in cfg.rsplit(",", 3)[:2])
            # Matrix kernels launch matrix_tile*matrix_tile == 4 threads and
            # synchronize via __syncthreads(); grid-stride kernels run with 1 thread.
            is_matrix = kernel.endswith("_matrix")
            n_threads = threads_expr if is_matrix else "1u"
            return f"_launch_shim({grid_expr}, {n_threads}, [&]() {{ {kernel}({args}); }});"

        return re.sub(
            r"(\w+(?:<[^<>]+>)?)<<<(.*?)>>>\((.*?)\);", repl, code, flags=re.DOTALL
        )

    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n"
        "#include <atomic>\n#include <cmath>\n#include <condition_variable>\n"
        "#include <mutex>\n#include <thread>\n#include <vector>\n"
        "using std::isfinite;\n"
        "#define __global__\n#define __host__\n#define __device__\n"
        "#define __shared__ static\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1) : x(x_), y(y_), z(z_) {} };\n"
        "inline thread_local dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0};\n"
        "inline dim3 blockDim{1, 1, 1}, gridDim{1, 1, 1};\n"
        "inline unsigned _grid_x(unsigned x) { return x; }\n"
        "inline unsigned _grid_x(dim3 g) { return g.x; }\n"
        "inline unsigned _grid_y(unsigned) { return 1; }\n"
        "inline unsigned _grid_y(dim3 g) { return g.y; }\n"
        "using cudaError_t = int; using cudaStream_t = void*;\n"
        "constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;\n"
        "inline int cudaGetLastError() { return 0; }\n"
        "inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }\n"
        "inline int atomicExch(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }\n"
        "struct _BlockBarrier {\n"
        "  std::mutex mu; std::condition_variable cv;\n"
        "  unsigned count{0}, arrived{0}, gen{0};\n"
        "  void reset(unsigned n) { count = n; arrived = 0; gen = 0; }\n"
        "  void wait() {\n"
        "    if (count <= 1) return;\n"
        "    std::unique_lock<std::mutex> lk(mu);\n"
        "    unsigned g = gen;\n"
        "    if (++arrived == count) { arrived = 0; ++gen; cv.notify_all(); }\n"
        "    else { cv.wait(lk, [&]() { return gen != g; }); }\n"
        "  }\n"
        "};\n"
        "inline _BlockBarrier _g_barrier;\n"
        "inline void __syncthreads() { _g_barrier.wait(); }\n"
        "template <typename Grid, typename Fn>\n"
        "inline void _launch_shim(Grid g, unsigned threads, Fn&& fn) {\n"
        "  const unsigned gx = _grid_x(g), gy = _grid_y(g);\n"
        "  gridDim = dim3(gx, gy, 1); blockDim = dim3(threads, 1, 1);\n"
        "  _g_barrier.reset(threads);\n"
        "  for (unsigned by = 0; by < gy; ++by)\n"
        "    for (unsigned bx = 0; bx < gx; ++bx) {\n"
        "      if (threads == 1) { blockIdx = dim3(bx, by, 0); threadIdx = dim3(0, 0, 0); fn(); continue; }\n"
        "      std::vector<std::thread> workers;\n"
        "      workers.reserve(threads);\n"
        "      for (unsigned tx = 0; tx < threads; ++tx)\n"
        "        workers.emplace_back([&, bx, by, tx]() {\n"
        "          blockIdx = dim3(bx, by, 0); threadIdx = dim3(tx, 0, 0); fn();\n"
        "        });\n"
        "      for (auto& w : workers) w.join();\n"
        "    }\n"
        "}\n"
    )
    (tmp_path / "base_mat.hpp").write_text(rewrite_launches(base_code))
    (tmp_path / "opt_mat.hpp").write_text(rewrite_launches(opt_code))
    driver = tmp_path / "driver_mat.cpp"
    driver.write_text(
        '#include "base_mat.hpp"\n#include "opt_mat.hpp"\n'
        "#include <cstring>\n#include <vector>\n"
        "static std::vector<double> make_vec(std::size_t n, double a, double b) {\n"
        "  std::vector<double> v(n);\n"
        "  for (std::size_t i = 0; i < n; ++i) v[i] = a * double(i + 1) - b;\n"
        "  return v;\n"
        "}\n"
        "static bool bit_equal(const std::vector<double>& x, const std::vector<double>& y) {\n"
        "  if (x.size() != y.size()) return false;\n"
        "  for (std::size_t i = 0; i < x.size(); ++i)\n"
        "    if (std::memcmp(&x[i], &y[i], sizeof(double)) != 0) return false;\n"
        "  return true;\n"
        "}\n"
        "int main() {\n"
        "  // Odd dimensions (> matrix_tile=2) exercise both full tiles and partial tails.\n"
        "  const std::size_t n_aux = 3, n_b1 = 2, n_b2 = 3, n_k1 = 2, n_k2 = 3, n_orb = 5, n_spin = 2;\n"
        "  base_mat::Extents sb{n_aux, n_b1, n_b2, n_k1, n_k2, n_orb, n_spin};\n"
        "  opt_mat::Extents so{n_aux, n_b1, n_b2, n_k1, n_k2, n_orb, n_spin};\n"
        "  // 1. Contiguous 3D-by-3D contraction\n"
        "  {\n"
        "    auto a = make_vec(n_spin * n_orb * n_orb, 0.13, 0.9);\n"
        "    auto b = make_vec(n_orb * n_orb * n_aux, -0.07, -0.4);\n"
        "    std::size_t wb = 0, wo = 0;\n"
        "    if (base_mat::workspace_contig(sb, wb) || opt_mat::workspace_contig(so, wo)) return 10;\n"
        "    std::vector<double> wsb(wb / 8), wso(wo / 8), ob(n_spin * n_orb * n_orb * n_aux), oo(ob.size());\n"
        "    int stb = 0, sto = 0;\n"
        "    if (base_mat::launch_contig(sb, a.data(), b.data(), ob.data(), wsb.data(), wb, &stb, nullptr) || stb) return 11;\n"
        "    if (opt_mat::launch_contig(so, a.data(), b.data(), oo.data(), wso.data(), wo, &sto, nullptr) || sto) return 12;\n"
        "    if (!bit_equal(ob, oo)) return 13;\n"
        "  }\n"
        "  // 2. Transposed A^T * B^T with scalar operand and rational factor -3/7\n"
        "  {\n"
        "    auto p = make_vec(n_orb * n_orb, 0.19, 1.1);\n"
        "    auto r = make_vec(n_orb * n_orb, -0.11, -0.5);\n"
        "    double sc = 1.25;\n"
        "    std::size_t wb = 0, wo = 0;\n"
        "    if (base_mat::workspace_transposed(sb, wb) || opt_mat::workspace_transposed(so, wo)) return 20;\n"
        "    std::vector<double> wsb(wb / 8), wso(wo / 8), ob(n_orb * n_orb), oo(ob.size());\n"
        "    int stb = 0, sto = 0;\n"
        "    if (base_mat::launch_transposed(sb, p.data(), r.data(), &sc, ob.data(), wsb.data(), wb, &stb, nullptr) || stb) return 21;\n"
        "    if (opt_mat::launch_transposed(so, p.data(), r.data(), &sc, oo.data(), wso.data(), wo, &sto, nullptr) || sto) return 22;\n"
        "    if (!bit_equal(ob, oo)) return 23;\n"
        "  }\n"
        "  // 3. Non-contiguous 5D batched contraction\n"
        "  {\n"
        "    auto lhs = make_vec(n_b2 * n_k1 * n_orb * n_b1 * n_k2, 0.05, 0.6);\n"
        "    auto rhs = make_vec(n_b1 * n_k2 * n_orb * n_b2 * n_k1, -0.04, -0.3);\n"
        "    std::size_t wb = 0, wo = 0;\n"
        "    if (base_mat::workspace_noncontig(sb, wb) || opt_mat::workspace_noncontig(so, wo)) return 30;\n"
        "    std::vector<double> wsb(wb / 8), wso(wo / 8), ob(n_b1 * n_b2 * n_orb * n_orb), oo(ob.size());\n"
        "    int stb = 0, sto = 0;\n"
        "    if (base_mat::launch_noncontig(sb, lhs.data(), rhs.data(), ob.data(), wsb.data(), wb, &stb, nullptr) || stb) return 31;\n"
        "    if (opt_mat::launch_noncontig(so, lhs.data(), rhs.data(), oo.data(), wso.data(), wo, &sto, nullptr) || sto) return 32;\n"
        "    if (!bit_equal(ob, oo)) return 33;\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    exe = tmp_path / "driver_mat"
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wno-unused-parameter",
            "-Werror",
            "-ffp-contract=off",
            "-I",
            str(tmp_path),
            str(driver),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(exe)], check=True, timeout=15)


def test_affine_cuda_tiled_transpose_and_broadcast_device_parity(
    tmp_path: Path,
) -> None:
    """Execute 32x32 SMEM tiled transposes and specialized broadcasts on real CUDA."""
    import os

    if os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly allocated CUDA device")

    from generativeqc.profiles import find_nvcc
    from generativeqc_compiler.tensor import broadcast, transpose

    nvcc = find_nvcc()
    assert nvcc is not None, "CUDA hardware test requires NVCC"
    launcher = shutil.which("sccache") or shutil.which("ccache")
    assert launcher is not None, "verified compiler cache is required"
    subprocess.run([launcher, "--version"], check=True, capture_output=True)

    o_sp = IndexSpace("o", "occupied", 2)
    v_sp = IndexSpace("v", "virtual", 3)
    b_sp = IndexSpace("b", "batch", 2)
    o0 = Index("o0", o_sp)
    v0, v1 = Index("v0", v_sp), Index("v1", v_sp)
    b0 = Index("b0", b_sp)

    sc = input_tensor("sc", TensorSpec((), role="input"))
    vec_v = input_tensor("vec_v", TensorSpec((v0,), role="input"))
    vec_o = input_tensor("vec_o", TensorSpec((o0,), role="input"))
    mat_ov = input_tensor("mat_ov", TensorSpec((o0, v0), role="input"))
    t3 = input_tensor("t3", TensorSpec((b0, o0, v0), role="input"))
    t4 = input_tensor("t4", TensorSpec((b0, o0, v0, v1), role="input"))

    progs = {
        "tr_2d": Program({"out": transpose(mat_ov, (1, 0))}),
        "tr_3d": Program({"out": transpose(t3, (0, 2, 1))}),
        "tr_4d_nd": Program({"out": transpose(t4, (0, 3, 1, 2))}),
        "tr_4d_inner": Program({"out": transpose(t4, (1, 0, 2, 3))}),
        "bc_scalar": Program({"out": broadcast(sc, (o0, v0), ())}),
        "bc_trail": Program({"out": broadcast(vec_v, (o0, v0), (1,))}),
        "bc_lead": Program({"out": broadcast(vec_o, (o0, v0), (0,))}),
    }
    ext = {"o": "no", "v": "nv", "b": "nb"}
    (tmp_path / "aff_cu.cuh").write_text(
        emit_affine_cuda(progs, namespace="aff_cu", extents=ext),
        encoding="utf-8",
    )
    cu_src = tmp_path / "aff_cu_test.cu"
    cu_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "aff_cu.cuh"

using namespace aff_cu;

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA err %d at %d\n", int(e), __LINE__); return 99; } } while (0)

int main() {
  const std::size_t nb = 3, no = 37, nv = 41;
  const Extents sh{nb, no, nv};
  auto make = [](std::size_t n, double a, double b) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = a * std::sin(double(i + 1) * 0.29) + b;
    return v;
  };
  auto m1 = make(no * nv, 1.2, 0.1);
  auto t3 = make(nb * no * nv, -0.7, 0.3);
  auto t4 = make(nb * no * nv * nv, 0.5, -0.2);
  auto vv = make(nv, 1.5, 0.2);
  auto vo = make(no, -1.1, 0.4);
  double sc_val = 3.25;

  int* d_status = nullptr;
  CK(cudaMalloc(&d_status, sizeof(int)));
  auto check_1in = [&](auto ws_fn, auto launch_fn, const std::vector<double>& h_in,
                       std::size_t out_n, std::vector<double>& h_out) {
    std::size_t wb = 0;
    assert(ws_fn(sh, wb) == cudaSuccess);
    double *d_in = nullptr, *d_out = nullptr, *d_ws = nullptr;
    CK(cudaMalloc(&d_in, h_in.size() * sizeof(double)));
    CK(cudaMalloc(&d_out, out_n * sizeof(double)));
    if (wb) CK(cudaMalloc(&d_ws, wb));
    CK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_status, 0, sizeof(int)));
    CK(launch_fn(sh, d_in, d_out, d_ws, wb, d_status, nullptr));
    CK(cudaDeviceSynchronize());
    int h_st = -1;
    CK(cudaMemcpy(&h_st, d_status, sizeof(int), cudaMemcpyDeviceToHost));
    assert(h_st == 0);
    h_out.resize(out_n);
    CK(cudaMemcpy(h_out.data(), d_out, out_n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_in); cudaFree(d_out); if (d_ws) cudaFree(d_ws);
    return 0;
  };

  std::vector<double> got;
  // 1. 2D 32x32 SMEM tiled transpose (37x41)
  assert(check_1in(workspace_tr_2d, launch_tr_2d, m1, nv * no, got) == 0);
  for (std::size_t i = 0; i < no; ++i)
    for (std::size_t j = 0; j < nv; ++j) assert(got[j * no + i] == m1[i * nv + j]);

  // 2. 3D batched 32x32 SMEM tiled transpose (3x37x41)
  assert(check_1in(workspace_tr_3d, launch_tr_3d, t3, nb * nv * no, got) == 0);
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < nv; ++j)
        assert(got[(b * nv + j) * no + i] == t3[(b * no + i) * nv + j]);

  // 3. 4D N-D 32x32 SMEM tiled transpose (0,3,1,2) & inner-slab (1,0,2,3)
  assert(check_1in(workspace_tr_4d_nd, launch_tr_4d_nd, t4, t4.size(), got) == 0);
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a)
        for (std::size_t c = 0; c < nv; ++c)
          assert(got[((b * nv + c) * no + i) * nv + a] == t4[((b * no + i) * nv + a) * nv + c]);

  assert(check_1in(workspace_tr_4d_inner, launch_tr_4d_inner, t4, t4.size(), got) == 0);
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a)
        for (std::size_t c = 0; c < nv; ++c)
          assert(got[((i * nb + b) * nv + a) * nv + c] == t4[((b * no + i) * nv + a) * nv + c]);

  // 4. Broadcasts: scalar, trailing, leading
  assert(check_1in(workspace_bc_scalar, launch_bc_scalar, {sc_val}, no * nv, got) == 0);
  for (double v : got) assert(v == sc_val);

  assert(check_1in(workspace_bc_trail, launch_bc_trail, vv, no * nv, got) == 0);
  for (std::size_t i = 0; i < no; ++i)
    for (std::size_t j = 0; j < nv; ++j) assert(got[i * nv + j] == vv[j]);

  assert(check_1in(workspace_bc_lead, launch_bc_lead, vo, no * nv, got) == 0);
  for (std::size_t i = 0; i < no; ++i)
    for (std::size_t j = 0; j < nv; ++j) assert(got[i * nv + j] == vo[i]);

  cudaFree(d_status);
  return 0;
}
""",
        encoding="utf-8",
    )
    arch = os.environ.get("GENERATIVEQC_TENSOR_ARCH", "sm_120")
    exe = tmp_path / "aff_cu_test"
    subprocess.run(
        [
            launcher,
            str(nvcc),
            "-std=c++17",
            "-O2",
            f"-arch={arch}",
            "-I",
            str(tmp_path),
            str(cu_src),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=30)
