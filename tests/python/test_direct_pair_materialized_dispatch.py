"""Guard optional pair-derivative dispatch independently of screening purpose."""

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


# Spin, screening purpose and pair/fallback ownership are exercised by the
# compiled, fault-injected dispatcher in test_direct_pair_split_dispatch.py.


def test_force_launch_width_preserves_materialized_component_coverage(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Execute the production selector and cover both dddd AO domains on the host."""
    source = (ROOT / "src/scf/cuda/direct_bounded_fallback.cu").read_text()
    begin = source.index(
        "cudaError_t launch_bounded_direct_shell_quartet_kernel_scaled("
    )
    launch = source.index("  auto launch =", begin)
    body = source.index("{", launch) + 1
    end = source.index("    const auto workspace_bytes =", body)
    # The complete dispatcher seam also checks width before this local selector.
    selector = source[body:end]
    assert "if constexpr (!PairDerivatives)" in selector
    generator = (
        ROOT
        / "python/generativeqc_compiler/integral/direct_pair_materialized_gradient_cuda.py"
    ).read_text()
    assert "constexpr unsigned Slots = 6;" in generator
    assert "slot * detail::kDirectQuartetTileSize + threadIdx.x" in generator
    probe = tmp_path / "force_launch_width.cpp"
    probe.write_text(
        """
#include <cassert>
#include <cstddef>
#include <vector>
struct dim3 { unsigned x, y = 1, z = 1; };
constexpr unsigned kBoundedDirectThreads = 256;
constexpr unsigned kBoundedDirectForceThreads = 128;
template <bool PairDerivatives> dim3 select(dim3 block) {
"""
        + selector
        + """
  return block;
}
int main() {
  assert(select<false>({256}).x == 128);
  assert(select<true>({256}).x == 256);
  for (unsigned width : {64U, 128U, 192U}) {
    assert(select<false>({width}).x == width);
    assert(select<true>({width}).x == width);
  }
  for (dim3 block : {dim3{256, 2, 1}, dim3{256, 1, 2}}) {
    const auto generic = select<false>(block), materialized = select<true>(block);
    assert(generic.x == 256 && generic.y == block.y && generic.z == block.z);
    assert(materialized.x == 256 && materialized.y == block.y && materialized.z == block.z);
  }
  // Same-pair triangular and distinct-pair rectangular Cartesian dddd domains.
  for (std::size_t count : {666U, 1296U}) {
    std::vector<unsigned> visits(count);
    for (unsigned slot = 0; slot < 6; ++slot)
      for (unsigned lane = 0; lane < select<true>({256}).x; ++lane) {
        const auto ordinal = slot * 256U + lane;
        if (ordinal < count) ++visits[ordinal];
      }
    for (unsigned visits_per_component : visits) assert(visits_per_component == 1);
  }
}
"""
    )
    executable = native_cxx.build_executable(
        [probe], tmp_path / "force_launch_width", compile_args=["-std=c++20"]
    )
    subprocess.run([str(executable)], check=True, timeout=30)
