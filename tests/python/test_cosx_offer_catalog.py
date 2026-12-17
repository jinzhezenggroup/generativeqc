"""Keep COSX native gates and historical receipts compatible with real offers."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from _cc_owner_test_support import compile_owner
from generativeqc_compiler.dft.cosx_contraction import emit_cosx_contractions

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / "benchmarks/results/cosx-contractions-1884"


def generated_catalogs() -> list[list[dict[str, str]]]:
    """Read identities from actual generated declarations, not copied fixtures."""
    source = emit_cosx_contractions()
    result = []
    for name in ("projection", "accumulation", "esp_application"):
        block = source.split(f"{name}_candidates{{{{", 1)[1].split("\n}};", 1)[0]
        fields = [
            re.findall(r'"([^"]*)"', line)
            for line in block.splitlines()
            if line.startswith('{"')
        ]
        result.append([{"identity": f[0], "provider": f[4]} for f in fields])
    return result


def test_native_gate_accepts_actual_generated_catalog(tmp_path: Path) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    generated = emit_cosx_contractions().replace(
        '"tensor/cuda_contraction_sites.cuh"', '"tensor/contraction_sites.hpp"'
    )
    # Preserve real descriptors and candidate types; exclude only CUDA owner
    # preparation. This checks the native assertion block, not GPU execution.
    generated = generated.split("using Prepared =", 1)[0] + "}\n"
    (tmp_path / "cosx_descriptors.hpp").write_text(generated)
    native = (ROOT / "tests/native/cosx_contraction_cases.cuh").read_text()
    checks = re.findall(
        r"(const bool library = route < 8.*?)(?=\s+const auto calls =)",
        native,
        re.DOTALL,
    )
    assert len(checks) == 1
    source = tmp_path / "catalog.cpp"
    source.write_text(
        r"""
#include "cosx_descriptors.hpp"
#include <algorithm>
#include <iostream>
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
namespace cosx_lowering = generativeqc::dft::cosx_lowering;
int main() {
  const struct { int contraction_device=0, compute_major=12, runtime_version=12090; } info;
  for (unsigned route=0; route<10; ++route) {
    const unsigned mask=route<8?route:7;
    for (unsigned slot=0; slot<6; ++slot) {
      const auto descriptor=slot>=4?cosx_lowering::esp_application(3,7):slot%2?cosx_lowering::accumulation(3,7):cosx_lowering::projection(3,7);
      generativeqc::tensor::ContractionSiteDiagnostic good{descriptor.resolved, {}};
      good.offer_count=descriptor.candidates.size();
      std::copy(descriptor.candidates.begin(),descriptor.candidates.end(),good.offers.begin());
      good.selected=route<8&&(mask&(1U<<(slot<4?slot%2:2)))?0:1;
      if(good.selected==1) good.offers[0].rejection="unqualified or unavailable";
      good.candidate=good.offers[good.selected];
      for (std::size_t i=2;i<good.offer_count;++i) good.offers[i].rejection="unqualified optional";
      auto accepts=[&](const auto& site) {
        try { CHECKS return true; } catch(const std::exception&) { return false; }
      };
      if (!accepts(good)) { std::cerr<<"real generated catalog rejected"; return 1; }
      auto bad=good; bad.selected=bad.offer_count;
      if(accepts(bad)) return 2;
      bad=good; bad.offers[good.offer_count-1].provider="unknown";
      if(accepts(bad)) return 3;
      bad=good; bad.offers[good.offer_count-1].identity=bad.offers[0].identity;
      if(accepts(bad)) return 4;
      bad=good; bad.offers[good.offer_count-1].rejection={};
      if(accepts(bad)) return 5;
      bad=good; bad.offers[good.selected].rejection="rejected selected offer";
      if(accepts(bad)) return 6;
    }
  }
}
""".replace("CHECKS", checks[0])
    )
    binary = tmp_path / "catalog"
    compile_owner(compiler, tmp_path, [source], binary)
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
