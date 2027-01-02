from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def test_method_layer_has_no_vendor_abi() -> None:
    methods = ROOT / "src/methods"
    for path in methods.glob("*"):
        if not path.is_file():
            continue
        assert "xtbloom" not in path.read_text().lower(), path


def test_retired_runtime_and_external_api_cannot_reenter_production() -> None:
    assert not (ROOT / "src/xtb/gfn2_runtime").exists()
    native = ROOT / "src/xtb/native"
    assert not (native / "include/xtbloom").exists()
    for path in native.rglob("*"):
        if path.suffix not in (".cpp", ".hpp", ".cu", ".cuh", ".h", ".c"):
            continue
        # Copyright and upstream evidence remain; executable identity does not.
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.DOTALL)
        assert not re.search(r"\b(?:xtbloom_|XTBLOOM_|xtbloom::)", code), path
    descriptors = (native / "src/runtime/types.hpp").read_text()
    assert 'extern "C"' not in descriptors
    assert "#define GENERATIVEQC_XTB_API " not in descriptors
    for unused in (
        "context_options_t",
        "request_info_t",
        "workspace_query_t",
        "dlpack_view_t",
    ):
        assert unused not in descriptors
    for retired in (
        "request.hpp",
        "result_owner.hpp",
        "result_owner_cuda.cu",
        "dlpack_layout.hpp",
    ):
        assert not (native / "src/runtime" / retired).exists()
    assert "struct Context {" not in (native / "src/runtime/backend.hpp").read_text()


def test_retired_descriptors_fail_before_staging(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Exercise rejection using deliberately unreadable retired input buffers."""
    import subprocess

    source = tmp_path / "admission.cpp"
    source.write_text(r"""
#include "runtime/molecular_request.hpp"
#include <cassert>
int main() {
  generativeqc_xtb_batch_t batch{};
  generativeqc_xtb_compute_options_t options{};
  batch.batch_size = 1;
  options.model = GENERATIVEQC_XTB_MODEL_GFN2_XTB;
  options.flags = GENERATIVEQC_XTB_COMPUTE_ENERGY | GENERATIVEQC_XTB_COMPUTE_FORCES;
  options.scc_start_mode = GENERATIVEQC_XTB_SCC_START_FRESH;
  std::string error;
  const auto validate = [&] {
    return generativeqc::xtb::detail::validate_molecular_request(batch, options, error);
  };
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  options.flags |= GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  options.flags &= ~GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES;
  const auto original = batch;
  const generativeqc_xtb_const_buffer_t poison{reinterpret_cast<void*>(1), 8,
                                       GENERATIVEQC_XTB_MEMORY_HOST, 0};
  for (auto member : {&generativeqc_xtb_batch_t::cell_matrices,
                      &generativeqc_xtb_batch_t::periodic_axes,
                      &generativeqc_xtb_batch_t::interaction_descriptors,
                      &generativeqc_xtb_batch_t::interaction_payload}) {
    batch.*member = poison;
    assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
    batch = original;
  }
  batch.total_interactions = 1;
  assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
  batch = original;
  // External point-charge and periodic APCE buffers are admitted by the molecular contract.
  batch.total_point_charges = 1;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  batch = original;
  batch.total_charge_response_elements = 1;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  batch = original;
  options.flags |= GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  options.flags &= ~GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES;
  batch.batch_size = 0;
  assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
  batch.batch_size = -1;
  assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
  batch.batch_size = 2;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  batch = original;
  options.scc_start_mode = GENERATIVEQC_XTB_SCC_START_WARM;
  assert(validate() == GENERATIVEQC_XTB_STATUS_SUCCESS);
  options.scc_start_mode = 99;
  assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
  options.scc_start_mode = GENERATIVEQC_XTB_SCC_START_FRESH;
  options.flags |= GENERATIVEQC_XTB_COMPUTE_STRAIN_DERIVATIVES;
  assert(validate() == GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED);
}
""")
    executable = replace(required_native_cxx, base_dir=ROOT).build_executable(
        [source],
        tmp_path / "admission",
        compile_args=[
            "-std=c++17",
            "-I",
            str(ROOT / "src/xtb/native/src"),
        ],
    )
    subprocess.run([str(executable)], check=True)
