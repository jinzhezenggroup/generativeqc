"""Unit tests for tools/check_native_safety_invariants.py."""

from __future__ import annotations

import pathlib

from tools import check_native_safety_invariants as checker


def test_nan_max_abs_detection_and_exclusions() -> None:
    unsafe = """
    double residual = 0.0;
    for (double v : values) {
      residual = std::max(residual, std::abs(v));
    }
    """
    findings = checker.scan_source("src/example/foo.cpp", unsafe)
    assert [f.rule for f in findings] == ["nan-max-abs"]

    wrapped_with_useless_post_check = """
    double residual = 0.0;
    for (double v : values) {
      residual =
          std::max(residual, std::abs(v));
    }
    if (!std::isfinite(residual) || residual > 1e-7) throw std::runtime_error("bad");
    """
    wrapped_findings = checker.scan_source(
        "src/example/foo.cpp", wrapped_with_useless_post_check
    )
    assert [f.rule for f in wrapped_findings] == ["nan-max-abs"]

    safe_isfinite = """
    double residual = 0.0;
    for (double v : values) {
      if (!std::isfinite(v)) throw std::runtime_error("nan");
      residual = std::max(residual, std::abs(v));
    }
    """
    assert checker.scan_source("src/example/foo.cpp", safe_isfinite) == []

    safe_primitive = """
    double residual = core::finite_max_abs(values);
    """
    assert checker.scan_source("src/example/foo.cpp", safe_primitive) == []

    commented = """
    // residual = std::max(residual, std::abs(v));
    /* residual = std::max(residual, std::abs(v)); */
    """
    assert checker.scan_source("src/example/foo.cpp", commented) == []


def test_gmres_default_budget_detection() -> None:
    unsafe = """
    void solve() {
      response::GmresOptions opts;
      opts.absolute_tolerance = 1e-11;
      prepare_response(prob, opts);
    }
    """
    findings = checker.scan_source("src/example/bar.cpp", unsafe)
    assert [f.rule for f in findings] == ["gmres-default-budget"]

    safe_explicit = """
    void solve(std::size_t budget) {
      response::GmresOptions opts;
      opts.max_workspace_bytes = budget;
      prepare_response(prob, opts);
    }
    """
    assert checker.scan_source("src/example/bar.cpp", safe_explicit) == []

    safe_factory = """
    void solve(std::size_t budget) {
      auto opts = response::gmres_options_for_budget(budget, 1e-11);
      prepare_response(prob, opts);
    }
    """
    assert checker.scan_source("src/example/bar.cpp", safe_factory) == []

    safe_fluent = """
    void solve(std::size_t budget) {
      response::GmresOptions opts;
      opts.with_budget(budget);
    }
    """
    assert checker.scan_source("src/example/bar.cpp", safe_fluent) == []


def test_undrained_cuda_async_stack_copy_detection() -> None:
    unsafe = """
    void run(cudaStream_t stream, const int* dev_status) {
      int status = 0;
      cudaMemcpyAsync(&status, dev_status, sizeof(int), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
    }
    """
    findings = checker.scan_source("src/example/baz.cu", unsafe)
    assert [f.rule for f in findings] == ["undrained-cuda-async-stack-copy"]

    safe_guard = """
    void run(cudaStream_t stream, const int* dev_status) {
      int status = 0;
      runtime::CudaStreamDrainGuard drain(stream, true);
      cudaMemcpyAsync(&status, dev_status, sizeof(int), cudaMemcpyDeviceToHost, stream);
      drain.drain();
    }
    """
    assert checker.scan_source("src/example/baz.cu", safe_guard) == []

    safe_scope = """
    void run(cudaStream_t stream, const int* dev_status) {
      int status = 0;
      runtime::CudaAsyncCopyScope copies(stream);
      copies.copy_d2h_scalar(status, dev_status);
      copies.sync();
    }
    """
    assert checker.scan_source("src/example/baz.cu", safe_scope) == []


def test_ratchet_blocks_regressions_and_allows_burn_down() -> None:
    baseline = {"nan-max-abs": {"src/a.cpp": 2}}
    same = [
        checker.Finding("nan-max-abs", "src/a.cpp", 10, "x"),
        checker.Finding("nan-max-abs", "src/a.cpp", 20, "y"),
    ]
    errors, notes = checker.evaluate_ratchet(same, baseline)
    assert errors == [] and notes == []

    reduced = [checker.Finding("nan-max-abs", "src/a.cpp", 10, "x")]
    errors, notes = checker.evaluate_ratchet(reduced, baseline)
    assert errors == [] and len(notes) == 1
    tight_errors, _ = checker.evaluate_ratchet(reduced, baseline, check_tight=True)
    assert len(tight_errors) == 1

    regressed = same + [checker.Finding("nan-max-abs", "src/a.cpp", 30, "z")]
    errors, _ = checker.evaluate_ratchet(regressed, baseline)
    assert len(errors) == 1

    new_file = same + [checker.Finding("nan-max-abs", "src/new.cpp", 5, "w")]
    errors, _ = checker.evaluate_ratchet(new_file, baseline)
    assert len(errors) == 1


def test_repository_passes_native_safety_invariants() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    assert checker.main(["--root", str(repo_root)]) == 0
