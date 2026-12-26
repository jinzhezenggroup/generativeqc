#!/usr/bin/env python3
"""Deterministically partition CTest targets into balanced CI shards.

CTest runs native C++ test executables via ``ctest --test-dir <dir>``.  Running
all 190+ CPU tests on a single 4-vCPU runner creates a ~30-minute critical path
dominated by a handful of large DLPNO/F12 test binaries.  This helper queries
CTest's authoritative ``--show-only=json-v1`` inventory, partitions all
registered tests into ``N`` disjoint shards using greedy Longest-Processing-Time
(LPT) bin-packing over measured heavyweight durations, and invokes ``ctest``
only for the selected shard.

Fail-closed invariants:
- Every registered CTest target belongs to exactly one shard in ``1..N``.
- Unknown or newly added tests are automatically assigned (default weight 1.0s)
  without requiring manual registration here.
- When ``--shards 1`` is selected (for example during scheduled coverage runs),
  all tests execute directly without regex filtering.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# Measured GCC Release execution weights (seconds) for the slowest CTest
# binaries, used solely to balance wall time across shards.  Test selection
# completeness never depends on this table: every CTest target reported by
# `ctest --show-only=json-v1` is assigned regardless of whether it appears here.
HEAVY_TEST_WEIGHTS_SECONDS: dict[str, float] = {
    "generativeqc_smooth_dlpno_sparse_scaling_tests": 549.0,
    "generativeqc_qmmm_embedding_probe": 511.0,
    "generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests": 403.0,
    "generativeqc_dlpno_ccsd_t_heldout_tests": 278.0,
    "generativeqc_smooth_dlpno_phase4_uhf_tests": 262.0,
    "generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests": 195.0,
    "generativeqc_smooth_dlpno_phase1_tests": 164.0,
    "generativeqc_smooth_dlpno_phase3_tests": 161.0,
    "generativeqc_f12_3203_3204_tests": 123.0,
    "generativeqc_dlpno_ccsd_t_tests": 121.0,
    "generativeqc_smooth_dlpno_local_f12_uhf_tests": 98.0,
    "generativeqc_smooth_dlpno_audit_calibration_tests": 97.0,
    "generativeqc_f12_3588_part3_track_d_tests": 84.0,
    "generativeqc_periodic_pbe_rks_cpu_tests": 76.0,
    "generativeqc_smooth_dlpno_phase4_focal_tests": 50.0,
    "generativeqc_smooth_dlpno_audit_crossings_tests": 49.0,
    "generativeqc_smooth_dlpno_phase2_tests": 45.0,
    "generativeqc_cli_runtime_contract": 38.0,
    "generativeqc_smooth_dlpno_3621_m1b_tests": 37.0,
    "generativeqc_ecp_gaussian_tests": 35.0,
    "generativeqc_smooth_dlpno_local_f12_tests": 32.0,
    "generativeqc_f12_3530_tests": 31.0,
    "generativeqc_cli_saddle_contract": 31.0,
    "generativeqc_f12_3529_tests": 30.0,
    "generativeqc_f12_3588_part6_sec43_forces_tests": 27.0,
    "generativeqc_spherical_eri_projection_tests": 19.0,
    "generativeqc_smooth_dlpno_sparse_crossings_tests": 18.0,
    "generativeqc_f12_3602_part1_contract_tplus_abi_tests": 18.0,
    "generativeqc_f12_3199_3200_forces_tests": 16.0,
    "generativeqc_ks_host_hessian_tests": 15.0,
    "generativeqc_ks_host_hessian_frontend_parity": 15.0,
    "generativeqc_f12_3602_part4_scaling_tests": 15.0,
    "generativeqc_f12_3588_part4_focal_tests": 15.0,
    "generativeqc_cli_methodir_codegen": 15.0,
    "generativeqc_cli_hessian_contract": 12.0,
    "generativeqc_ecp_direction_tests": 11.0,
    "generativeqc_dft_integral_sources_tests": 10.0,
}

DEFAULT_TEST_WEIGHT_SECONDS = 1.0


def discover_ctest_names(test_dir: Path) -> list[str]:
    """Return every registered CTest name from ``ctest --show-only=json-v1``."""
    proc = subprocess.run(
        ["ctest", "--test-dir", str(test_dir), "--show-only=json-v1"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    tests = payload.get("tests")
    if not isinstance(tests, list) or not tests:
        raise RuntimeError(f"No CTest targets discovered in {test_dir}")
    names: list[str] = []
    seen: set[str] = set()
    for entry in tests:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise RuntimeError(f"Malformed CTest inventory entry: {entry!r}")
        if name in seen:
            raise RuntimeError(f"Duplicate CTest target name: {name!r}")
        seen.add(name)
        names.append(name)
    return names


def partition_tests(
    names: Sequence[str],
    num_shards: int,
    *,
    weights: dict[str, float] | None = None,
) -> list[list[str]]:
    """Partition ``names`` into ``num_shards`` LPT-balanced disjoint lists.

    Tests are ordered by descending estimated duration (breaking ties
    lexicographically) and greedily placed onto the currently lightest shard
    (breaking ties by lowest shard index).  Within each shard, tests are kept in
    descending weight order so CTest starts the slowest binaries immediately at
    ``t=0`` rather than stranding them at the tail.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    weight_map = HEAVY_TEST_WEIGHTS_SECONDS if weights is None else weights
    ordered = sorted(
        names,
        key=lambda n: (-float(weight_map.get(n, DEFAULT_TEST_WEIGHT_SECONDS)), n),
    )
    buckets: list[list[str]] = [[] for _ in range(num_shards)]
    loads = [0.0 for _ in range(num_shards)]
    for name in ordered:
        # Pick the shard with minimum accumulated weight (lowest index on ties).
        idx = min(range(num_shards), key=lambda i: (loads[i], i))
        buckets[idx].append(name)
        loads[idx] += float(weight_map.get(name, DEFAULT_TEST_WEIGHT_SECONDS))
    return buckets


def build_exact_regex(names: Sequence[str]) -> str:
    """Build a CTest ``--tests-regex`` matching exactly the given test names."""
    if not names:
        raise ValueError("Cannot build CTest regex for an empty test shard")
    escaped = "|".join(re.escape(name) for name in names)
    return f"^({escaped})$"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for executing a single balanced CTest shard."""
    parser = argparse.ArgumentParser(
        description="Run a deterministic, load-balanced shard of CTest targets."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("build"),
        help="CMake build directory containing CTestTestfile.cmake (default: build).",
    )
    parser.add_argument(
        "--shards",
        type=int,
        required=True,
        help="Total number of shards (>= 1).",
    )
    parser.add_argument(
        "--shard",
        type=int,
        required=True,
        help="1-based shard index to execute (1 <= shard <= shards).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=2,
        help="CTest --parallel worker count (default: 2).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected test list and command without running CTest.",
    )
    args = parser.parse_args(argv)

    if args.shards < 1 or not (1 <= args.shard <= args.shards):
        parser.error(
            f"--shard must satisfy 1 <= shard <= shards (got shard={args.shard}, shards={args.shards})"
        )
    if args.parallel < 1:
        parser.error(f"--parallel must be >= 1, got {args.parallel}")

    base_cmd = [
        "ctest",
        "--test-dir",
        str(args.test_dir),
        "--output-on-failure",
        "--parallel",
        str(args.parallel),
    ]

    if args.shards == 1:
        cmd = base_cmd
        print(f"Running full unsharded CTest suite: {' '.join(cmd)}", flush=True)
    else:
        all_names = discover_ctest_names(args.test_dir)
        buckets = partition_tests(all_names, args.shards)
        selected = buckets[args.shard - 1]
        est_load = sum(
            HEAVY_TEST_WEIGHTS_SECONDS.get(name, DEFAULT_TEST_WEIGHT_SECONDS)
            for name in selected
        )
        print(
            f"CTest shard {args.shard}/{args.shards}: selected {len(selected)}/{len(all_names)} "
            f"tests (estimated CPU weight {est_load:.0f}s).",
            flush=True,
        )
        if not selected:
            print("No tests assigned to this shard; exiting cleanly.", flush=True)
            return 0
        cmd = [*base_cmd, "--tests-regex", build_exact_regex(selected)]

    if args.dry_run:
        print("DRY RUN:", cmd)
        return 0

    completed = subprocess.run(cmd, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
