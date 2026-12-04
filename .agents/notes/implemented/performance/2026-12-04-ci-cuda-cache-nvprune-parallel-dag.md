# Decision: Split CUDA fast/release compiler caches, enable `nvprune` in CI, and parallelize master CLI builds

Status: implemented
Date: 2026-12-04

## Problem

An audit of `master` and `merge_group` CI runs in December 2026 identified three coupled bottlenecks affecting CI wall time, cache hit rate, and native CLI binary size:

1. **Combined 5 GiB CUDA ccache thrashing and repository cache-quota eviction**:
   - `cuda-compile` (`--Ofast-compile=max` / `GENERATIVEQC_CUDA_FAST_COMPILE=ON`) and `native-cli-artifact` (release `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`) previously shared a single `ccache-linux-cuda-v4-12.9-sm120-*` namespace with `CCACHE_MAXSIZE=5G`.
   - Combined fast + release objects exceeded 5 GiB (`5.0 / 5.0 GB (100.0%)` in ccache stats), causing cross-mode eviction on every master build (`native-cli-artifact` ran a 6–10 minute `Seed fast CUDA CI objects in the shared cache` step and still evicted release objects, driving cold-like 48–60 minute CLI builds).
   - Simultaneously, GitHub Actions repository cache usage sat at `10.69 / 10.74 GB` (99.5% of the 10 GiB quota): `ccache-linux-cuda-v4` (4.93 GB), `ccache-wheel-v3` (2.97 GB), and 13 per-PR `ccache-python-probes-v2` shards (1.82 GB) completely evicted `ccache-linux-cpu-v4` (0 entries remaining).
2. **Serialized master/tag DAG**:
   - `native-cli-artifact` declared `needs: cuda-compile` solely to consume `publish_cache_snapshot` and a same-run `cuda-ccache-handoff` delta, forcing master/tag pushes to wait for `cuda-compile` before starting the release CLI build.
3. **Unpruned relocatable CUDA archives (`nvprune` absent in CI)**:
   - `cmake/GenerativeQCCudaArchive.cmake` already supports `nvprune --no-relocatable-elf` on all four device-linked static archives (`generativeqc_gfn2_cuda`, `generativeqc_direct_native`, `generativeqc_native_stationary`, `generativeqc_stationary_force_device`), but `cuda-nvprune-12-9` (61 KB deb) was omitted from CI apt installation. Every CI build logged `nvprune unavailable; retaining complete CUDA archive`, leaving resolved `__nv_relfatbin` payloads in `generativeqc` (664 MB `.tar.gz`).

## Decision

1. **Disjoint fast and release CUDA ccache namespaces with zstd level 6**:
   - Split CUDA ccache into `ccache-linux-cuda-fast-v1-12.9-sm120-*` (owned by `cuda-compile`, restored by `cuda-compile` and `fast`-tier PR/merge-queue CLI builds) and `ccache-linux-cuda-release-v1-12.9-sm120-*` (owned by `native-cli-artifact`, restored by `release`-tier CLI builds), each capped at `CCACHE_MAXSIZE: 3G` with `CCACHE_COMPRESSIONLEVEL: "6"` across all CI ccache jobs.
   - Keep `ccache-linux-cuda-v4-12.9-sm120-` as a fallback restore-key for warm transition without cold compilation.
   - Mirror each master cache independently (`cuda-ccache-fast-master-12.9-sm120-v1` from `cuda-compile`, `cuda-ccache-master-12.9-sm120-v3` from `native-cli-artifact`) and retain both in `master-cache-cleanup` (keeping 2 newest trusted snapshots per family).
2. **Parallel master/tag DAG with preserved release qualification**:
   - Remove `needs: cuda-compile` from `native-cli-artifact` (now `needs: merge_queue_liveness`), removing the redundant `Seed fast CUDA CI objects in the shared cache` step and `cuda-ccache-handoff` transport.
   - Gate `native-cli-release` and `master-cache-cleanup` on `needs: [cuda-compile, native-cli-artifact]` with both results required to be `success`, preserving identical release qualification before publishing any tagged binary.
3. **Install `cuda-nvprune-12-9` in CUDA CI jobs**:
   - Install `cuda-nvprune-12-9` alongside `cuda-nvcc-12-9` and verify `/usr/local/cuda-12.9/bin/nvprune --version` in `cuda-compile`, `cuda-resources`, `cuda-direct-aot`, and native CLI package builds so `generativeqc_cuda_host_archive()` prunes resolved relocatable ELF images automatically.
4. **Stop per-PR Python probe cache writes**:
   - Restrict `Inspect native Python probe cache` and `Save native Python probes` in `python` to `schedule` and `workflow_dispatch` runs so PRs restore master probe caches read-only without flooding the 10 GiB repository cache quota.

## Rejected alternatives

- **Raising `CCACHE_MAXSIZE` above 5G in a single combined cache**: Impossible under GitHub Actions' 10 GiB repository cache cap because one >6 GiB entry plus wheel and CPU caches guarantees immediate LRU eviction.
- **Disabling `cuda-compile` on tagged releases**: Rejected; `native-cli-release` must continue requiring both `cuda-compile` and `native-cli-artifact` to succeed.
- **Running `ccache --evict-older-than 7d` before compilation**: Rejected; pre-build eviction would delete valid untouched objects before cache hits refresh their recency. Post-build pruning (after compilation, before saving) preserves every hit/written object.

## Invariants

- Fast (`--Ofast-compile=max`) and release (`GENERATIVEQC_CUDA_FAST_COMPILE=OFF`) CUDA ccache namespaces remain disjoint; neither job may populate or evict the other's objects.
- PR and merge-group runs never write to master compiler caches (`~/.cache/ccache`) or shared Python probe caches; PR-private fast/CLI deltas remain isolated and bounded.
- Tagged CLI publication (`native-cli-release`) requires both `cuda-compile` and `native-cli-artifact` to succeed.
- `nvprune` runs only on already device-linked archives via `cmake/GenerativeQCCudaArchive.cmake` without altering kernel code generation, launch bounds, or numerical outputs.

## Evidence

- Pre-change GitHub Actions telemetry (`master` & `merge_group` runs):
  - Repo cache usage: `10.69 / 10.74 GB` (`ccache-linux-cuda-v4` 4.93 GB, `ccache-wheel-v3` 2.97 GB, `ccache-python-probes-v2` 1.82 GB, `ccache-linux-cpu-v4` 0 B).
  - `native-cli-artifact` ccache stats: `Cache size: 5.0 / 5.0 GB (100.0%)`, 6–10 min spent re-seeding fast CUDA objects inside the CLI job.
  - `native-cli-artifact` configure log: `-- nvprune unavailable; retaining complete CUDA archive` on all 4 device-linked archives; packaged CLI tarball = 664 MB.
- Contract test suite (`tests/python/test_ci_*.py`, `tests/python/test_native_cli_*.py`, `tests/python/test_producer_schedule_ci.py`): verified all workflow scheduling, isolation, cleanup, release-gate, and snapshot-refresh invariants.

## Consequences

- Master push critical path drops by the entire duration of `cuda-compile` plus the removed 6–10 minute fast-seed step inside `native-cli-artifact`.
- Each CUDA ccache sits comfortably below 3 GiB (and further compressed with zstd level 6), restoring room inside GitHub's 10 GiB quota for `ccache-linux-cpu-v4` and `ccache-wheel-v3`.
- Packaged native CLI executable and tarball shrink substantially once `nvprune` removes resolved `__nv_relfatbin` copies.

## Revisit when

- GitHub increases repository Actions cache quotas or adds tiered remote ccache storage.
- The fast or release CUDA working set individually approaches 3 GiB compressed.

## References

- `.github/workflows/ci.yml`
- `tools/ci_cli_ccache_snapshot.py`
- `cmake/GenerativeQCCudaArchive.cmake`
- `tests/python/test_ci_cuda_cache_handoff.py`
- `tests/python/test_ci_cache_lifecycle.py`
- `tests/python/test_native_cli_workflow.py`
