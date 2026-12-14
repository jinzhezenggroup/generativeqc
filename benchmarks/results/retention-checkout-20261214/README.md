# Historical benchmark checkout snapshot (2026-12-14)

Source snapshot: `952e0525ffe1c29f524f9c01df9ea2db1c1599b4` (published `master`).

This checkout slimming retires 3,386 historical benchmark payloads
(78,351,196 bytes; 74.72 MiB) under
`benchmarks/results/` and 25 unreferenced one-off
experiment scripts under `benchmarks/` from the current working tree while
preserving exact offline recovery from existing ancestor Git objects.
**No GitHub Release, new tag, release asset, external archive or publishing
workflow is created or authorized.** Git history is not rewritten.

## What remains in the checkout

- All existing `retention-*` recovery snapshots and their offline verification
  coverage.
- Every campaign's top-level `README.md` summary so documentation, manifests
  and historical notes keep readable local context.
- Every exact file referenced by `python/`, `src/`, `manifests/`, `tools/`,
  `docs/`, `README.md`, and live benchmark runners.
- All active scientific/numerical fixtures, live paper/README replay datasets,
  and runtime/compiler/CUDA test suites.

## Retired unreferenced experiment scripts

- `benchmarks/benchmark_ecp_schedule.py`
- `benchmarks/benchmark_native_rks_density.py`
- `benchmarks/benchmark_rccsd_native.py`
- `benchmarks/benchmark_rccsdt_phases.py`
- `benchmarks/benchmark_tensor_graph.py`
- `benchmarks/ccsdt_degenerate_oracle.py`
- `benchmarks/compare_df_exchange.py`
- `benchmarks/correlated_reference_plan_reuse.py`
- `benchmarks/cpu_ao_endpoint.py`
- `benchmarks/cpu_wb97mv_endpoint.py`
- `benchmarks/df_endpoint_memory.py`
- `benchmarks/df_screening_extended.py`
- `benchmarks/df_shared_source.py`
- `benchmarks/df_value_endpoint.py`
- `benchmarks/dft_becke_qualification.py`
- `benchmarks/h100_current_cohort.py`
- `benchmarks/h100_db36_final_cohort.py`
- `benchmarks/h100_db36_profile_cohort.py`
- `benchmarks/h100_db36_safety_cohort.py`
- `benchmarks/h100_final_cohort.py`
- `benchmarks/h100_production_cohort.py`
- `benchmarks/h100_public_guards.py`
- `benchmarks/ks_xc_tile_qualification.py`
- `benchmarks/one_electron_gradient_contract.py`
- `benchmarks/tensor_cutensor_opportunities.py`

## Offline recovery

`snapshot.manifest.json` (`generativeqc.compressed-manifest.v1` wrapping
`snapshot.manifest.json.xz`) binds every retired path with its exact original
byte count and SHA-256 at `952e0525ffe1c29f524f9c01df9ea2db1c1599b4`. Restore all files or a single path
offline using `tools/restore_retained_evidence.py`:

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-checkout-20261214/snapshot.manifest.json \
  --output .artifacts/retention-checkout-20261214

python tools/restore_retained_evidence.py \
  --manifest benchmarks/results/retention-checkout-20261214/snapshot.manifest.json \
  benchmarks/results/t1x-wb97x-h100-20261208/summary.json
```

In a shallow clone missing `952e0525ffe1c29f524f9c01df9ea2db1c1599b4`, fetch that commit explicitly first
(`git fetch origin 952e0525ffe1c29f524f9c01df9ea2db1c1599b4`) before running the offline restoration helper.
