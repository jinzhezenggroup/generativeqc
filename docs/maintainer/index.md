# Maintainer Guide

Find the checks and evidence required to qualify a change. Published runs are
in the [benchmark archive](../../benchmarks/results/README.md); recorded design
decisions live under `.agents/notes/`.

## Validate a change

```{toctree}
:maxdepth: 1
:caption: Validate a change

validation
array_api_conformance
oh_uhf_comparison
```

## Scientific qualification

```{toctree}
:maxdepth: 1
:caption: Scientific qualification

application_precision_qualification
df_frozen_precision
dft_mp_v1_contract
f_shell_validation
hybrid_cuda_acceptance
ccsdt_cpu_bundle_qualification
pbe0_xc_tile_qualification
xc_equal_spin_qualification
stationary_large_domain_qualification
gfn2_mixer_endpoint_qualification
```

## Measure performance

```{toctree}
:maxdepth: 1
:caption: Measure performance

performance_engineering
production_default_comparison
paper_cold3_collection
gfn2_density_work_diagnostics
cpu_autotuning
evidence_retention
```

## Inspect runtime ownership and capacity

```{toctree}
:maxdepth: 1
:caption: Runtime ownership and capacity

cuda_ownership
../cuda_ownership/README
resource_planning
ks_resource_plans
generated_cuda_host_api
runtime_compilation
vendor_boundaries
source_work_audit
hot_loop_allocation_disposition
replay_allocation_receipts
native_structured_materialization
residency_receipts
producer_work_receipts
```

## Maintain project documentation and data

```{toctree}
:maxdepth: 1
:caption: Project documentation and data

generated-files
../libxc_bulk_import
../libxc_maple_coverage
roadmap
```
