# Benchmarks

Use maintained runners for new measurements and `results/` for reviewed evidence.
Write each run to a new directory under `.artifacts/benchmarks/`; output into
`results/` is rejected. Publication is a separate review step governed by the
[evidence retention policy](../docs/maintainer/evidence_retention.md).

| Task | Maintained entry points |
| --- | --- |
| Public DFT/HF comparisons | `readme_defaults.py`, `compare_gpu4pyscf.py`, `compare_df_direct_endpoint.py` |
| CPU endpoint and linear algebra sweeps | `cpu_hf_high_l.py`, `cpu_linalg_sweep.py`, `native_cpu_ks_force_endpoint.py` |
| Correlated/CBS endpoints | `ccsdt_cbs_endpoint.py`, `df_cbs_qm7_endpoint.py`, `ccsdt_prepared_endpoint.py` |
| Prepared execution and cache behavior | `prepared_lifecycle.py`, `runtime_cache_state.py` |
| Native DFT force endpoints | `native_dft_force_endpoint.py`, `native_dft_force_audit.py`, `native_dft_force_science_audit.py` |
| PBE broken-symmetry dissociation qualification (CPU) | `pbe_h2_dissociation.py` |
| Direct and fitted water Hessian vs GPU4PySCF | `water_hessian_gpu4pyscf.py` |
| Qualification and publication | `readme_defaults_qualification.py`, `../tools/evidence.py` |

The [combined #3064/#3065 RTX 5090 cohort](results/readme-rtx5090-composed-20261111/README.md)
retains every endpoint timing and recorded oracle error. Replay its compact
summary and figures with `python -m benchmarks.readme_defaults_summary --help`.
The [preceding RHF-only cohort](results/readme-rtx5090-20261111/README.md)
remains separately source-matched; its timings do not enter the new figures.

For the convergence-matched Direct HF default and explicit strict override, see the
[native MO-gradient setting](../docs/user/application_precision.md).
It changes only the native owner; leave GPU4PySCF's settings unchanged.
Historical opt-in measurements remain a separate source-matched cohort.
Retain the complete population and unchanged independent observable gates;
do not replace selected slow points in the existing strict cohort.

Read the selected runner's `--help` and its protocol before measuring. Use finite
Slurm allocations for all real GPU work and preserve scheduler device visibility.
An old source-matched timing is not evidence for a new checkout.

For the water Hessian, compare stock timings within the same Slurm allocation
on the same device. When stock Direct CPKS leaves an observable residual, pass
the input-matched residual-audited receipt with `compare --accuracy-reference`.
It supplies the numerical oracle only; the reported baseline runtime and stock
matrix discrepancy still come from unmodified GPU4PySCF.

## PBE H₂ dissociation

With the native CPU library, the Python `stability` extra, and PySCF 2.14.0
(Libxc 7.0.0), run from the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=python \
  python -m benchmarks.pbe_h2_dissociation \
  --output .artifacts/benchmarks/pbe-h2-dissociation/receipt.json
```

The runner compares RKS and nominal-singlet UKS with independent PySCF E,
reconverged finite-difference forces on the same moving quadrature, and ⟨S²⟩.
It requires refusal when the closed-shell control is submitted as the seed for
the broken branch. It then starts that branch independently, checks stable root
continuation between its four frames, and gates force-integrated energy changes.
The JSON records each branch and the refused transition separately. This is a
PBE/STO-3G H₂ qualification, not a general reaction dataset, hybrid UKS
stability, a QZ* qualification, or a performance benchmark.

## Historical experiments

Closed experiment drivers, copies of measured scripts, source patches and raw
diagnostics have a different lifetime from maintained runners. Permanent
test-consumed numerical inputs belong under `tests/reference_data/`, never under
`benchmarks/results/`. Retired unreferenced campaign summaries are indexed in
[`history/INDEX.md`](history/INDEX.md) with offline Git-history recovery commands.
The [granularity migration](results/retention-granularity-20261024/README.md),
the [2026-12-14 checkout slimming snapshot](results/retention-checkout-20261214/README.md),
the [tombstone consolidation snapshot](results/retention-tombstones-20261214/README.md),
and the [Phase 3 convergence snapshot](results/retention-checkout-20261214-phase3/README.md)
record retired paths with a published master commit, original byte lengths and
SHA-256.
It also lists the retired issue-specific entry points; restore their source-era
snapshot to use them. There is no implicit Git fetch or external artifact service.

Consolidated campaigns retain all their JSON measurements as JSON **values** in
`measurements.json.xz`, with one authenticated storage manifest. Every number and
string token and array order is preserved, including failed/negative runs. Small
decisions and readable reports remain alongside them. Inspect without history:

```bash
python tools/inspect_retained_benchmarks.py benchmarks/results/issue382-packed-df
python tools/inspect_retained_benchmarks.py benchmarks/results/issue382-packed-df \
  final/384-clean.json --output .artifacts/benchmarks/384-clean.json
```

The logical record path is the original path inside that campaign, including its
original compression suffix. Extraction writes JSON, preserving its tokens; use
the history recovery tool for original formatting/compression or old scripts.
Collections are a migration format for reviewed historical records, not permission
to commit new raw run bundles. Current numerical fixtures remain directly
available to their ordinary offline tests.
