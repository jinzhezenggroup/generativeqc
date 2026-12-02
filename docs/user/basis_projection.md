# Cross-basis HF initialization

GenerativeQC can solve a source HF calculation, project its occupied density into a
different AO basis, and converge the actual target Hamiltonian. Projection is
explicit and opt-in. It does not change the target basis, electron count, spin,
integrals or convergence criteria, and a converged source is never reported as
a converged target.

```python
from generativeqc import Calculator, projected_singlepoint

atoms = [("H", (0, 0, -0.7)), ("H", (0.1, 0, 0.7))]  # Bohr
source = Calculator(basis="sto-3g")
target = Calculator(basis="def2-svp")
run = projected_singlepoint(target, source, atoms)
print(run.target.energy, run.target.forces)
print(run.diagnostics["total_seconds"])
```

`ProgressiveResult` owns the source/target result records, timing/projection
diagnostics and an immutable copy of the final target density. Source solve,
projection, target setup, target execution and full elapsed time are recorded
separately. The source endpoint currently also computes forces; that cost is
included even though projection consumes its retained density.

## Metric contract

The native CPU `cross_overlap(target, source, atoms)` adapter evaluates the
rectangular matrix `S_ts[mu_target, nu_source]`. Each side independently uses its
normalized contracted Cartesian or real-spherical s/p/d/f basis. The evaluator
shares the independent Gaussian overlap recurrence and sparse AO expansions
with the existing integral oracle. It writes only the requested rectangle,
without a combined-basis square matrix, ERIs or nuclear derivative tensors.
Raw diagnostics may provide independent `source_atoms`; prepared initialization
requires the same current geometry and ordered nuclei.

For metric-orthonormal source occupied columns `C_s`, projection computes

```
P = S_tt^+ S_ts C_s
G = P^T S_tt P
C_t = P G^(-1/2)
D_t = occupation * C_t C_t^T
```

`project_occupied` accepts this matrix contract directly. `occupation=2`
produces an RHF density. UHF projects alpha and beta independently with
`occupation=1`, including empty spin channels. Arbitrary real occupied rotations
and phases leave the projected density unchanged. Matrix-only entry points
validate the numerical state; the prepared interface additionally validates
the nuclei, core treatment, electron count, spin and model provenance.

The standalone `project_occupied` and `project_density` helpers take
`maximum_host_bytes` (default 12 GiB) and check dense numeric workspace before
FP64 staging or eigensolves. The quote covers both square metrics and the
rectangular cross overlap. Without an explicit `ProjectionPolicy`, there is no
fixed per-metric AO ceiling. The workspace budget excludes caller-owned inputs,
Python/allocator overhead and provider-internal storage.

`project_density` reconstructs occupied orbitals by diagonalizing
`S_ss^(1/2) D_s S_ss^(1/2)` in the retained source metric space. Its eigenvalues
must match the declared 0/2 or 0/1 occupations. Fractional occupations, wrong
electron counts, non-Hermitian densities and unsupported discarded metric
components are rejected. No virtual orbitals are invented or transported, and
correlated amplitudes are outside this interface.

Passing `ProjectionPolicy()` explicitly also limits each metric to 4096 AOs.
The policy defaults to a relative spectral threshold of `1e-10`, numerical
validation tolerance `1e-7` and maximum projection residual `0.5`. Prepared
fleet initialization uses its host budget by default and applies any AO limit
the caller explicitly supplies. Eigenvalues at or below the relative threshold
times the largest value are discarded reproducibly. The projection residual is
`sqrt(max(0, 1-lambda_min(G)))`: the worst occupied direction's lost norm before
reorthonormalization. Diagnostics also record source/target ranks, minimum
projected norm, normal-equation residual, metric orthogonality, electron trace
and metric idempotency. Lost occupied rank rejects the entire item's proposal.
Projection does not extend the target SCF provider's conditioning capabilities.

## Shared native transport

With the additive installed protocol available, plain `ProjectionPolicy` calls
use the same C++ occupied transport as native initial-guess consumers. The
native owner validates metric spectra, source purity and occupied rank,
reconstructs pure densities, and produces all numerical diagnostics. Python
retains shape/finite conversion, immutable presentation and explicit compatibility
for library-free calls, custom policies/scalars and integers outside the native range.
A selected-library load, missing protocol, ABI or native execution failure never
retries Python projection science. Custom compatibility is not advertised as
native execution.
Each detached proposal exposes its actual `execution_owner` (`native_cpu` or
`python_compatibility`); prepared item reports preserve these per-spin values
in `projection_owners`. Library availability alone is not execution provenance.

The installed C/C++ entry points are
`generativeqc_basis_projection_query_v1` and
`generativeqc_basis_project_cpu_v1`; see the [native API](../reference/native_api.md).
The shape-only query reads no numerical arrays. Execution admits the reported
numeric working capacity before reading arrays, then publishes detached buffers
only after every scientific gate succeeds. A zero native workspace limit is
unbounded. Caller arrays, metadata, allocator and provider-internal retained
overhead are separate: this numeric declaration is not a complete physical
allocation or RSS bound. Prepared initialization consumes this native numeric
subplan before admitting projection; library-free/custom domains retain the
explicit portable subplan. An eligible same-library CPU prepared fleet requires
its current system/fleet projection protocol. Surrounding fleet/provider budgets
remain separate.

The original native initial-guess entry preserves its own historical relative
Gram cutoff and roundoff residual snapping. Explicit controls select the public
basis policy's absolute Gram cutoff and unsnapped diagnostic, without copying
the projection equations or using a reference eigensolver for the new native
production route. Projection still does not own progressive stage execution,
target convergence or physical model authentication.

## Prepared batches and fallback

```python
with source.prepare_batch([atoms]) as small, target.prepare_batch([atoms]) as large:
    small.execute(strict=True)
    report = large.initialize_from(small, strict=False)
    result = large.execute(strict=True)
```

The fleets must have matching item counts and the same RHF/UHF method. Each item
must retain identical ordered nuclei, charge, spin populations, core treatment
and source-density geometry. All-electron/ECP changes are not inferred; ECP
execution remains unsupported. Basis sets may be non-nested and use different
representations. Source and target may use different conventional/DF
approximations, since the target always rebuilds its own operators.

The target must be fresh or have its warm starts explicitly cleared. All
accepted densities are staged and validated before transactional native seed
installation. `strict=True` rejects the whole initialization before mutation
when any item is invalid. With `strict=False`, a failed/missing source, excessive
projection loss or incompatible per-item state leaves that item cold while
valid neighbors retain their projected seeds. Native warm-start safeguards
retry the ordinary cold guess after target stagnation. No failed source's older
retained density can silently substitute for its current failed result.

An accepted proposal has `target_verification="pending_execute"`. Target
execution records its actual status, residuals, energy, iterations and seed
origin (`basis_projection`, `cold`, or `cold_fallback`). A projected seed cannot
be saved as a converged target checkpoint before a successful target solve has
replaced it. Loading another checkpoint supersedes the corresponding projection
origin. Changed target geometries subsequently use the normal prepared-plan
invalidation and warm-density safeguards.

Overlap and metric projection are explicit host setup operations, including
when source/target calculations select CUDA. Source and target solve placement
is retained in their results. This is not a device-resident basis projection,
and it does not add DFT or complex/ROHF state transfer.

## Bounds, counters and validation

`maximum_host_bytes` defaults to 256 MiB for projection's dense numeric
workspace and staged seed copies. A conservative bound is checked before
allocating overlaps and eigensolver operands. Existing target `ResourcePlan`
headroom is checked separately. Source/target HF arenas and implementation-owned
BLAS/Python allocator overhead are outside this numeric workspace bound.
`cross_overlap` separately limits the rectangular output with `maximum_bytes`.

`BatchItemResult.fock_builds` exposes the existing CPU counter of physical Fock
evaluations, including final rebuilds; a joint UHF alpha/beta evaluation counts
once. The additive native query leaves the existing result descriptor ABI
unchanged. CUDA, unexecuted items and incompletely counted warm-to-cold retries
report unavailable (`None`), rather than inferring builds from iterations.

Pinned PySCF 2.14.0/libcint fixtures cover all Cartesian/spherical combinations,
independent geometries and unsorted s/p/d/f shell ownership. Complete RHF/UHF
direct/DF target energy, force and density references are stored in
`tests/data/basis_projection_reference.json`. CI reads these without PySCF;
regeneration uses:

```bash
PYTHONPATH=python:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python tools/generate_projection_references.py
PYTHONPATH=python:. GENERATIVEQC_LIBRARY=$PWD/build/libgenerativeqc.so \
  python -m pytest tests/python/test_basis_projection.py \
  tests/python/test_cross_overlap.py tests/python/test_progressive_hf.py -q
```

GPU endpoint tests require an explicit finite Slurm allocation:

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:10:00 bash -lc 'PYTHONPATH=python:. \
  GENERATIVEQC_LIBRARY=$PWD/build-cuda/libgenerativeqc.so GENERATIVEQC_PROJECTION_CUDA_TEST=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/python/test_basis_projection_cuda.py -q'
```

`benchmarks/basis_projection_gate.py` compares the full source+projection+target
workflow with target-only cold and unchanged-geometry warm baselines using five
interleaved pairs. It retains every timing, stage cost, final energy/force/density,
residual, iteration count and available physical Fock count. It flags different
target densities/energies/forces and records signed energy differences instead
of counting another SCF root as an equivalent speedup. Per-iteration histories
are not exported by this public solver and are explicitly marked unavailable.
No default promotion follows from reduced target-stage iterations alone.

For a migration/revision comparison, use
`benchmarks/basis_projection_revision_endpoint.py` with each revision's archived
Python source and matching installed `GENERATIVEQC_LIBRARY`. Run the same frozen
runner on one CPU with one BLAS/OpenMP thread, preserving first use, warmups and
all samples. It times calculator construction, both prepared lifetimes, source
SCF, projection, target SCF/forces, detached output copies and cleanup. Original
and moved RHF/UHF Direct/DF cases retain model/policy diagnostics, density,
energy/forces, convergence and observed iterations/Fock work. Optional `--molecule
lih` or `--molecule water` adds multicenter coverage. Compare each complete
endpoint median with its matching master using the 1.05 non-regression gate;
reduced projection time alone is not acceptance. First use shares the process
and compiler cache and must not be labeled compiler-cold. Raw receipts belong
in ignored artifact storage, not the reviewed result tree.

## Measured total cost

The [archived reports](../../benchmarks/results/basis-projection-rtx5090/validation-summary.json)
record Release builds on an AMD EPYC 7K62 and NVIDIA RTX 5090 with CUDA 12.9.86.
Slurm job 9077 passed 13 native checks, five enabled CUDA projection cases and
41 CUDA checkpoint regressions. The CUDA projection cases cover Direct/DF
RHF/UHF and a three-item prepared batch with a changed geometry. CPU reference
tests additionally cover diffuse near-duplicate Gaussian conditioning and
independent target densities, energies and forces.

Median milliseconds from five interleaved pairs follow. Each pair is
`target-only baseline / full source+projection+target`. The warm baseline keeps
its converged target plan; the candidate always pays for a fresh source solve.

| Device | Transfer | Cold baseline / full | Warm baseline / full |
| --- | --- | ---: | ---: |
| CPU | RHF STO-3G → def2-SVP | 732.856 / 745.885 | 724.022 / 736.281 |
| CPU | UHF STO-3G → def2-SVP | 716.419 / 727.265 | 715.767 / 726.692 |
| CPU | RHF STO-3G → STO-3G | 10.193 / 21.757 | 9.945 / 21.636 |
| CPU | RHF def2-SVP → STO-3G | 10.173 / 722.383 | 9.835 / 722.883 |
| CUDA | RHF STO-3G → def2-SVP | 41.061 / 43.646 | 26.081 / 42.877 |
| CUDA | UHF STO-3G → def2-SVP | 34.634 / 45.775 | 26.552 / 44.970 |
| CUDA | RHF STO-3G → STO-3G | 4.477 / 10.092 | 1.754 / 9.982 |
| CUDA | RHF def2-SVP → STO-3G | 4.687 / 47.230 | 1.757 / 47.169 |

All final target states agree with their cold baselines within the recorded
energy/force/density gates. This comparison does not establish global HF
stability. CPU small-to-large RHF reduces target Fock builds from 11 to 8, but
the complete workflow costs more. None of these cases demonstrates an overall
speedup; projection remains an explicit initialization option. The shared
performance assessor's `not-run` status means its promotion gate was not met;
the raw timings and executed validation are retained in every report.

Reproduce a report by selecting `--device cpu` or running the CUDA command
inside the same finite Slurm allocation used for the tests:

```bash
PYTHONPATH=python:. GENERATIVEQC_LIBRARY=$PWD/build/libgenerativeqc.so \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/basis_projection_gate.py --device cpu \
  --case h2-rhf-small-large --repeats 5 --output projection-cpu.json
```

The archive includes the exact GPU execution script, source and binary hashes,
fixture provenance and all eight reports. CPU and CUDA benchmark libraries
share source identity `460a6b09c3d470f7638fe6a3a8e92498d6ccaf29c3aac28d3f4fa03dbd0f5baa`.
