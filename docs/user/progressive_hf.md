# Deterministic progressive HF

GenerativeQC exposes a bounded two-stage Hartree-Fock controller for using a cheaper
HF calculation only as an initial-state proposal for an explicitly requested
target. The controller never treats the source energy, residual, basis or
provider as the target result.

```python
from generativeqc import Calculator
from generativeqc.accuracy import ObservableTarget, TargetAccuracy
from generativeqc.progressive_controller import (
    ProgressiveBudget,
    TargetProblem,
    make_deterministic_hf_plan,
    run_progressive_hf,
)

atoms = (("H", (0, 0, -0.7)), ("H", (0.1, 0, 0.7)))
accuracy = TargetAccuracy(
    (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
)
source = Calculator(
    basis="sto-3g",
    energy_tolerance=1e-7,
    density_tolerance=1e-6,
    max_iterations=20,
)
target = Calculator(
    basis="def2-svp",
    energy_tolerance=1e-12,
    density_tolerance=1e-10,
    target_accuracy=accuracy,
)

problem = TargetProblem.from_calculator(target, atoms)
plan = make_deterministic_hf_plan(
    problem,
    source,
    target,
    atoms,
    budget=ProgressiveBudget(
        maximum_source_iterations=20,
        maximum_total_iterations=120,
    ),
)
run = run_progressive_hf(plan, source, target, atoms)
print(run.target.energy, run.verification.status)
```

CPU all-electron RHF/UHF initialization with the built-in projection policy uses
the prepared native fleet for source eligibility, overlap preparation, all spin
channels and transactional seed installation. Source densities remain in their
native owner. The operation requires matching ordered nuclei, geometry and
electron/spin state; it does not extrapolate between geometries. A source replay
at moved coordinates can seed a target prepared at those same coordinates.
`execution_owner="native_cpu_fleet"` identifies this transaction, while each
item's `projection_owners` records the shared `native_cpu_system` algorithm.

Only a successful solve whose density was retained grants source eligibility.
Failed or malformed replays revoke eligibility while preserving last-good seeds.
Imported proposals and successful replays with frozen seed updates cannot become
projection sources until a successful result is retained. The target must have
warm starts enabled and no existing seed. With `strict=True`, any rejected item
leaves the whole target unchanged; with `strict=False`, accepted neighbors are
installed together and rejected neighbors remain cold. Target SCF and final
verification still run after initialization.

The SDK exposes `generativeqc_hf_fleet_projection_query_v1` and
`generativeqc_hf_fleet_initialize_cpu_v1` on the same prepared owners. Its optional
coordinate descriptors borrow the target request for the duration of the call.
The query reports a conservative simultaneously-live matrix numeric bound:
projection work, staged densities/coordinates and final physical-validation
scratch. A below-limit failure cannot partially install seeds. Prepared HF
arenas, topology metadata, caller buffers and opaque provider overhead are
separate; this is not an RSS bound. Python presents policy and detached reports
and retains its additional resource preflight. A frontend report-publication
failure clears the fresh target's seeds without changing the source.

Old libraries, custom policies and unsupported backend/model domains retain
explicit preparation compatibility. The native path preflights the entire fleet
before scientific execution; an admitted native error never retries compatibility.

## Immutable target and typed plan

`TargetProblem` snapshots the resolved scientific model, prepared-provider
identity, basis mathematical/source hashes, observable accuracy requirements,
solver tolerances, requested atom count and the final physical-residual gate.
Grid and local-policy identities are explicit fields and must be absent in the
first HF contract. This prevents a later adapter from silently changing those parts
of the target.

`StagePlan` separately records the resolved model, provider, arithmetic policy,
solve tolerance, transfer operation, optional cost estimate, typed error
evidence and allowed successor stages. `DeterministicHFPlan` currently accepts
exactly:

1. an RHF/UHF initialization compatible in geometry, electron count, spin and
   Hamiltonian, followed by metric density projection; and
2. the exact target model/provider with an FP64 final state. `precision="auto"`
   is admitted only when strict refinement is required and later observed.

Different basis or fitted-operator stages are staged warm starts, not a claim of
one continuous homotopy. No orbitals, virtual spaces or correlated amplitudes
are transported by this controller.

## Failure and budget behavior

Stage count, source iterations, total configured iterations, host projection
workspace, optional Fock builds and optional estimated cost have explicit
budgets. A plan whose configured maximum work exceeds its budget is rejected
before execution. Projection and final-verification host work have separate
bounds. For the all-electron CPU Direct/DF audit with no additional preliminary
guess reservation, native capacity gates the full HF provider inventory and the
audit matrices together before constructing the Fock owner. Older libraries,
other domains, and targets with additional reservations keep the front-end
resource preflight. The full HF inventory is a conservative bound, not a
measured process or driver-memory peak. An unavailable inventory fails closed.
Exhausting the budget returns `budget_exhausted` without the verification Fock
rebuild.

For built-in `Calculator` pairs on CPU or CUDA without external
`ResourceBudget` leases, `run_progressive_hf` and `projected_singlepoint`
execute source preparation, source SCF, target preparation, density projection,
target SCF, target density retention, reverse-order batch/context cleanup, and
(for `run_progressive_hf`) the independent fixed-density physical residual
audit (including CPU scalar ECP and CUDA Fock providers) inside one native
transaction (`native-v3-cpu` or `native-v3-cuda`). Custom calculator extensions
and external-lease workflows retain the synchronous callback protocol.
Failed source work remains in the execution record and total work count.
The shared native `generativeqc_hf_plan_query_v1` policy checks source/target
convergence ordering, configured iteration limits and optional estimated cost
before execution. Equality meets a budget. Calculator-built plans use the
selected target library; standalone typed plans use the first configured
library. Python retains graph/model/evidence validation and diagnostic text.
Bounded integer inputs require the current native planning protocol. A missing
library/protocol, native refusal or invalid receipt never selects another image
or retries a Python policy. Integer metadata outside the fixed-width ABI retains
explicit Python arithmetic. This query does not establish final convergence or accuracy.

Diagnostics separately report source/target setup and execution, projection,
final verification and context cleanup, while `total_seconds` covers the complete
endpoint.

A failed source solve or rejected/out-of-budget projection skips the proposal
and executes the unchanged target from its ordinary cold guess. The target stage
is never replaced by a source result. Target failure is returned in
`FinalVerification`; the public runner does not manufacture convergence by
relaxing tolerances.

## Final verification

`FinalVerification` checks the actual resolved target identity, prepared-provider
identity, basis mathematical/source hashes, native success/convergence,
energy/density gates, physical SCF residual, requested energy/force capabilities,
effective final FP64 arithmetic and complete execution budgets.

The shared native `generativeqc_hf_verify_final_v1` policy owns scalar acceptance,
strict-cleanup requirements and budget precedence. A running controller uses its
selected target library; standalone verification uses the first configured
library. Python validates typed identities and observable array shape and
presents the native decision. Bounded integer inputs require the current native
verification protocol; missing support and native errors never trigger another
verifier or library search. Python integer metadata outside the fixed-width ABI
retains explicit verification without truncation. This metadata policy does not rebuild the
physical target or certify an empirical accuracy estimate.

A force capability is established only by a finite, real numerical array with
shape exactly `(TargetProblem.atom_count, 3)`. Empty, partial, extra-atom,
complex or nonnumeric arrays fail closed as an omitted requested observable.

Legacy HF results do not export the optional public physical-residual field. The
controller therefore performs one explicit fixed-density rebuild with the exact
target basis, direct/DF operator, screening, metric and arithmetic policy. It
records the Fock execution identity, density/overlap hashes, RMS and maximum
`FDS-SDF`, and fixed-density energy agreement. This audit is included in target
time and counts as one target Fock build; its failure makes target verification
fail closed. It is a state audit, not an observable-error certificate.

For all-electron CPU RHF/UHF Direct/DF inputs within the native through-g domain,
the fixed-density audit uses one native scope for preparation, Fock construction,
overlap, residual reduction and cleanup. Its additive C ABI exposes a capacity
query and transactional execution for SDK callers. The existing complete HF
resource preflight remains an additional frontend gate; native execution also
checks the conservative numeric envelope before constructing a provider. This
does not establish complete allocator/provider/RSS accounting.

The native receipt keeps the maximum and RMS distinct, counts one physical Fock
build, and binds the density/overlap bytes and versioned operator/execution
identity. It creates no AO-grid packing owner. Missing protocols, non-CPU and
unsupported metadata domains retain explicit compatibility; an admitted native
failure never retries Python or changes the requested model or budget.

Final disposition distinguishes:

- `verified`: exact target gates passed and an independent assessment has
  status `observed_met`;
- `unverified`: the exact target is established, but observable accuracy has no
  independent reference audit;
- `unmet`: a target identity, state, arithmetic, observable or accuracy gate
  failed; and
- `budget_exhausted`: actual work exceeded a bound or a requested work counter
  was unavailable.

`target_established=True` therefore does not imply that an energy or force error
target is certified. A small SCF residual cannot stand in for observable error
evidence. See the [architecture decision](../../.agents/notes/implemented/architecture/2026-09-22-progressive-hf-target-boundary.md)
for the rationale and adapter boundary.

## Bounded adaptive stage/source selection

For workflows that evaluate an ordered candidate source schedule (zero to four
coarse-to-fine HF bases) before the exact target, GenerativeQC exposes
`AdaptiveHFPolicy`, `AdaptiveHFPlan`, `make_adaptive_hf_plan`, and
`run_adaptive_progressive_hf`, backed by the single-call native transaction
`generativeqc_progressive_hf_execute_adaptive_v1`:

```python
from generativeqc import Calculator
from generativeqc.accuracy import ObservableTarget, TargetAccuracy
from generativeqc.progressive_controller import (
    AdaptiveHFPolicy,
    ProgressiveBudget,
    TargetProblem,
    make_adaptive_hf_plan,
    run_adaptive_progressive_hf,
)

atoms = (("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.43, 1.11)), ("H", (0.0, -1.43, 1.11)))
accuracy = TargetAccuracy(
    (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
)
coarse = Calculator(basis="sto-3g", density_fitting="cpu", max_iterations=25, energy_tolerance=1e-7, density_tolerance=1e-6)
medium = Calculator(basis="def2-svp", density_fitting="cpu", max_iterations=30, energy_tolerance=1e-8, density_tolerance=1e-7)
target = Calculator(
    basis="def2-tzvp",
    density_fitting="cpu",
    max_iterations=100,
    energy_tolerance=1e-12,
    density_tolerance=1e-10,
    target_accuracy=accuracy,
)

problem = TargetProblem.from_calculator(target, atoms, physical_residual_tolerance=1e-8)
plan = make_adaptive_hf_plan(
    problem,
    [coarse, medium],
    target,
    atoms,
    budget=ProgressiveBudget(maximum_stages=5, maximum_verification_host_bytes=4 << 30),
    policy=AdaptiveHFPolicy(),
)
run = run_adaptive_progressive_hf(plan, [coarse, medium], target, atoms)
print(run.decision, run.reason, run.selected_source_index, run.verification.target_established)
```

Before running any source SCF, the native controller evaluates:

- **Tiny-target and cost-ratio admission:** skips staging cleanly
  (`decision="target_only"`) when the target AO count is below
  `minimum_target_ao` or no candidate source meets
  `maximum_source_cost_fraction` (using explicit `estimated_cost_units` when
  provided or operator-scaling proxies $N_{\mathrm{ao}}^2 N_{\mathrm{aux}}$ for
  DF and $N_{\mathrm{ao}}^4$ for Direct HF).
- **Measured overlap and estimator conditioning:** computes the AO overlap
  metric condition number $\kappa(S) = \lambda_{\max}/\lambda_{\min}$ on CPU
  under the projection host budget and validates any non-observed
  `ErrorEvidence.condition_estimate` against `maximum_condition_estimate`. Poor
  conditioning fails closed to strict cold target execution
  (`decision="fallback_target_only"`).
- **Budget headroom:** preserves `reserved_target_iterations` (plus audit Fock
  build when enabled) against `maximum_total_iterations`,
  `maximum_total_fock_builds`, and `maximum_estimated_cost_units`.
- **Hysteretic stop vs. promote:** across multi-stage candidate lists, an
  inactive controller promotes from stage $k$ to $k+1$ only when the normalized
  error or measured target-projection residual ratio exceeds `enter_ratio`
  ($> 1$), and an active promotion continues until the ratio drops to or below
  `release_ratio` ($< 1$).

At most two prepared HF fleets are live simultaneously, every prepared owner is
destroyed before the independent fixed-density physical residual audit runs, and
all executed source work (including failed or rejected stages) remains recorded
in `executions`, `diagnostics["sources"]`, and `verification.total_fock_builds`.
Staging never relaxes final target convergence or verification. See the
[adaptive progressive HF architecture note](../../.agents/notes/implemented/architecture/2026-12-12-adaptive-progressive-hf-controller.md)
for design rationale and held-out CPU endpoint evidence.
