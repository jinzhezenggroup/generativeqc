"""ProgramIR-level reverse-mode AD with SolverRegion custom adjoint dispatch.

This module differentiates serial multi-call :class:`ProgramIR` schedules
containing both ordinary provider :class:`PlanCall` nodes and bounded
:class:`SolverRegion` boundaries without ever unrolling solver iterations:

- Each active ordinary ``PlanCall`` must have an explicit :class:`CallAdjointRule`
  declaring its reverse-mode VJP provider, identity, and which forward inputs
  are differentiable.
- Each active ``SolverRegion`` call is bound via :class:`SolverRegionAdjointBinding`
  and dispatched through its registered :class:`RegionDerivative` rule
  (``implicit_vjp`` / ``stationary_vjp`` for order 1, or ``implicit_hvp`` /
  ``stationary_hvp`` for order 2), failing closed when a region has
  ``derivative_policy == "unsupported"`` or lacks the requested rule.
- Multi-consumer buffers automatically emit explicit SSA ``ad.accumulate``
  calls so the output is a 100% valid, SSA-verified :class:`ProgramIR` that
  composes directly with :func:`cleanup_program_ir` and
  :class:`ProgramStoragePlan` / :func:`plan_program_arena`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .program import PlanCall, ProgramBuffer, ProgramIR
from .provenance import canonical_hash
from .solver_region import SolverRegion

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True)
class CallAdjointRule:
    """Explicit reverse-mode VJP rule for one forward ``PlanCall`` boundary."""

    call_name: str
    vjp_provider: str
    vjp_identity: str
    active_reads: tuple[str, ...] | None = None
    saved_reads: tuple[str, ...] | None = None
    saved_writes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty_str(self.call_name, "call_name")
        _nonempty_str(self.vjp_provider, "vjp_provider")
        _nonempty_str(self.vjp_identity, "vjp_identity")
        if self.active_reads is not None:
            object.__setattr__(self, "active_reads", tuple(self.active_reads))
        if self.saved_reads is not None:
            object.__setattr__(self, "saved_reads", tuple(self.saved_reads))
        object.__setattr__(self, "saved_writes", tuple(self.saved_writes))


@dataclass(frozen=True)
class SolverRegionAdjointBinding:
    """Bind a ``PlanCall`` in ``ProgramIR`` to a ``SolverRegion`` custom derivative rule."""

    call_name: str
    region: SolverRegion
    mode: str = "implicit_vjp"
    order: int = 1
    provider: str = "ad.solver_region.implicit_vjp"
    active_reads: tuple[str, ...] | None = None
    saved_reads: tuple[str, ...] | None = None
    saved_writes: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.call_name, "call_name")
        if not isinstance(self.region, SolverRegion):
            raise TypeError("region must be a SolverRegion")
        _nonempty_str(self.provider, "provider")
        # Fail closed immediately if the region lacks the declared derivative rule!
        self.region.derivative_rule(self.mode, order=self.order)
        if self.active_reads is not None:
            object.__setattr__(self, "active_reads", tuple(self.active_reads))
        if self.saved_reads is not None:
            object.__setattr__(self, "saved_reads", tuple(self.saved_reads))
        if self.saved_writes is not None:
            object.__setattr__(self, "saved_writes", tuple(self.saved_writes))


@dataclass(frozen=True)
class ProgramAdResult:
    """Result of differentiating a serial ``ProgramIR``."""

    forward_program: ProgramIR
    reverse_program: ProgramIR
    cotangent_inputs: tuple[str, ...]
    cotangent_outputs: tuple[str, ...]
    dispatched_solver_regions: tuple[str, ...]
    identity: str


def differentiate_program_ir(
    program: ProgramIR,
    *,
    wrt_inputs: Sequence[str],
    seed_outputs: Sequence[str],
    call_rules: Mapping[str, CallAdjointRule] = (),  # type: ignore[assignment]
    solver_regions: Mapping[str, SolverRegionAdjointBinding] = (),  # type: ignore[assignment]
    name: str | None = None,
) -> ProgramAdResult:
    """Differentiate a serial ``ProgramIR`` in reverse mode, preserving SSA invariants.

    Emits a single valid :class:`ProgramIR` containing the needed forward calls
    (or full forward spine for saved activations) followed by reverse-mode VJP
    calls and SSA cotangent accumulations.  Any active call missing a rule or
    binding fails closed with ``ValueError``.
    """
    if not isinstance(program, ProgramIR):
        raise TypeError("differentiate_program_ir requires a ProgramIR")
    rules_map: dict[str, CallAdjointRule] = dict(call_rules)
    regions_map: dict[str, SolverRegionAdjointBinding] = dict(solver_regions)

    overlap = set(rules_map) & set(regions_map)
    if overlap:
        raise ValueError(
            f"call(s) cannot have both CallAdjointRule and SolverRegionAdjointBinding: {sorted(overlap)}"
        )

    wrt = tuple(wrt_inputs)
    seeds = tuple(seed_outputs)
    if not wrt:
        raise ValueError("wrt_inputs must be nonempty")
    if not seeds:
        raise ValueError("seed_outputs must be nonempty")
    if len(set(wrt)) != len(wrt):
        raise ValueError("duplicate buffer in wrt_inputs")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate buffer in seed_outputs")
    if not set(wrt) <= set(program.inputs):
        raise ValueError("wrt_inputs must be declared ProgramIR inputs")
    if not set(seeds) <= set(program.outputs):
        raise ValueError("seed_outputs must be declared ProgramIR outputs")

    buf_by_name = {buf.name: buf for buf in program.buffers}
    call_names = {c.name for c in program.calls}
    for cname in (*rules_map, *regions_map):
        if cname not in call_names:
            raise ValueError(f"adjoint rule/binding references unknown call {cname!r}")

    # Forward reachability from wrt_inputs and backward reachability from seed_outputs.
    depends_on_wrt: set[str] = set(wrt)
    for call in program.calls:
        if any(r in depends_on_wrt for r in call.reads):
            depends_on_wrt.update(call.writes)

    reaches_seed: set[str] = set(seeds)
    for call in reversed(program.calls):
        if any(w in reaches_seed for w in call.writes):
            reaches_seed.update(call.reads)

    active_buffers = depends_on_wrt & reaches_seed
    if not (set(wrt) & active_buffers):
        raise ValueError("no differentiable path connects wrt_inputs to seed_outputs")

    # Build the joint forward + reverse SSA ProgramIR.
    rev_buffers: dict[str, ProgramBuffer] = {buf.name: buf for buf in program.buffers}
    rev_inputs: list[str] = list(program.inputs)
    rev_calls: list[PlanCall] = list(program.calls)

    # Current SSA cotangent buffer name for each primal buffer.
    cotangent_of: dict[str, str] = {}
    cotangent_inputs: list[str] = []
    acc_counter = 0

    def _fresh_bar_buffer(primal_name: str, suffix: str) -> str:
        base = buf_by_name[primal_name]
        bname = f"bar_{primal_name}_{suffix}"
        while bname in rev_buffers:
            bname = f"{bname}_"
        rev_buffers[bname] = replace(base, name=bname)
        return bname

    def _add_cotangent(primal_name: str, contrib_buf: str) -> None:
        nonlocal acc_counter
        prev = cotangent_of.get(primal_name)
        if prev is None:
            cotangent_of[primal_name] = contrib_buf
            return
        acc_counter += 1
        sum_buf = _fresh_bar_buffer(primal_name, f"acc{acc_counter}")
        rev_calls.append(
            PlanCall(
                name=f"ad_acc_{primal_name}_{acc_counter}",
                provider="ad.accumulate",
                identity="generativeqc.ad.accumulate.v1",
                reads=(prev, contrib_buf),
                writes=(sum_buf,),
            )
        )
        cotangent_of[primal_name] = sum_buf

    for out_name in seeds:
        seed_buf_name = f"bar_{out_name}"
        if seed_buf_name in rev_buffers:
            raise ValueError(
                f"seed cotangent name {seed_buf_name!r} collides with existing buffer"
            )
        rev_buffers[seed_buf_name] = replace(buf_by_name[out_name], name=seed_buf_name)
        rev_inputs.append(seed_buf_name)
        cotangent_inputs.append(seed_buf_name)
        cotangent_of[out_name] = seed_buf_name

    dispatched_regions: list[str] = []

    for call in reversed(program.calls):
        active_out_bars = [cotangent_of[w] for w in call.writes if w in cotangent_of]
        if not active_out_bars:
            continue

        if call.name in regions_map:
            binding = regions_map[call.name]
            rule_desc = binding.region.derivative_rule(
                binding.mode, order=binding.order
            )
            active_in = (
                tuple(r for r in call.reads if r in active_buffers)
                if binding.active_reads is None
                else binding.active_reads
            )
            if not active_in:
                continue
            saved_in = (
                tuple(dict.fromkeys(call.reads))
                if binding.saved_reads is None
                else binding.saved_reads
            )
            saved_out = (
                tuple(call.writes)
                if binding.saved_writes is None
                else binding.saved_writes
            )
            vjp_reads = tuple(dict.fromkeys((*saved_in, *saved_out, *active_out_bars)))
            vjp_writes = tuple(
                _fresh_bar_buffer(inp, f"from_{call.name}") for inp in active_in
            )
            rev_calls.append(
                PlanCall(
                    name=f"vjp_{call.name}",
                    provider=binding.provider,
                    identity=f"{binding.region.identity}:{rule_desc.mode}:o{rule_desc.order}:{rule_desc.identity}",
                    reads=vjp_reads,
                    writes=vjp_writes,
                )
            )
            for inp, bar_buf in zip(active_in, vjp_writes, strict=True):
                _add_cotangent(inp, bar_buf)
            dispatched_regions.append(call.name)
            continue

        if call.name not in rules_map:
            raise ValueError(
                f"active call {call.name!r} has no CallAdjointRule or SolverRegionAdjointBinding"
            )
        rule = rules_map[call.name]
        active_in = (
            tuple(r for r in call.reads if r in active_buffers)
            if rule.active_reads is None
            else rule.active_reads
        )
        if not active_in:
            continue
        saved_in = (
            tuple(dict.fromkeys(call.reads))
            if rule.saved_reads is None
            else rule.saved_reads
        )
        vjp_reads = tuple(
            dict.fromkeys((*saved_in, *rule.saved_writes, *active_out_bars))
        )
        vjp_writes = tuple(
            _fresh_bar_buffer(inp, f"from_{call.name}") for inp in active_in
        )
        rev_calls.append(
            PlanCall(
                name=f"vjp_{call.name}",
                provider=rule.vjp_provider,
                identity=rule.vjp_identity,
                reads=vjp_reads,
                writes=vjp_writes,
            )
        )
        for inp, bar_buf in zip(active_in, vjp_writes, strict=True):
            _add_cotangent(inp, bar_buf)

    cotangent_outputs: list[str] = []
    for inp in wrt:
        if inp not in cotangent_of:
            raise ValueError(
                f"requested wrt_input {inp!r} received no cotangent from seed_outputs"
            )
        cotangent_outputs.append(cotangent_of[inp])

    rev_program = ProgramIR(
        name=name or f"{program.name}_vjp",
        buffers=tuple(rev_buffers.values()),
        inputs=tuple(rev_inputs),
        calls=tuple(rev_calls),
        outputs=tuple(cotangent_outputs),
    )

    identity = canonical_hash(
        {
            "schema": "generativeqc.common.program-ad.v1",
            "forward_identity": program.identity,
            "reverse_identity": rev_program.identity,
            "wrt_inputs": list(wrt),
            "seed_outputs": list(seeds),
            "dispatched_solver_regions": dispatched_regions,
        }
    )
    return ProgramAdResult(
        forward_program=program,
        reverse_program=rev_program,
        cotangent_inputs=tuple(cotangent_inputs),
        cotangent_outputs=tuple(cotangent_outputs),
        dispatched_solver_regions=tuple(dispatched_regions),
        identity=identity,
    )
