# Decision: tie CUDA stack backing to live Direct work

Status: implemented
Date: 2026-12-03

## Problem

In [#3503](https://github.com/jinzhezenggroup/generativeqc/issues/3503),
one Transition1x geometry refuses the automatic long-range fit under CUDA
ωB97M-V DF. Its exact long-range force grows the H100 driver stack limit to
43,936 B per thread. After the geometry, the process still holds 11,646 MiB
versus 668 MiB before the fallback. The energy-only fallback also retains its
explicit request, leaving a 16,896 B reported limit and 4,636 MiB in use.

## Decision and invariants

Record the initial context limit on first use of the registry for each CUDA
device. Prepared Direct Coulomb and HF Direct/reference plans hold explicit
stack leases until their streams have drained. A lease raises the limit only
when the request exceeds it. Release can lower the limit to the maximum of
the first observed limit and every surviving lease. CUDA may round this
requested limit up.

Direct preparation observes the baseline before its Schwarz-bounds launch.
The linked sm90 through-d bounds kernel itself needs 16,896 B. Reading the
baseline only when the generated lease first acquires would treat this growth
as permanent, including on energy-only calculations.

The resident and host-result consumers of the exact long-range force take a
snapshot immediately before launch. When the stream has drained, they can
restore the maximum of that snapshot, the device baseline, and the largest
live lease. This includes leases acquired while the force was running. A
best-effort cleanup failure is reported without throwing. The existing
allocation fallback still handles an out-of-memory error on an explicit raise.

This supersedes the prohibition on lowering the shared context stack limit in
[through-d stack headroom](2026-10-23-through-d-stack-headroom.md) and
[through-d range force call graph](2026-10-23-through-d-range-force-call-graph.md).
Another plan's live explicit request remains a floor. A later launch can
regrow the backing automatically. CUDA's limit setter may wait for preceding
device work. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html)

## Evidence and cost

The issue's sm90 resource dump attributes growth to the 43,928 B linked stack
of the through-d long-range force entry. In its diagnostic, a post-structure
lower took about 10 ms and reduced process memory from 11,640 to 578 MiB. The
next exact fallback regrew the limit and reproduced the original energy to
2.5e-14 Eh. This change keeps the existing kernel specialization and resource
requests. Direct streams can pay for repeated growth and release as geometry
owners retire. [#3503 diagnostic](https://github.com/jinzhezenggroup/generativeqc/issues/3503)

A source-matched H100 diagnostic at sm90 with CUDA 12.9 compared base
`2a72c310e` with the implementation at `373058464`. For spherical ωB97M-V
DF at Treutler L3, frame 1941 ended at 1,664 B and 738 MiB with the fix.
The base retained 43,936 B and 11,636 MiB. The energy-only comparison ended
at 1,136 B and 568 MiB with the fix, down from 16,896 B and 4,632 MiB.
The 108 linked bounded shell entries retained their stack sizes.

In three alternating repetitions with fresh process caches and one thread,
the Direct median steady-structure endpoint cost was +46.1 ms on
`C2H2N4/rxn0834` (65 matched pairs) and +56.7 ms on `C6H12O/rxn5941`
(66 matched pairs). The paired estimates require equal SCF iterations and
Fock builds. One `rxn0834` pair differed in work and remains in the process
totals. Both Direct streams went from 19,602 MiB to 610 MiB after each
structure. The endpoint cost includes the stream drain, lowering and later
growth.

## Revisit when

Requalify the affected endpoints when a new GPU or recurrence changes linked
stack requirements, or when repeated driver allocation materially affects
Direct workloads. The optional allocation and higher-angular fallback
contracts still apply.
