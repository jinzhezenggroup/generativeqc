# Decision: Share reversed DF derivative CUDA units

Status: implemented
Date: 2026-11-29

## Decision

Emit 50 CUDA translation units for the 80 logical orbital-s/p/d/f and
auxiliary-through-g classes. For `A < B`, ordered dense dispatch swaps the
shell/signature views and reverses each dense adjoint load. Canonical
derivative slots scatter to the corresponding views' atom IDs. Keep policy
selection, launch traversal and work labels in logical order. In particular,
the current untuned reverse classes must not inherit the canonical class's
Rys selection. Folded dense and packed execution still visit only `A >= B`.

## Alternatives

Do not drop one ordered half or fold its weights inside the ordered path:
those weights are independently supplied, and folding changes the work and
reduction order. Sharing the device entry also avoids allocating a second
adjoint or transposing an AO panel. Per-class lowering and resource bounds
remain independent across classes that are not orbital reversals.

## Prototype evidence

The matched CUDA 12.9 `sm_120` prototype relink removed 116,522,432 bytes
from the shared library; standalone `pigz -6` output fell by 28,427,638 bytes.
The 30 removed fatbins from a historical three-architecture build compressed
to 99,921,040 bytes independently. That is a sizing estimate, not an actual
wheel delta: surviving kernels change too, and wheel compression and packaging
need to be measured on matching artifacts.

On the same RTX 5090, independent native CUDA tests passed Coulomb and LR
with asymmetric ordered weights, clipped panels and grouped/packet execution.
A separate 180-case canonical polynomial/derivative check against
PySCF/libcint had maximum absolute error `4.44e-13`. These checks do not
assume bitwise identity when polynomial centers exchange roles.

On 96 atoms (PBE/STO-3G, DF force, shell/panel/packet), the energy was
unchanged and the maximum force difference was `1.71e-13 Eh/bohr`. Peak
sampled VRAM was 1,566 MiB in both builds. Ordered full cold/warm endpoints
were 4.451/0.605 s before and 4.302/0.606 s after; folded dense was
4.333/0.528 s before and 4.220/0.520 s after. Full kept 4,096,000 shell
triples, 64,387,224 primitive products and 11,239,424 public adjoint loads;
folded work likewise matched its own baseline. These samples check for a
regression, not a speedup claim.

Six-atom PBE dense Hessians completed with unchanged DF output and at most
`1.07e-14 Eh/bohr²` Direct difference, identical response work and matched
sampled peaks (DF 2,896 MiB, Direct 4,680 MiB). The 96-atom DF baseline did
not complete within six minutes; the baseline HVP rejected its XC/VV10
workspace request. A 96-atom Direct run was stopped without a matched result.
Neither large Hessian is qualified by this experiment.

## Matched wheel evidence

On 2026-11-30, the repaired `manylinux_2_28_x86_64` wheel went from
2,430,268,526 bytes at `7c593374e54df1f91ae60c1e711ad95c1001bc24` to
2,329,995,221 bytes at `3b0335e7e1c42120b3cdd64b605f8ec44ef16dc1`:
**100,273,305 bytes smaller (95.63 MiB, 4.13%)**. Both builds used the
same CUDA 12.9 manylinux image and full `80;90-real;120-real` matrix,
portable plus `sm_120` AOT profiles, and verified ccache launchers.
Both repaired wheels passed the CI payload and CUDA-linkage audit.

Repaired wheel SHA-256, baseline then candidate:

```text
d2efa64d5c9b9b35e00d1ebe850b75e2ce83cdd5914c934b3aa98075ba17dc19
f37fbfd635c828af5883df92d44dcb599da602c1444bfb17e997ddbe766dcb7c
```

Separate installs on the RTX 5090 (Slurm job 12516) ran CUDA PBE-RKS
DF energy and forces for water with spherical def2-SVP orbital and
auxiliary bases and a level-0 Treutler grid. Both `full` and `symmetric`
shell-pair routes passed the independent PySCF energy and force gates
(`2e-8 Eh` and `3e-7 Eh/bohr`), with observed errors at most `1.43e-14 Eh`
and `3.63e-12 Eh/bohr`. Within each route the wheels had identical energy,
forces within `1.78e-15 Eh/bohr`, and exactly matching per-class work:
1,728 shell tasks / 10,648 primitive products for `full` and 936 / 5,984
for `symmetric`. Reverse angular classes appeared only in `full`. This
qualifies the installed `sm_120` endpoints, not runtime on `sm_80` or
`sm_90`, and makes no new performance or Hessian claim.

## Revisit when

Recheck ordered-versus-folded parity and resource limits if a reverse class
gains a Rys policy or a new precision/storage variant. Remeasure the repaired
wheel delta if the architecture matrix or packing changes.
