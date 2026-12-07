# Addendum 17 merge checkpoint

A [#3580](https://github.com/jinzhezenggroup/generativeqc/pull/3580)
merged at 09:45:14Z as `3b8432d65537aaefea3e825a826fd68dd48c36d5`.
Its approved changes tie the erf request to completed full-rank
primary admission, keep the published selection accurate on refusal,
count successful fused exact LR once and clear stale readback on a
fallible begin. Tests cover both refusal modes, independent promotion
and the new readback. The qz fixture updates preserve the original
assertions. The three full qz workflow partitions passed at the final
A head. [A changes and tests](A-ADDENDUM17.md) · [Merge readback](A-merged.json)

C′ [#3582](https://github.com/jinzhezenggroup/generativeqc/pull/3582)
is open at `88e71e21874a1b77c2220064f2ca5aaeaec6181e`. The only
post-rebase changes are test fixtures for the XC layout accessor and
a native test of batch-launcher exclusion. The approved head passed
all three qz workflow partitions and all three required hosted
checks. The hosted GCC retry passed on the same commit after the
initial job hit the 30-minute limit. GitHub's squash queue reports
`UNMERGEABLE`. [C′ validation](C-ADDENDUM17.md) · [Queue readback](C-queue-overlap.json)

Fetched master `60b7dbeab0381f0e1976b9970a03000199aa4d44` contains #3584 and #3586.
The read-only merge simulation against actual master exits 1 with
content conflicts in `src/dft/cuda_xc.cpp` and
`src/dft/ks_tile_policy.hpp`. The simulation does not modify either
worktree. [Exact command and error](C-master-conflict.json)

- #3584 broadens high-precision resident-AO admission to the
  previously ineligible RSH path. It removes the mandatory batch
  arena, lowers the grid floor to 65,536, and can replace recurring
  four-jet AO evaluation with resident reads on the controls.
  All 42 earlier calls recorded zero resident bytes. Their
  projected AO tables meet the new grid threshold and 6 GiB ceiling.
  Live allowance and allocation still decide whether they are resident.
  C's force tile checks live headroom after this preparation. Retaining
  both implementations would put C onto this different timed path.
- #3586 admits staged incremental ordered DIIS at 32 AOs instead
  of 512. This is a second upstream timed-path change within the
  control envelope. We did not measure it on the qualified stack.
- #3584 also adds a low-FP64 8,192-point descent. The existing
  compiler profile still rejects indexed FP64 Vxc on low-FP64
  hardware. A conflict resolution must preserve that hardware guard
  and keep C's explicit and automatic tile selection distinct.

This is the §4 selection and timed-path checkpoint. C′ is unchanged.
B′ stays at `3e8dc193c59c39d3f68d8c5031890c04e51269ee` and has
no PR. The final-stack touched-path comparison and 42-call device
check are pending the rest of the merge sequence. No GPU work,
entry gate or measure run started.
