# Decision: Bound CUDA KS ERI staging by the lease, not a fixed tile size

Status: implemented
Date: 2026-11-30

The full- and long-range CUDA KS sources rejected a tile ceiling above 512 MiB
before learning whether there were any values to stage. The ceiling is an upper
bound, not an allocation request. Rejecting a well-formed ceiling prevented
complete energy and force evaluation even when the source fit comfortably.

Keep the default and the positive FP64-alignment checks. Derive the RAM-tier
reservation from the existing RHF response rule: each of the host and complete
allowances keeps at least half its capacity for values and descriptors, while
both device tiles also fit live device headroom. Bound the hint before charging
staging, so even the largest aligned `size_t` cannot wrap that reservation or
leave nothing for pageable ERIs. The provider still fits whole buckets and
sizes the actual allocation to their inventory. Disk-only staging already
bounds the hint against its own allowances and reuses a RAM staging owner when
one exists.

Simply removing the validation would still allow an oversized hint to starve
the RAM tier before the provider could shrink it. Do not replace these budgets
with unlimited staging, evict admitted GPU buckets, or change the exact Direct
fallback on optional allocation refusal.

On RTX 5090, paired complete water PBE0 and WB97M-V energy/force runs exercised
both pageable and disk tiers. The 1 GiB hint failed before the change and fit
after it; the largest FP64-aligned 64-bit hint produced the same admitted
capacity as 1 GiB. A non-aligned hint still failed. Against accepted baseline
runs with 4 KiB tiles, the maximum deviations were 4.3e-14 Ha and 1.7e-14 Ha/Bohr,
with identical SCF/Fock counts and 201,240 bytes of cached values per tier.
