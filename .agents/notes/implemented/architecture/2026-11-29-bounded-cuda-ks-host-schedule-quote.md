# Decision: Quote bounded CUDA KS schedule storage, not logical quartets

Status: implemented
Date: 2026-11-29

The frozen water96 Direct PBE0 resource quote modeled 11,191,902,709,824
host bytes. The main contributor was a 2 KiB allowance for every ordered
pair of shell pairs: 73,920 squared. A bounded Direct topology still has
that logical work domain, but the quartet count is a dispatch extent. The
common topology packer cannot construct its fixed queue at that size, and
the matrix Direct J/K provider explicitly skips the legacy resident table.

Use the same fixed-topology gate as the packer in both CUDA KS host sizing
and the separate Direct provider envelope. Retain the legacy allowance
below the gate. Above it, retain the full per-pair allowance and a separate
bound for the optional bounded PSSS provider: the product of the disjoint
bra and ket counts is at most that of their even split. Allow one extra
chunk per possible bra for rounding and cover the host staging copy as
well. The packer checks the lower bound on the generated chunk width.
Source, matrix, ECP, provider, and other workspace budgets are unchanged.

The frozen topology's common native host setup quote changes from
11,190,974,318,696 to 1,388,428,136 bytes. These are buffer allowances, not
physical memory or timing claims. No scheduling or science policy changes.
The scalar native test covers the large topology and the optional schedule
under an adverse bra/ket split while existing small-shape and transaction
checks retain their old results. Keep the separate public endpoint refusal
and independent energy/full-force checks when qualifying the fix.

## Endpoint evidence

On the same 5090/Slurm setup, the frozen PBE0/def2-SVP spherical Direct
water96 input (tile 1024) quoted 11,191,902,709,824 host bytes before this
change and 2,316,819,264 bytes afterward for energy and forces. The public
full-device plan changed from refusal to admission at the 64 GiB host
budget without changing its selected plan or device quote. The energy-only
request also changed from refusal to admission. These figures are modeled
capacities, not RSS or a hard process-memory claim.

The exact-quote CUDA endpoint rejected one host byte less at preparation
and matched the frozen independent energy and all 288 force components on
cold and warm replay: at most 2.98e-7 Ha/atom energy error and 2.26e-5
Ha/Bohr maximum force error. The native device journal accounted for all
retained and subsequently tracked allocations through close, with no
dropped records; it does not cover driver, pool or opaque library buffers.

Refs #2227 (R2), #2937.
