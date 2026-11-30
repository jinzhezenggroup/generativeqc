# Decision: Carry the physical omega through host long-range derivatives

Status: implemented
Date: 2026-11-29

The packaged host exact long-range exchange derivative accepts the immutable
prepared Fock term's omega instead of generating a separate derivative binary
for each supported functional. Pass that value to the same FP64 Cartesian
recurrence and forward derivative used by the fixed-kernel emitter. The value
is carried explicitly, never stored in shared mutable state. The packed
contract and transactional output rules are unchanged. This transport does
not grant any electronic functional admission.

The packed host integration tests compare independent-slot and atom-published
derivatives with libcint for s and mixed s/p/d/f workloads at three omega
values. They also retain the existing full-range derivative qualifications.
