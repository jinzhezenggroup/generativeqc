# Decision: Count only submitted Cartesian DF nuclear projection terms

Status: implemented
Date: 2026-11-30

The batched s/p nuclear path checks that each mapped orbital or auxiliary
component has exactly one Cartesian expansion term and contracts that tuple
once per local coordinate. Its planner nevertheless charged each p shell as
up to three terms, as in the generic expansion loop, inflating a p/p/p
projection count by 27. The false count blocked the existing 192-AO,
912-auxiliary dense Hessian at the projection budget even though its arena
fits in 4 GiB.

Keep the single-term bound for this kernel and the conservative expansion
support for generic replay. The same per-group bound feeds plan admission and
submitted-work diagnostics. The original projection, reduction, primitive
and byte limits, and the device-side borrowed-map check, are unchanged.
