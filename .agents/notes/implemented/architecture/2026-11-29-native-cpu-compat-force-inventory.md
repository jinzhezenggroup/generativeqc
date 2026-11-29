# Decision: Native sizing for CPU compatibility forces

Status: implemented
Date: 2026-11-29

The bounded CPU compatibility force prepares derivative sources from an
accepted snapshot. Its preliminary and live-snapshot host gates need the
same conservative numeric inventory, distinct from the SCF resource lease.
Use the selected runtime's shape-only sizing query for both gates; missing
support fails closed rather than reintroducing a Python formula.

The inventory includes simultaneously live snapshot/export copies, XC tiles,
integral staging and range plans, component dispatch, fixed arenas, ECP, and
nonlocal storage. ECP uses the native generated refined-grid policy. The
compatibility consumer supplies extents for its generated dispatch table and
primitive record; those remain artifact metadata rather than separate sizing
policy. The existing admission limits and block meanings remain unchanged.

This does not retire the Python scientific compatibility controller or claim
a whole-process peak, a shared SCF lease, or broader scientific admission.

Related: #2227 (R2 / R6).
