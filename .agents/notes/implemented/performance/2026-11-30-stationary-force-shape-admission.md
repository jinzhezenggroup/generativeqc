# Decision: Admit compatibility CUDA forces by their resource plans

Status: implemented
Date: 2026-11-30

The Python CUDA stationary force planner retained limits of 128 atoms,
2048 public AOs, and 16384 primitive records after native allocation had
moved to checked, dynamic extents. Those limits could reject a complete
force before consulting its prepared integral owner or exact arena quote.

Use the signed topology index range for dimension validation. The actual
limits remain the lane scratch and arena sizes, concurrent integral reserve,
complete work counter, and queued work per fence. Reject a paired or fitted
reserve that cannot be represented by the native allocation ABI. The much
smaller AO-task fallback stays restricted: outside that domain the caller
still needs a compatible prepared native integral derivative provider.

The existing generated/native allocation agreement test now includes a
single shape that crosses all three old ceilings. The same resource tests
exercise a one-byte-short workspace and unrepresentable counts. These gates
do not change scientific equations or authorize a different provider.
