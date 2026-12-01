# Decision: submit indexed resident stationary grid windows natively

Status: implemented
Date: 2026-12-01

The CUDA compatibility force loop can borrow an admitted native CSR or exact
bitmask inventory without fetching AO labels or task views in Python. Use the
same map entry point as the per-tile route: it owns tile identity, current
point order, geometry epoch and compaction. The stationary window passes only
the immutable identity, preserves the producer stream and returns aggregate
work counters from each borrowed view without a new device transfer.

An indexed window covers whole inventory tiles and only the terminal tile may
be short. The configured drain boundaries are unchanged. Missing symbols,
unadmitted maps and explicit profiling/FP32 remain on the established per-tile
route. Keep that decision before submission: stale identity, invalid views and
selected execution errors cannot retry through the dense path. Python-produced
maps cannot use this native ABI because their map storage has a different owner.
