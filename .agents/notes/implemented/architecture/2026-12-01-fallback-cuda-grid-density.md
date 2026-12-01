# Decision: separate CUDA AO-grid density from integral fallback storage

Status: implemented
Date: 2026-12-01

The complete compatibility gradient can still use AO-task integral derivatives
that need independently uploaded density and weighted density. That does not
require uploading the accepted density again for the grid. Prefer its resident
KS binding whenever the snapshot exposes it, including in scalar ECP contexts.
The grid copies D on-device with ordering against the producer stream, and the
endpoint checks the current snapshot again after binding. If the query does not
expose residency, keep the bounded host upload. Do not retry a selected binding
failure through the host. No integral staging or grid arena budget is removed.

The two transport receipts are distinct: AO-grid host upload can be zero while
integral D/W uploads are still live. ECP RKS and UKS controls compare the two
complete gradients and assert this split explicitly.
