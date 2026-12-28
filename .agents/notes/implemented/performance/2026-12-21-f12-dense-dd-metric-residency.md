# Keep the rounded dense Coulomb metric intermediate on the device

Implemented 2026-12-21

## Decision

For CUDA applications of the dense DD inverse metric in molecular F12, upload
the factor W once and compute W times the right-hand side followed by W
transpose times that result on the same stream. Each product uses the existing
tiled DD kernel. The first store still rounds to FP64. Keeping a low part here
would change the result after cancellation. The inverse-Cholesky path has a
different numerical contract and continues to keep both parts.

## Storage and lifetime

The single-GEMM thread cache lends capacity only. Re-upload W on every call
because an address may be reused with different data. A pair of device panels
holds the right-hand side and the rounded intermediate. Once the first product
finishes, the right-hand side panel becomes the destination. A nonzero beta
requires its previous contents, already present for an in-place operation.
All transfers and kernel launches use the same stream, synchronized before
return. A failure releases the shared cache.

The two active panels together use up to 512 MiB, excluding the factor and
existing cache slack. Wider panels split along independent output columns,
preserving each dot product's reduction order. Reject a caller limit smaller
than one column or a shape that would overflow before submitting any work.
There is no extra CPU fallback on allocation or kernel errors.

## Verification

For n auxiliary functions and c columns with distinct inputs, the change
removes one n by n upload and a round trip of n by c doubles, saving
8(n² + 2nc) transfer bytes and an n by c host temporary. Each column still
requires two DD matrix products. The 3529 CUDA tests compare both full and
slabbed results bitwise with standalone GEMMs, check an analytic cancellation,
and cover zero dimensions, limited capacity, overlap by exact identity, and
overflow. The transfer count does not establish an endpoint speedup. Check
the dense_metric_inv_dd_cuda profile entry and same-device complete-frame
timing before deciding on deployment.
