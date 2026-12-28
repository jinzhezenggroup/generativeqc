# Reuse immutable RHF metric products within an orbital pair sweep

Status is implemented in the development branch. GPU qualification remains separate.

The generated diagonal and off-diagonal RHF MP2-F12 forward and reverse
programs request two dense, non-transposed products of an F12 metric and
the right occupied orbital's fit. Multiple left orbitals and the VJP use
exactly the same input data. The CUDA DD routine returns a rounded FP64
matrix after synchronizing its stream. Keeping this matrix avoids repeated
transfers and repeated DD accumulation without changing their rounding.

Each invocation owns its own storage. A worker binds that scope only for
the duration of its generated contractions. Keys require exact immutable
input addresses, active orbital membership, dimensions, compact strides
and unit product with no accumulation. Scratch intermediates, transposed
operands and products involving the left orbital are excluded. A producer
publishes the entire result once, outside ordered commits. A failed
producer propagates the exception without publishing. Copies go into the
original destinations, preserving generated finite checks and the order of
energy and gradient accumulation. Logical contraction counts stay intact.
The profiler records actual reuse in rhf_pair_dd_metric_hit.

The forward arena needs the larger of the two forward programs. VJP
workers keep their full arena. Reuse storage, including slot metadata,
must fit both the saved forward allocation and 512 MiB per sweep. A small
budget, unavailable optional allocation or unrecognized layout retains
ordinary DD. Energy-only requests with no surplus receive no cache.
Persistent pointer caches would risk stale values across mutations and
unbounded per-thread memory. Inputs must stay immutable until all workers
join. Revisit this assumption if the generated operand ownership changes.

Native 3529 exercises concurrent publication, a failed producer, active
orbital selection, changed operands at the same address, nested fallback,
matrix orientation and scalar updates against exact integer products.
Qualification requires original same-card full-frame work counts, times,
peak memory, 17 heads, unchanged electronic states and finite differences.
An isolated reuse count does not establish a speedup.
