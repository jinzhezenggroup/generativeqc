# RTX 5090 process limit

Recorded on 2026-12-08 after the device probes began and before the replacement
formal RTX 5090 campaign. The earlier protocol quoted the original H100 limit
of 600 s for both GPUs. The original RTX 5090 campaign used 1,800 s per process,
as recorded in its archived campaign configuration at `d154546d2`.

GPU4PySCF 1.9.0 at 96 atoms took approximately 726 seconds for Direct ωB97M-V
and 754 seconds for DF ωB97M-V over the four formal calls. A 600 s process
limit could truncate those populations. The replacement RTX 5090 run therefore
uses 1,800 s per process for preflight and collection. The H100 run retains
its 600 s limit. Scientific settings, machine pairing, measured boundary,
statistical reduction, process census and frozen software source are identical
to the registered protocol.

The initial RTX 5090 launch at 600 s is retained in ignored device diagnostics.
Its results are excluded from the publication population.
