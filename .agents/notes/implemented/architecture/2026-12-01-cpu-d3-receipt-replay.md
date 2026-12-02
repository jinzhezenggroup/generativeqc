# Decision: Keep transport-only CPU D3 receipts across native replay

Status: implemented
Date: 2026-12-01

The CPU `NativeKsDispersion` D3 receipt keeps the Python batch, not a native
handle, and reads the currently published handle only after execution. It
does not need to force portable preparation when native precision suspension
retires the numerical batch. Keep the existing exclusions for D4/gCP, CUDA,
and actual numeric sidecars, including a lazily created D3 compatibility
owner. An independently prepared D3 auditor still uses the existing model
preparation path; its numeric batch can retire through the native seed
capture transaction.

On the frozen `c51f065cc9aa` native product, the public PBE-D3(BJ) test reuses
the same transport receipt across cold, warm, moved, and moved-warm phases
and forbids lazy compatibility owner construction. Adjacent tests include
the independent PySCF plus pinned simple-dftd3 complete endpoint. Eight
matched water endpoint pairs preserved E/F, D3 identity and gradient, SCF
iterations, and total/audit Fock counts; the median full-endpoint time ratio
was 0.98066. Host-accounted seed/replay capacity rose from 8,419,328 to
8,425,725 bytes, precisely the charged 6,397-byte recipe. These are modeled
host bytes, not measured RSS.
