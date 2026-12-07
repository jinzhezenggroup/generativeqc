# Compact XC before opening

The C′ [rebase receipt](C-base.tsv) records its new parent, the
verified A merge `3b8432d65537aaefea3e825a826fd68dd48c36d5`.
The [increment check](C-increment.json) compares C′ with the
qualified `0207d7211..112707e0f` increment. Only approved A context
moves within C′'s full-context patch.

Core-b at the rebased `02cb8befd` head reproduced 144 setup errors
in `test_ks_mixed_retry_handoff.py`. The native probe compiler
reported `error: ‘struct Xc’ has no member named ‘layout’`. C′
reports the executed tile from the layout on the traced XC path.
The host double now exports that accessor with the incumbent tile.
All strict retry and cleanup assertions still run.

The only follow-up commit is
`abb0362243ac2a88bffe6e45e3bd98e730d00a14`. Its diff changes
just that test, with no production-file differences from
`02cb8befd`. [The focused qz receipt](C-fixture-receipt.json)
records the old compile failure and 315 passing cases from the
mixed-retry, fixed-density and preliminary-control modules on the
new source against the source-identical CPU library. Full qz
partitions are running on the final head.

[The CUDA ownership receipt](C-ownership-readback.json) measures
the executed provider interface against merged A. The compact
provider reuses the existing point kernels and indexed symmetric
potential implementation. The inventory classifies the one-line
net runtime header change, with no scientific-source or manifest
ownership changes.
