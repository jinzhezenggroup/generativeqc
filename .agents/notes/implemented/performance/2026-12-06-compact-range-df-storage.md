# Compact paired radial DF storage

Status: implemented
Date: 2026-12-06

The compact restricted strict-FP64 CUDA DF owner can store its fitted
radial tensors in the existing packed-single format. The primary fit
must be full rank and have a concurrent erf exchange owner. The erf
fit must have admitted rank-deficient response. A refused erf fit
preserves the primary fit and its incumbent exact correction.

The spherical all-electron envelope is 64–124 orbital AOs through d
and 376–761 auxiliary functions through g, with an explicit auxiliary
limit below 1,024. Nonlocal correlation and caller resource or layout
contracts retain the incumbent selection. The checked group quote covers
the larger fitted or exact correction alongside the primary and reserves
live headroom. The two value and final-response owners still check their
individual budgets. The narrow storage attempt may decline before value
publication, after which the incumbent storage policy takes over.

The metric eigendecomposition and relative cutoff are unchanged. The
packed-single derivative consumes the same retained subspace as the
fitted energy. See the packed range-separated finite-difference tests
and the existing exact-response refusal path (#3520 and #3575).

#3579 independently compresses a resident rank-deficient packed-single
fit to the retained modes. It can also promote an otherwise streamed
unbudgeted fit when the compressed extent fits. This compact policy
chooses the layout for an otherwise dense resident owner. Published
storage and actual retained factor bytes distinguish these two paths.
