# Decision: Admit MINAO by its checked topology budget

Status: implemented
Date: 2026-11-30

The native MINAO preparation path and its shape-only resource query already
share a checked numeric bound covering the detached seed, cross-overlap,
projection matrices and eigensolver scratch. A default 256 MiB gate discarded
the requested seed independently of the resources that the endpoint could
actually reserve. Use the checked topology requirement when the MINAO cap is
omitted, matching Hückel. Keep explicit caps, the complete host reservation,
supported chemical domains and strict seed checks. HF and coarse LDA run
separate iterative preliminary SCFs and keep their existing defaults.

No new default CI cases were added. An offline same-basis sentinel used 1,500
hydrogen AOs on a 15 × 10 × 10 grid at eight Bohr spacing, the occupied H
ANO-RCC contraction, independent Libcint overlaps, and the native LAPACK
preliminary eigen operation. The conservative requirement was 326,228,192
bytes. The old default skipped; the new default produced a zero-Fock seed with
trace 1,500 and maximum error `1.4e-14` against the independently known identity
density. An explicit 256 MiB cap still skipped before seed work. The scalar
reference eigen run hit its 240-second local test limit; this is an admission
check, not a target-SCF speedup claim. The existing preliminary suite and
focused Hückel policy tests passed.
