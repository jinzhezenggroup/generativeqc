# Documentation work for agents

Use the [documentation home](../index.md) to choose the audience and read
[the documentation instructions](https://github.com/jinzhezenggroup/generativeqc/blob/master/docs/AGENTS.md)
before editing.

## Before changing a guide

1. Find the guide or reference that owns the rule. Update it and link to it
   from other places that need the same information.
2. Check the implementation and applicable tests before changing support claims.
   Cite the measured source revision when describing a qualification result.
3. Put past choices, rejected alternatives and dated observations in a
   purpose-specific `.agents/notes/` decision record; retain raw evidence
   with immutable source/protocol identity in `benchmarks/results/`.
4. When consolidating a page, preserve paths used by external links, serialized
   metadata, and the ownership ledger. Update links from the active guides.
5. [Build the documentation](../maintainer/generated-files.md#build-and-check-the-documentation)
   and run the applicable API, link and inventory checks.

For examples of the intended split, compare the current
[SCF ownership map](../developer/scf_module_boundaries.md) with its
[historical decision record](../../.agents/notes/implemented/architecture/2026-10-09-scf-decomposition-provenance.md),
and the current
[CUDA ownership rules](../maintainer/cuda_ownership.md) with their
[retirement evidence index](../../.agents/notes/implemented/architecture/2026-10-09-cuda-retirement-provenance.md).
