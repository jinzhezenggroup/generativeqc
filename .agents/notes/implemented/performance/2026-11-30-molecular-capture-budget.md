# Decision: Admit Array API molecular capture by geometry and snapshot size

Status: implemented
Date: 2026-11-30

The sixteen-source gate did not distinguish tiny systems from large geometry
graphs or derivative snapshots. It was not a native workspace guarantee: it
was local to each specialization, and each source separately selected its
native method and resource policy.

Charge retained geometry graph nodes, encoded source metadata, and numeric
snapshot/derivative feeds against the existing compiler limits per
specialization, independently of the outer tensor algebra. Identical source
identities use a single insertion-ordered record and constant-time lookup
instead of rehashing all previous records. Source identity, native owner
lifetime and per-method budget checks remain unchanged; the capture quote is
not an aggregate native solver or process memory guarantee.

The local 24-source H2 check admitted 24 geometry nodes and 15,412 bytes at
the exact energy-only capture boundary and refused either bound one unit
short. A full differentiated call evaluated 24 distinct energies and
gradients, including one repeated expression without a second solve for
its source. Matched-basis PySCF agreed to within 4.8e-13 Eh and 2.9e-13
Eh/Bohr. This wide qualification stays out of required CI.
