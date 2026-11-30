# Decision: report matched HF DF accuracy separately from Direct-target error

Status: implemented
Date: 2026-11-29

The H100 size sweep for #3170 (archived in #3173) intentionally used one
strict Direct reference for both Direct and fitted endpoints. The two fitted
arms agreed with each other but exceeded the Direct-target energy gate. This
gate includes the approximation from replacing the four-center operator and
cannot diagnose an implementation error in either fitted engine.

The CPU oracle now accepts a frozen `hf-reference.json` auxiliary basis,
verifies its basis checksum, and computes matched PySCF/libcint HF DF energy
and forces with auxiliary-basis response. The matched receipt has a separate
schema so it cannot replace the Direct target in the README qualification.
Keep both comparisons if publishing a follow-up, and do not compare a matched
receipt with a run using a different basis, geometry, or integral operator.

This does not change the measured endpoints or resolve the unrelated 240/300
atom timeouts, SCF nonconvergence, or GPU4PySCF illegal-address reports.
