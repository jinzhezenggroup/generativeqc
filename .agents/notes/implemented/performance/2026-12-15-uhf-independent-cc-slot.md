# Avoid standalone MP2 force seeds in a separate UHF CCSD slot

An independent CCSD basis in the focal combination supplies the difference
between CCSD-F12b and MP2-F12. Its HF+CABS and MP2 force components originate
on other bases. The old UHF path honored the skip flag during the final
pullback, after allocating both standalone MP2 cotangents and calculating
their adjoints.

Use the same component request at allocation time, for the compensated
pair VJPs, in the ordinary OBS path, and when passing destinations to the
CUDA pair evaluator. Preserve the primal pairs, occupied partitions, the
CCSD subtraction and amplitude response, and the separate weighted triples
response. Only remove storage for cotangents that are no longer allocated.
Shared primary slots still compute their MP2 and CABS components. The flag
never changes which orbitals, integrals or amplitude tolerances are used.

The frozen-core water cation test compares the separate increment and its
negative D-side extrapolation weight against a full component calculation
and a two-step energy derivative. Device builds exercise the same test
on an available CUDA device. The expected savings depend on the occupied
pairs and the selected basis slots. End-to-end timing requires a same-card
measurement including the full open-shell response and memory limits.
