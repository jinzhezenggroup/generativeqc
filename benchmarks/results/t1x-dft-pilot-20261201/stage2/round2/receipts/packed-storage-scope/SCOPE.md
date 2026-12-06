# DF owner scope for the storage checkpoint

The scope below uses the pilot's archived basis sizes and the source at
`3d570e0b2`. It describes which owners a rule could reach. Runtime rank,
response admission, and resource decisions for the other published conditions
need per-condition traces if a rule is adopted.

## Candidate selection envelope

Consider a singleton restricted CUDA FP64 fit in spherical through-d orbital
and through-g auxiliary shells. Keep the observed envelope of 64–124 spherical
AOs and 376–761 auxiliary functions as the outer bounds. An erf-only proposal
has fitted evidence through 122 AOs and 745 auxiliaries. Use the existing
metric response decision, then distinguish two owner roles.

- Consider packing the exchange-only erf owner when the response is admitted
  and the retained rank is deficient. Refused erf owners never materialize a
  fitted three-centre tensor.
- Consider packing the full-range J/K owner only with an admitted full-rank
  metric and the occupied projection and stationary response capacity needed
  by that owner. This role exists in fitted hybrids and RI-JK RHF. The
  pure-Coulomb owner has its own planner and is outside this proposal.

Leave the common 1 GiB crossover alone. Apply any admitted arm only where
Automatic would otherwise retain a dense tensor and a checked single-packed
plan fits through SCF and force. Quote both plans before the owner is resolved,
including concurrent owners, occupied projection, retained state and response.
An explicit layout or capacity contract retains its selection. If the packed
quote refuses, use the existing Automatic plan. Keep the resolved storage in
the prepared-state identity. The envelope bounds the shapes covered by this
review. Endpoint evidence decides the crossover within it.
`src/scf/density_fitting.cpp:1427–1469`,
`src/scf/fock_prepared.cpp:570–623`,
`src/scf/cuda/df_plan_setup.cpp:881–947`.

## Reach by printed condition

| Condition | Recorded shape and owner | Potential reach within the envelope |
| --- | --- | --- |
| Water-cluster HF and global hybrids | The 3-, 12-, 48- and 96-atom def2-SVP rows use 24/113, 96/452, 384/1808 and 768/3616 orbital/auxiliary functions | A full-owner rule could reach the 12-atom RHF, B3LYP, PBE0 and M06-2X rows. Their actual full-range rank, planner allowance and route still need a trace. The other sizes are outside the envelope. |
| Water-cluster ωB97M‑V | The same four def2-SVP shapes, with full-range and erf owners when fitted | The 12-atom row is inside the shape envelope for either owner. The VV10 path needs its own rank, response and live-memory trace. |
| Water-cluster semilocal rows | PBE and r²SCAN use the same def2-SVP shapes with J only. The r²SCAN-3c mTZVPP rows have 34/213, 136/852, 544/3408 and 1088/6816 | Neither proposed owner role is present. |
| rMD17 | Spherical def2-SVP and def2-universal-JFIT on a pure-Coulomb RI-J path | Neither proposed exchange-owner role is present. |
| CCSD(T)/CBS RI-JK reference | The archived routine full-DF populations have 10–116 AOs and 46–278 auxiliaries. In the QM7 alkane sequence, C3 and C4 at DZ have 82/394 and 106/510 | No routine population is large enough in the auxiliary dimension. The two QM7 DZ RI-JK references fit the full-owner shape envelope. TZ is above the orbital angular limit. |
| sGDML full-DF RI-JK reference | Malonaldehyde 90/442, benzene 114/558, toluene 138/674, ethanol TZ 174/417 | The malonaldehyde and benzene RHF owners fit the full-owner shape envelope. Toluene exceeds the AO limit. Ethanol exceeds the AO and orbital angular limits. |
| Transition1x ωB97X DF | Spherical 6-31G(d) and def2-universal-JKFIT. The off-block controls span 64–124 AOs and 376–761 auxiliaries | The measured admissions distinguish full J/K and fitted erf. A refused erf owner has only a possible full-owner effect before the exact correction. |
| Transition1x ωB97M‑V DF | Same orbital and auxiliary shapes for the same geometries, with nonlocal correlation | Both roles can fall inside the shape envelope. Verify actual owners and admission separately for the VV10 conditions. This review uses no held-out geometries. |
| Single-basis DF-CCSD(T) vs Psi4 | Native full-DF RI-JK reference with cc-pVDZ / cc-pVDZ-JKFIT. In the ten fixtures only C3 82/394 and C4 106/510 fit the dimensions | Those two RHF reference owners are shape-eligible for a full-owner rule. The comparison also contains a separate exact-reference control. |
| CRBH20 | Spherical cc-pVXZ / cc-pVXZ-JKFIT and RI-JK RHF. The 40 DZ shapes span 85–161 AOs and 419–809 auxiliaries. TZ spans 192–370 / 485–944 and QZ spans 365–714 / 683–1349 | At DZ, 22 of 40 shapes fit the full-owner limits. TZ and QZ exceed the orbital shape limits. The DZ correction owner and any reused component count by actual owner. |
| HORM, cc-pCVTZ equilibrium geometries and sGDML correlation-only | HORM uses exact integrals. The two correlation-only comparisons have an exact RHF reference and separate fitted correlation terms | The present correlation-only source explicitly creates a streamed metric owner. It bypasses the Automatic resident SCF storage selection, even when its AO dimensions overlap. |

The counts and basis shell limits come from `printed-df-shapes.json`. Its
reducer uses the frozen H100 water-cluster input and condition records,
`cbs-routine-standard-20261025/records.json.xz`, the sGDML manifest and
orbital/JKFIT basis snapshots, the single-basis external-force fixtures,
and the CRBH20 input inventory with the pinned PySCF 2.14.0 basis files.
The six CRBH20 basis file hashes are in the receipt. The NWChem dimension
reader was checked against the retained spherical H, C and O DZ/TZ
orbital and auxiliary snapshots. No integrals or timings were recomputed.

RI-JK correlation references call the shared RHF planner through
`src/methods/rccsd_method.cpp:394–405`, `src/hf/df_reference.cpp:42–66`
and `src/scf/rhf.cpp:1491–1504`. Their internally assigned RHF value
allowance needs independent qualification. The downstream correlation
builder may borrow the reference's authenticated integral source and metric
but builds fresh MO factors. With a fresh source it explicitly requires the
streamed metric owner. Neither branch uses the SCF B/U tensors as correlation
factors. `src/methods/rccsd_method.cpp:220–238`,
`src/cc/df_source_cuda.cu:152–179,221–239`.

## Numerical boundary

The common CUDA DF setup still uses the symmetric eigensolve and resolves
the retained rank with the relative cutoff `1e-10 × λmax`. It applies the
same response refusal before materialization. A full-rank packed-single
owner can store spectral factors in eigen coordinates. The optional
Automatic Cholesky whitening branch starts at 1,024 auxiliary functions,
above the candidate size envelope. Rank-deficient fitted erf keeps the
spectral response of the incumbent retained subspace.
`src/scf/types.hpp:143`, `src/methods/dft_method_preparation.cpp:597–598,803–805`,
`src/scf/cuda/df_plan_setup.cpp:762–817,873–930,941–975,978–1019`,
`src/scf/cuda/df_force_response.cpp:386–469,580–647`.

The existing packed-single nuclear-displacement regression compares the
complete analytic force with a centred difference of independently fitted
energies in `tests/python/test_range_separated_df.py:320–342,381–401`.
The split's own packed-control check in the timing receipt uses the
operator-matched GPU4PySCF analytic gradient, including grid response, as
an independent endpoint oracle.
`stage2/phase-b/resume/profile_one.py:105–131,218–235`.
