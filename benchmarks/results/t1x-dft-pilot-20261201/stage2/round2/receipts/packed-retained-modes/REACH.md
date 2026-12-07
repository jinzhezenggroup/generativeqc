# Production reach of the compact range-separated DF rules

Source references below are at combined revision
`2dd4c24db2a887089dce58d369cde8d7c1e7e60a`. The printed-condition inventory
comes from the archived [scope review](../packed-storage-scope/SCOPE.md).
This review uses existing shapes and source only.

## Shared envelope

- The prepared KS owner requires a singleton, restricted strict-FP64 CUDA DF
  call, present fitted full-range J and K, and a concurrent positive-ω erf
  exchange owner. It excludes COSX and nonlocal correlation. An initially
  offered fitted erf owner can refuse its response without changing this
  classification for the primary owner. See `src/methods/dft_method.cpp:743–779,
  838–845, 3645–3701, 4852–4863`.
- The orbital and auxiliary bases must both be all-electron and spherical.
  The code checks ECP terms and atomic core counts, 64–124 orbital AOs through
  d, and 376–761 auxiliary functions through g with an explicit limit below
  1,024. See `src/methods/dft_method.cpp:752–778` and
  `src/dft/compact_range_df_policy.hpp:17–22`.
- A caller DF memory budget, a reference-memory budget, an active capacity
  ledger, a capacity reservation or a non-Automatic DF storage request
  excludes all three. See `src/methods/dft_method.cpp:767–778`.

## Rule-specific admission

| Rule | Additional condition and fallback | Source |
| --- | --- | --- |
| A. Storage | Initial preparation takes the existing stationary binding and checks primary plus worst-case fitted or exact correction against the live group quote. The primary proposal needs full rank. The erf proposal needs admitted rank-deficient response. Both proposals start from a fully stored dense Automatic plan, preserve the retained projection capacity and fall back on rank or resource decline. A true erf response refusal reaches the original exact correction with the primary owner intact. | `src/methods/dft_method.cpp:782–803, 838–873, 3663–3706`, `src/scf/fock_prepared.cpp:634–657, 832–868, 890–928`, `src/scf/cuda/df_plan_setup.cpp:945–962` |
| B. F4 | Only the authenticated fitted, admitted, rank-deficient erf stationary response qualifies, on packed-single values selected by A. A dense or independently promoted packed owner keeps the incumbent panel. The force budget and response workspace determine the executed width. Ledger and allocation retries retain the smaller panel. A full-range or exact radial slot keeps its existing response plan. | `src/dft/cuda_stationary_controller.cpp:635–643`, `src/scf/fock_prepared.cpp:1167–1181`, `src/scf/cuda/df_gradient_bridge.cu:1079–1088, 1734–1746, 1818–1854` |
| C. XC | Both fitted response owners must be live. The automatic compact-gradient grid and FP64 hardware check use the fully fitted option with the 1 GiB reserve and two four-jet windows. The matched force tile is independently checked after SCF preparation. The indexed Vxc exception additionally requires an executed 8,192-point SCF tile, the unbatched point binding, an active AO map and the existing optional FP64 matrix quote. Explicit SCF or force tiles retain the existing selection. | `src/methods/dft_method.cpp:936–971, 1004–1014, 1037–1083`, `src/dft/ks_tile_policy.hpp:33–62`, `src/dft/compact_range_df_policy.hpp:25–30`, `src/dft/cuda_ks.cpp:2664–2674, 3875–3883`, `src/dft/cuda_xc.cpp:625–660`, `python/generativeqc_compiler/dft/xc_lowering_profile.py:19–47` |

## Printed conditions

| Printed condition | A | B | C | Static evidence |
| --- | --- | --- | --- | --- |
| Water-cluster HF and global hybrids | No | No | No | The 96/452 row fits the dimensions. Its HF, B3LYP, PBE0 and M06-2X owners lack an erf correction. The other recorded sizes fall outside the envelope. |
| Water-cluster ωB97M-V | No | No | No | Nonlocal correlation excludes both radial owners, including the dimension-eligible 96/452 row. |
| Water-cluster semilocal rows | No | No | No | PBE, r²SCAN and r²SCAN-3c have no paired exchange owners. |
| rMD17 fitted semilocal | No | No | No | The fitted owner provides pure Coulomb. Its existing compact XC choices are separate. |
| CCSD(T)/CBS RI-JK reference, including QM7 | No | No | No | Routine populations fall below the auxiliary lower bound. QM7 DZ C3/C4 fit the dimensions and enter the RHF planner without an erf correction. TZ exceeds the orbital angular bound. |
| sGDML full-DF RI-JK reference | No | No | No | The dimension-eligible malonaldehyde and benzene fits have RHF full-range owners. The remaining listed shapes exceed the AO limit. |
| Transition1x ωB97X DF | Yes | Fitted erf | Both fitted | The ordinary fitted controls meet the paired-owner conditions. An erf refusal can preserve A on the primary, with the exact route using its existing force and XC providers. |
| Transition1x ωB97M-V DF | No | No | No | Nonlocal correlation excludes the route at the common gate, regardless of rank or dimensions. |
| Transition1x Direct | No | No | No | The incumbent Direct route has no fitted primary owner. |
| Single-basis DF-CCSD(T) vs Psi4 | No | No | No | QM7 DZ C3/C4 use RI-JK RHF. Exact-reference controls have no fitted KS owners. |
| CRBH20 | No | No | No | Some DZ shapes fit the dimensions and use RI-JK RHF. TZ and QZ exceed the orbital size bound. The correction and reused correlation components do not create a paired KS owner. |
| HORM and cc-pCVTZ or sGDML correlation-only comparisons | No | No | No | Exact SCF or exact RHF with separate correlation factors bypasses the paired KS owner. |

The RI-JK reference call chain remains
`src/methods/rccsd_method.cpp:394–405`,
`src/hf/df_reference.cpp:42–66` and `src/scf/rhf.cpp:1491–1504`.
The scope therefore reaches only ωB97X DF among the printed conditions.
The auxiliary ceiling is 761 for all three rules, so an otherwise
eligible shape at or above 1,024 auxiliaries also keeps incumbent selection.

## Scientific statements

The CUDA DF metric still uses the symmetric eigendecomposition and the
existing 1e-10 × λmax relative cutoff. The rank decision
precedes the new storage admission. See `src/scf/types.hpp:143`,
`src/scf/cuda/df_plan_setup.cpp:780–835, 893–962`.

Forces use the retained subspace of the fitted energy. The
centered-displacement regression in
`tests/python/test_range_separated_df.py:320–342,381–405` covers the
packed-single layout on ωB97M-V water at 24 AOs with explicit storage.
That input is outside all three Automatic rules. The source-matched
qualification records plain fitted AC and ACB versus M and plain exact
A versus M. The largest fitted energy difference was 7.617018e-11 Eh
for each stack. The largest fitted force-component differences were
8.171197e-11 Eh/Bohr for AC and 8.170609e-11 Eh/Bohr for ACB. On the
exact-route controls, A versus M gave 7.389644e-13 Eh and
2.273204e-11 Eh/Bohr. Independent oracle deviations are recorded
alongside the plain agreement. [Source-matched results](../source-matched-four-arm/RESULTS.md#plain-numerical-agreement)

#3579 compresses the value rows after the retained rank is known. Its
streamed-to-resident promotion needs its own Automatic live-resource
admission. The compact A rule starts from an already resident dense
plan and keeps that upstream promotion independent. F4 follows only
packing selected by A. The SCF and force use the unchanged retained
subspace. See `src/scf/cuda/df_plan_setup.cpp:974–1098`,
`src/scf/fock_prepared.cpp:833–851, 1167–1177`.
[Read the #3579 comparison](OVERLAP-3579.md)
