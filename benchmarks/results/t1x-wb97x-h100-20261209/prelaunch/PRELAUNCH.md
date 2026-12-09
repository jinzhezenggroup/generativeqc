# Re-measurement on G: build and pre-launch checks (2026-12-09)

**Build** (NB5 `gqc-dft-t1x-wb97x-1208e`, `qb-prod-gpu196`, 2026-12-08T23:54:42Z–2026-12-09T00:39:48Z, exit 0). Receipts are in `nb5-build/`.

| Item | Value |
| --- | --- |
| Revision | `0f79e8c2f80a186ba1d2b0f636bfad522f964796` |
| Native source identity | `e802b23aa6fd89850887f16cc6a6d15eba1621eaf8aa94f55bf95364b9e56a25` |
| Build status | BUILD_PASS_SCIENCE_NOT_RUN, AOT audit PASS |
| Library `libgenerativeqc.so.0.1.0` | `129a8425b0e60a2470e7c9ae3af9dafdd29a90f327d0588af1b152f9ea81c6f6` |
| Campaign config (`campaign-config-g4p-latest.json`) | `38468ddd9ec1565cb794a6dc78ab215d4c5b16c3968bde9b42dceffbf17da65a` |
| Snapshot tar | `f6d18742890c98f48888d0cd2efb2909ed39220b9b8d6adc917c391f7ede6588` |
| Frozen directory `SHA256SUMS` | `f7b2677be108775a5f0a7bcecec809141de291ad485f11af9d20e6e80d45bb3a` |

The frozen directory equals F's except for the native readback.

**42-call qualification** (`requal-G/`, 00:40–00:43:58Z): 42/42 PASS, with no selection difference and no trace issue. Against the same harness on the F gate library 61fdb2c2 (`requal-G-vs-F.txt`):
- iterations and Fock builds are identical on all 42 calls;
- the largest energy difference is 2.84e-13 Eh.

**Saddle check** (`saddle-check/`, `saddle-check-vs-fix.tsv`, 00:43:58–00:45:39Z): default settings, with the frontier probe on.
- **rxn6966:201 at L4 and L5, DF and Direct:** outcome 2, one restart and five probe energies, ending in the ground state.
  - L5 DF is −396.3230621210 Eh, −3.6e-9 from GPU4PySCF DF.
  - L5 Direct is −396.3230181404 Eh.
- **Every other call:** outcome 1 (stable).
- **Against the fix qualification build `d181a6e12`** (probe on): every call has the same iterations, energies agree within 4.6e-13 Eh and forces within 3.5e-11 Eh/Bohr.
- **#3599 cases, DF against GPU4PySCF DF:** 56 at −1.1e-10 Eh and 663 at +3.2e-10 Eh.

**GPU4PySCF.** PyPI's latest release is 1.9.3 (2026-11-26), the pinned version.

**Launch.** origin/master was still G at 2026-12-09T00:46:23Z. Batch `20261209a`, launched 00:46:36–00:46:42Z through `launch-on-notebook-G.sh`:

| Run | Notebook | Node |
| --- | --- | --- |
| `measure-l5` | NB4 `1208d` | `qb-prod-gpu486` |
| `measure-l3` | NB6 `1208f` | `qb-prod-gpu483` |
| `extension-l3` | NB5 `1208e` | `qb-prod-gpu196` |
| `extension-l5` | NB2 `1207b` | `qb-prod-gpu197` |

All four notebooks show the base image `generativeqc-science-py311-cuda129:20261015` in their status. The keeper restarted NB4 and NB6 at 00:37Z, after the idle rule recycled them.
