# Launcher rehearsal on NB3 (2026-12-08)

Driver: `rehearse-launcher-nb3.sh`. NB3 is `qb-prod-gpu046`, GPU-862928df. The launcher `run-remeasure-F.sh` is sha `b397b889…`, and `frozen/SHA256SUMS` is sha `6757d351…`. The rehearsal used tune stream `C2H2N4/rxn0834` at L3, and the same stream for the short steps.

**Run 1** (`rehearsal-nb3--rehearsal-nb3-1`), 05:15:12–05:27:04Z:
- **Checks before timing** all passed:
  - frozen check;
  - worker check;
  - tune inputs (275) and short inputs (36);
  - `/tmp` space;
  - adoption of the snapshot tar;
  - library, config and native readback, byte-equal to NB1's;
  - launch check.
- **Barrier:** one name, no wait.
- **Run-once slot:** claimed as `timed/rehearsal-nb3`.
- **Steps:** tune 05:15:32–05:21:02Z, then startup-empty, startup-warm, threads-1 and threads-8, all with exit 0. Each step has a ledger line in `wb97x-20261203/windows.txt`.
- **Records:**
  - Each arm has warm-up 1, production 23 (tune) or 3 (short) and repeat-first 1, and every record passes G1–G4.
  - The summaries show one math thread, or 8 in threads-8.
  - Caches are empty per process, except persistent caches in startup-warm.
  - The environment receipt lists the configured cache paths for each process.
- **Archives:** each step's archive holds its records, its environment receipt and its log, without caches.

**Run 2** (same name, batch `rehearsal-nb3-2`, after the snapshot directory was moved aside): the checks before timing passed again, and the run was refused at the run-once slot (`already-timed`, exit 3). It also wrote its failure marker to the barrier.

**Guard:** the measure command run with `REHEARSAL_NAME` set was refused before an attempt directory was created (exit 2).

**Concurrent with the entry gate** (dev L5 running on NB2, another node):
- NB3 GPU work 05:15:32–05:27:04Z;
- two reads of the 2.7 GB snapshot tar from shared storage, at about 05:15Z and 05:27Z;
- the extension input export, 05:12:24–05:12:33Z.
