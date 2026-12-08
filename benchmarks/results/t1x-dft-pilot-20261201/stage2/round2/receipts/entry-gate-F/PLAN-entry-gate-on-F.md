# Registered entry gate on F

F is `5f8269e5c630855e07bde02e06caedecb14d4ffb`, tree `532cd3be297dcb6682fefec09e168d6336acb1d4`. The source overlay and build recipe are pinned before compilation. F contains A (`3b8432d65`), C′ (`524e423b6`), the upstream response work in #3583 (`670cc909b`), and the upstream changes in #3596 (`83b76aa99`) and #3599 (`a9a55cf95`). The Addendum 21 instruction is recorded at `d3c73cffd`. [Source lock](source-lock-entry-gate-on-F.json), [build-input checksums](build-inputs-entry-gate-on-F.sha256)

NB1 runs the four paired tune arms, and NB2 runs the paired development DF arms. The two notebooks build and audit F separately. Both effective builds must have the same library SHA-256 and native source identity before the runs. The launch placement records the node and GPU UUID. NB3 supplies the final-master qualification evidence from the PR session.

The wrapper assigns one registered grid at a time to its prescribed notebook. The pinned `gate_run.py`, worker `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`, estimator and environment checker retain the original input hashes and settings. The grid-scoped controller leaves the four-arm order, per-stream process boundaries, cold caches, and one-thread settings to the registered scripts. Each grid gets the frozen reduction before the next grid on that notebook. The complete round uses the full frozen reduction. [Launch-input checksums](gate-dispatch-inputs-entry-gate-on-F.sha256)

The six 95% lower bounds must be above 1.2. The accuracy caps in Eh and Eh/Bohr are `4e-8` and `5e-5` for DF and `5e-9` and `5e-5` for Direct. Accuracy requires a paired converged energy and force comparison on every registered structure within these caps. The frozen gate also requires zero missing stage counters, missing Fock counts, diagnostic errors, or unavailable execution selections. Every completed grid records `passes_caps` and its exceedance IDs. The SCF-state screen reads the paired production records using the two thresholds from update (c).

**Executor change, 2026-12-08 01:36Z.** Both Codex sessions hit their usage limits. Claude continues the run, under the user's instruction "若codex没额度，你直接顶上". The builds that Codex launched are unchanged; they were still compiling.

At 01:38Z Claude started `chain-gate-entry-gate-on-F.sh` on NB1 (tune) and on NB2 (dev). Each chain:
- waits until its own build has passed;
- waits for the coordination receipt;
- runs the unchanged `run-gate-entry-gate-on-F.sh` for L3 and then for L5;
- stops at the first nonzero exit, with no retry.

Claude writes the coordination receipt only after the final-master qualification on NB3 passes.

The frozen reduction of L3 runs while L5 is being timed. It does not wait between the grids.

**Builds and launch, 2026-12-08 (Claude).**

| Notebook | Node | Build window | Library SHA-256 | AOT |
| --- | --- | --- | --- | --- |
| NB1 | `qb-prod-gpu547` | 01:30:28Z–02:13:11Z | `61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4` | PASS |
| NB2 | `qb-prod-gpu139` | 01:14:42Z–01:58:28Z | `4a232fae659118c1cabc2e4f3040e7d5b84a41fda23a0f6ce011a1f9452d4b0c` | PASS |

Both builds have the same native source identity, `50b5e8a0…`. Independent CUDA compilations differ in their generated module ids, so the two library hashes differ.

The rehearsal solved this by relinking NB2 from NB1's host archives. Here NB2 instead adopted the whole NB1 snapshot, using [`adopt-nb1-build-entry-gate-on-F.sh`](adopt-nb1-build-entry-gate-on-F.sh):
- **Packing.** NB1 packed `snapshot/` into a tar on shared storage, sha in [`snapshot-entry-gate-on-F.tar.sha256`](snapshot-entry-gate-on-F.tar.sha256).
- **Unpacking.** In the window 02:15:59Z–02:16:39Z, NB2 renamed its own snapshot to `snapshot-nb2-own` and unpacked NB1's.
- **Checks.** The library SHA-256 equals NB1's. The regenerated campaign config is byte-equal to NB1's. The native readback is byte-equal to NB1's. The reference stack versions are equal.

[NB2 adoption receipts](nb2-adopt-nb1/)

Before it started any work, NB2's v1 chain was stopped at 02:15Z. The v2 chain, [`chain-gate-v2-entry-gate-on-F.sh`](chain-gate-v2-entry-gate-on-F.sh), differs only in taking the build-receipt directory as an argument. It runs with `NB2/adopt-nb1`.

**Pre-launch qualification.** The 42-call qualification ran on NB3, on a fresh build of F from the PR session, in the window 02:04:00Z–02:07:43Z: 42/42 PASS.
- No selection difference and no trace issue.
- Maximum |ΔE| 6.27e-9 Eh and maximum force component 6.99e-6 Eh/Bohr, under the DF caps.

NB3's library SHA-256 is `c33138d0…`, built at a different path. Its native source identity is the same. This meets addenda 16–17, which call for "a fresh build of final master".

**Coordination.** [`coordination-entry-gate-on-F.json`](coordination-entry-gate-on-F.json), sha256 `11a760aa…`, was written at 02:17:27Z by [`make-coordination-entry-gate-on-F.py`](make-coordination-entry-gate-on-F.py), from the receipts only. Both chains started L3 at 02:17:38–42Z.

**One build artifact, 2026-12-08 02:37Z (Claude, at the paper session's request).** The 42-call qualification was re-run on NB3 using the gate library itself: NB1's snapshot tar, extracted at the same absolute path and verified to `61fdb2c2…`.
- **Inputs.** The PR session's `qual-input` was used unchanged, except for the ledger label in `qualify-entry.sh`; `SHA256SUMS` was updated for that one line. [Receipts](requal-gate-library/)
- **Attempt 1** stopped before any device work. `qualify-entry.sh` could not create its drivers under the work root, which was missing. Its receipt is `qualification-attempt1-setup-failed/`.
- **Attempt 2.** Run by [`requalify-gate-library-attempt2-entry-gate-on-F.sh`](requalify-gate-library-attempt2-entry-gate-on-F.sh) in the window 02:33:17–02:37:01Z. Its only change was creating that root.
  - The native readback is byte-equal to NB1's.
  - 42/42 PASS, with no selection difference and no trace issue.
  - Maximum |ΔE| 6.27e-9 Eh and maximum force component 6.99e-6 Eh/Bohr.
- **Comparison with the NB3 build `c33138d0…`.** Iterations and Fock builds are identical on all 42 calls (574 iterations in total). Energies differ by at most 2.8e-13 Eh.

Qualification, entry gate, re-measurement and extension therefore name one build artifact: library `61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4`, from snapshot tar sha256 in [`snapshot-entry-gate-on-F.tar.sha256`](snapshot-entry-gate-on-F.tar.sha256). The earlier NB3 qualification on `c33138d0…` counts only through equal native identity and is kept as supporting evidence.

**Commitment for the paid Jobs.** If the gate passes, the re-measurement and the extension block will not compile. Each Job will adopt this snapshot at the same absolute path, as NB2 did, and will verify the library SHA-256 and the native readback before timing.
