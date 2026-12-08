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
