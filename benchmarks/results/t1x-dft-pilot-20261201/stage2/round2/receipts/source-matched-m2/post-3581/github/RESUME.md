# C′ merge watch resumed

The pilot and C′ worktrees had clean indexes and working trees. No rebase,
merge, cherry-pick, revert, sequencer or lock was present in either worktree.
The remote pilot contained `139565e7b` and the remote C′ branch contained
`69798d3c0`, matching the local heads. The fresh fetch returned
`2d8e0b596`. Neither push needed recovery.

The earlier qz replay was complete. Its first core-b invocation exited 1
because of the documented filesystem timestamp fixture. The same-head
core-b retry and the other two shards exited 0. The combined qz receipt
matched the archived SHA-256. None of the owned controllers was active.

NB3 was running on `qb-prod-gpu404` with no GPU process. The build,
qualification, untimed kernel check and timing controllers had exited.
All deciding NB3 stages had status 0. The archived timing and B closure
still apply.

#3582 is open and ready on the qualified head. Its bot review request
was already pending. Pre-commit passed by the resume readback, and
CuMetal and the rest of hosted CI were still running.
[PR readback](RESUME-PR.json) · [Base fetch](RESUME-MASTER.tsv)
