# Attempts for the rehearsal on pre-merge tree R; non-deciding

The first notebook reported `CREATING` after the restart. The pre-status probe and its diagnostic retry both returned `Error: JupyterTerminal did not establish or complete the remote command.` The later read-only checks left the first notebook in `CREATING` at 09:33Z. The interrupted turn left the rehearsal branch clean at `c831c4768` and had launched no build, qualification or gate worker.

On NB2, a package import with the reference site on `PYTHONPATH` alone returned `OSError: Unable to load libcusolver`. With the recorded CUDA and reference `LD_LIBRARY_PATH` in place, the same import reported GPU4PySCF 1.9.3, PySCF 2.15.1, CuPy 14.2.0 and PySCF Libxc 7.1.2. The build records the configured environment again after snapshotting, including GPU4PySCF's CUDA Libxc.

| NB2 build attempt | Start UTC | End UTC | Node | Exit | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-07T09:25:59Z | 2026-12-07T09:25:59Z | qb-prod-gpu409 | 1 | [Controller output](nb2-staging-attempts-rehearsal-on-pre-merge-tree-R-non-deciding/nb2-build-attempt-1-rehearsal-on-pre-merge-tree-R-non-deciding/build-attempt-1-rehearsal-on-pre-merge-tree-R-non-deciding.log) |
| 2 | 2026-12-07T09:27:14Z | 2026-12-07T09:27:15Z | qb-prod-gpu409 | 1 | [Controller output](nb2-staging-attempts-rehearsal-on-pre-merge-tree-R-non-deciding/nb2-build-attempt-2-rehearsal-on-pre-merge-tree-R-non-deciding/build-attempt-2-rehearsal-on-pre-merge-tree-R-non-deciding.log) |
| 3 | 2026-12-07T09:29:08Z | 2026-12-07T09:29:09Z | qb-prod-gpu409 | 1 | [Controller output](nb2-staging-attempts-rehearsal-on-pre-merge-tree-R-non-deciding/nb2-build-attempt-3-rehearsal-on-pre-merge-tree-R-non-deciding/build-attempt-3-rehearsal-on-pre-merge-tree-R-non-deciding.log) |

Attempt 1 hit `cat: /proc/sys/kernel/random/boot_id: Cannot allocate memory` while recording placement. The next attempt used the container hostname. Attempt 2 failed to find the overlay files because the generator uses lowercase labels. Attempt 3 passed the source checksum check and reached the seed directory name assertion in `stage_master_remote.py`. Attempt 4 took the seed name from the archived bootstrap revision. The first three attempts ended before compilation. Every attempt used the same source overlay, build recipe, and scientific settings.
