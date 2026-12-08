# Pre-launch checks for the formal re-measurement (2026-12-08)

- **origin/master**, fetched at about 07:18Z: `5062123380a6ac96b69aa4990183b7bef0a7f279` (2026-12-08T04:38:56Z). It is 2 commits past F `5f8269e5c`:
  - `cfd58c395` (#3597), compiler-owned AOT CCSD-F12b/DF-UMP2 lowering;
  - `506212338` (#3598), F12 qualification and documentation.

  Together they change 31 files (`master-drift-files.txt`). The files outside F12 are CC lowering (`cc/df_lambda.py`, `cc/uccsd_df_core.py`), CMake lists, native API docs, and the shared `src/integrals/s_integrals.cpp` and `src/solver/orbital_stability.cpp`. This is read from source, not measured. The measurement stays pinned to F and its library `61fdb2c2…`, as registered.
- **GPU4PySCF:** the PyPI JSON API at about 07:18Z lists `gpu4pyscf-cuda12x` 1.9.3 as the latest release, uploaded 2026-11-26. The measurement uses 1.9.3, as frozen.
- **Notebook status and events** at 07:16Z are in `notebook-status-0716.txt`. Event times there are local PST (UTC−8). A second record is taken immediately before launch.
- **The user's go-ahead** (2026-12-08 07:00:47Z): "允许启动正式的测试". At about 07:17Z the user asked to start directly. Launch still waits for:
  - the last entry-gate grid (dev L5, which was running on NB2);
  - the gate result;
  - the idle-clock rule in addendum 22.
