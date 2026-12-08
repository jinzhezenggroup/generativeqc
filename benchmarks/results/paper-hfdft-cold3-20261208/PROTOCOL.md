# Chemical Science water-cluster HF/DFT protocol

Protocol frozen before the representative device probes and formal timing on 2026-12-08.
GenerativeQC source is `5062123380a6ac96b69aa4990183b7bef0a7f279` (tree
`97351787140d9215e7691a6c0c17e19c12449a65`). Both targets use that clean
source and its maintained `benchmarks.readme_cold_repeats` collector.
The measured recorder `benchmarks/readme_defaults.py` has Git-byte SHA-256
`ed46ab4bc173b9573fd36b2262cc601622b00c964f1a8d2c3c5d33c33ad28c4c`.
The collector SHA-256 is
`3d536f4f52a229ecace625e8fc96b72dab83af5dcc878d20e66199e407e7edf1`.

## Workload and build

- One physical H100 (SM90) on qz and one physical RTX 5090 (SM120) in a USTC
  Slurm allocation. Each card hosts both programs, serially, with the GPU
  identity fixed throughout its campaign. Record the actual scheduler
  allocation, GPU UUID, driver, power limit, CPU affinity, loaded libraries,
  memory observation and software versions. Baseline is unmodified GPU4PySCF
  1.9.0 with PySCF 2.14.0, stock scientific settings and one math thread.
- HF, PBE, PBE0, B3LYP, r²SCAN, r²SCAN-3c, M06-2X and ωB97M-V, in Direct
  and DF variants for 3, 12, 48 and 96 atoms. Use the original geometry
  generator and spherical def2-SVP (def2-mTZVPP for r²SCAN-3c), frozen
  GPU4PySCF default auxiliary sets, complete analytic forces including
  the applicable functional and correction contributions, and the public
  GenerativeQC Standard policy.
- Use CUDA 12.9 Release binaries with the normal target-specific AOT policy
  and the six stationary-force profiles needed by the workloads. Compile
  with a verified compiler-cache launcher. Record actual flags and compiler
  commands, source identity and SHA-256 of the loaded library on each card.
  Device-specific code images and dependencies are identified by the receipts.
- Recover the frozen input archive and the tighter independent oracles at
  `d154546d2d6629ab8c865ca08f680002d68b4152`.
  Input archive SHA-256 is
  `0af4f6fd864abba07bb3aab529deaedf2541251844b5eb73273fd2cfdaf476c0`.
  Oracle archive SHA-256 is
  `d61a3e8ba0a8f8a8c08ee4c4b30c8e3e397e67863b8d75e7ba974e90cf0f85a4`.
  Verify and recover each input at its original byte hash.

## Device probe and formal timing

Probe each device and program with Direct HF (3 atoms), DF PBE (48), Direct
M06-2X (3) and DF ωB97M-V (96). Check allocation, loaded source/build,
convergence and full force exports. Quantify the historical M06-2X and DF
approximation gaps with the independent reference. Probes do not enter formal
timing. Keep diagnostic failures and repeat a probe only after correcting an
identified operational fault.

The collector runs one untimed prewarm process for each method/path/size and
program, followed by three fresh processes per population, with a balanced
program order and reversed middle round. Per process, measure one
application-cold endpoint including construction and preparation, then
three same-geometry warm endpoints from the converged cold density. Exclude
imports/context startup and compilation cache preparation. Per card there
are 128 prewarm processes, 384 formal processes and 1,536 formal E+F calls.
Summarize cold by the median and range over three processes, warm by the
median and range of the three within-process warm medians. Report absolute
times and the ratio of these medians; report wins, ties and losses at full
precision. Retain full force vectors and SCF and Fock/effective-potential counts.

Use the original 600 s per-process limit. A process failure or interruption
leaves its census and receipts. A complete replacement campaign requires
a documented operational cause and a fresh output directory. Partial
attempts and completed attempts do not contribute to a single timing population.

## Scientific checks

Recompute energy per atom, maximum Cartesian force difference and RMS force
difference against the archived tighter references, with the original limits
of 1e-5 Eh/atom, 1e-4 Eh/bohr and 3e-5 Eh/bohr, respectively. The reference
uses exact integrals and denser grids. Report both the qualification census
and any excess by workload. The historical gaps in four DF-HF workloads and
the 3-atom Direct/DF M06-2X workloads enter the same checks as all other cases.

Compare every paired E+F phase between the two engines and disclose maxima
and any discrepancies as well as qualification against the independent
oracle. Preserve all completed endpoints for the measured-cohort census;
report the performance of the subset in which all paired processes meet the
scientific gate separately. Missing work, numerical failures and device
refusals remain explicit. Retain checksummed raw records and reacquisition
commands in the code evidence PR. Update the paper's version inventory and
figures from independently reviewed evidence.
