# Post-hoc diagnosis: GQC converges to an unstable SCF saddle point on `t1x:C3H3NO3/rxn6966:201`

**Post hoc.** This diagnosis ran after the formal re-measurement on build F (batch 20261208a) had ended; its last timed step finished at 14:40:33Z on 2026-12-08. It does not change any measured number, and the measure block is not re-measured.

**Authorization.** On 2026-12-08 at about 14:58Z the user chose "事后诊断并修复 (Recommended)" (recorded in `GOAL-wb97x-round2.md`, dc9402300). That decision lifts the measure-block isolation rule for this one configuration only. No other measure-block or extension-block configuration was computed.

**Compute.**
- Everything ran on the already-running notebook `gqc-dft-t1x-wb97x-1208e` (1 H100) between 15:02 and 15:24Z. No notebook or Job was started.
- GPU time was about 17 minutes. That includes two duplicate analysis processes started by mistake at about 15:18Z and killed by 15:19:40Z; they computed nothing new.
- Build F's snapshot was used unchanged (library sha256 `61fdb2c2…`, checked before use), with the frozen worker inputs and the frozen environment of the timed run (`campaign-config-g4p-latest.json` sha `c1bb808a…`).

## The defect, as measured

In the re-measurement at Treutler grid level 5, both GQC arms on `t1x:C3H3NO3/rxn6966:201` returned a converged energy 0.1098 Eh above the GPU4PySCF solution, and both passed every QC gate.

| Arm | E (Eh) | Iterations |
| --- | --- | --- |
| gqc-df | −396.21321445 | 32 |
| gqc-direct | −396.21317554 | 37 |
| GPU4PySCF DF / Direct | −396.32306212 / −396.32301814 | 15 / 15 |

- The Transition1x label is −396.32329634 Eh.
- At level 3, GQC agrees with GPU4PySCF on this configuration.
- The first measurement (build 589b5c1, before #3599) agrees at both levels: L3 DF −396.32306318 in 19 iterations, L5 DF −396.32306212 in 20 iterations (`measure/records-wb97x-l{3,5}-589b5c1`).

## Results

### 1. Reproduction (`scripts/reproduce.sh`, `results/reproduce/`)

The single-configuration runs used the frozen worker, `run_streams.py`, the frozen gates, and the stream's warm-up followed by structure 201 (plus repeat-first).

- **L5:** the timed result reproduced bit for bit. gqc-df gave −396.21321445 in 32 iterations in three separate processes (two calls each). gqc-direct gave −396.21317554 in 37 iterations. GPU4PySCF DF gave −396.32306212 in 15 cycles.
- **L3:** gqc-df gave −396.32306318 in 24 iterations, and gqc-direct −396.32301920 in 24.
- The defect is therefore deterministic and depends on the configuration alone, not on the stream context.

Every trapped record passed G1–G4.

The ledger's `rc` column in this directory is not meaningful: it records the exit status of `date`. The per-arm `summary.json` and `records.jsonl` files are the evidence.

### 2. The converged state (`scripts/capture.py`, `scripts/analyze_state.py`, `results/state3/analysis.json`)

**How the state was obtained.**
- GQC was set up exactly as `gqc_runner` does it.
- The structure was rerun through the underlying `Calculator.singlepoint(..., properties=("energy","forces","density"))`, which returns the detached spin-summed AO density without a second SCF. This rerun reproduced the timed energies exactly.
- GQC keeps the BSE shell order, while PySCF sorts shells by angular momentum within each atom. AOs were therefore matched shell by shell on (atom, l, exponents); the order within a shell is the shared libcint real-spherical order.
- Checks on the mapping: tr(PS) = 52.000000 and ‖PSP − 2P‖∞ ≈ 2e-14.

| Quantity | GQC DF L5 | GQC Direct L5 | GQC DF L3 |
| --- | --- | --- | --- |
| GPU4PySCF energy of GQC's density minus GQC energy (Eh) | 3.2e-9 | 8.1e-12 | 3.2e-9 |
| max \|FPS − SPF\| (GPU4PySCF Fock of P) | 2.6e-6 | 2.5e-6 | 3.1e-6 |
| Occupation | aufbau | aufbau | aufbau |
| HOMO / LUMO (Eh) | −0.2849 / −0.0902 | −0.2849 / −0.0902 | −0.3371 / −0.0343 |
| Occupied-space overlap with the GPU4PySCF ground state (3 smallest σ²) | 0.9992, 0.9986, **8.4e-6** | 0.9992, 0.9986, **8.8e-6** | ≥ 0.99999999944 |
| Ground-state energy minus GQC energy (Eh) | −0.10985 | −0.10984 | 3.0e-9 |
| GPU4PySCF SCF started from GQC's density | stays at −396.21321445 | stays at −396.21317554 | −396.32306318 |
| Lowest 3 eigenvalues of the real RKS→RKS orbital Hessian (CPU PySCF, same J/K and grid) | **−0.1086**, 0.2405, 0.3732 | **−0.1085**, 0.2405, 0.3732 | 0.1093, 0.3280, 0.4116 |
| Dominant rotation of the lowest mode | HOMO→LUMO, 99.0% | HOMO→LUMO, 99.0% | HOMO→LUMO, 96.8% |

The GPU4PySCF ground state at L5 (DF) is −396.32306212 Eh, with HOMO −0.3371 and LUMO −0.0343 (gap 0.3028 Eh).

**What the table shows.** GQC at L5 converges to a true stationary point of the same ωB97X energy functional, which GPU4PySCF reproduces to 3e-9 Eh. That stationary point has these properties:
- its occupation is aufbau, with a gap of 0.195 Eh, so nothing about the orbital energies looks wrong;
- its occupied space differs from the ground state's in exactly one orbital;
- it is an internally unstable saddle: the orbital Hessian has one negative eigenvalue, −0.109 Eh, along HOMO→LUMO.

Plain DIIS cannot leave a stationary point, which is why GPU4PySCF started from this density stays on it. The convergence criteria and the label-free QC gates (net force and torque) cannot detect a saddle of this kind.

### 3. What steers the SCF there (`scripts/variant.py`, `scripts/variants-run.sh`, `results/variants/`)

Each variant ran in its own process on build F.

| Variant | DF | Direct |
| --- | --- | --- |
| Treutler L3 | ground, 24 iterations | ground, 24 (reproduction) |
| **L4** | **saddle −396.21321376, 31** | **saddle −396.21317485, 33** |
| **L5** | **saddle, 32** | **saddle, 37** |
| L6 | ground −396.32306377, 24 | ground −396.32301979, 24 |
| L7 | ground −396.32306181, 25 | — |
| L5, `GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0` (0 provisional builds) | saddle, bit-identical, 32 | saddle, bit-identical, 37 |
| L5, `InitialGuessSpec(kind="minao")` | refused at F (MINAO does not admit CUDA DF KS) | **ground −396.32301814, 17** |

What the variants show:
- F's occupied-XC provisional builds play no part.
- The saddle is not specific to level 5. Changing the grid level perturbs the trajectory, and the SCF lands on either stationary point.
- The default cold start reaches the saddle at L4 and L5:
  - it is the native modified-Hückel guess: atomic RHF solves, which are the 23 "preliminary" iterations, followed by GWH assembly;
  - the target SCF uses Pulay DIIS in the orthonormal metric and skips the iteration-0 cold Fock, as introduced by #3599.
- From MINAO, the same target SCF reaches the ground state.

### 4. Relation to #3599

#3599 (a9a55cf95, part of build F) changed the strict-FP64 CUDA RKS DIIS policy:
- it fits Pulay DIIS in the orthonormal metric;
- it skips the unrelaxed iteration-0 cold-guess Fock.

It did this after two development-set structures, `C6H8O/rxn6795:56` and `C7H12/rxn9584:663`, were trapped 0.160 and 0.243 Eh above the ground state. Build 589b5c1 predates #3599 and many other changes, and it reached the ground state on this configuration at L3 and L5.

The conclusion is that DIIS proposal heuristics change which configurations get trapped, but nothing in the solver detects a trap. This diagnosis did not isolate #3599's individual contribution, which would need a rebuild.

### 5. Energy along frontier rotations (`scripts/rotation_probe.py`, `scripts/rotation-run.sh`, `results/rotation/`)

GPU4PySCF energies E[D(θ)] − E[D] on the captured GQC densities. D(θ) rotates one occupied/virtual canonical pair of F[D] by θ radians.

| State | Pair | θ = 0.05 | 0.1 | 0.3 | 0.5 | 0.7 |
| --- | --- | --- | --- | --- | --- | --- |
| DF L5 saddle (−396.21321445 Eh; HOMO −0.2849, LUMO −0.0902 Eh) | HOMO→LUMO | −2.39e-4 | −9.57e-4 | −8.43e-3 | −2.23e-2 | −4.02e-2 |
| | HOMO−1→LUMO | +1.42e-3 | +5.32e-3 | +3.55e-2 | +7.24e-2 | +1.14e-1 |
| | HOMO→LUMO+1 | +1.69e-3 | +6.43e-3 | +4.55e-2 | +9.58e-2 | +1.44e-1 |
| DF L3 ground (−396.32306318 Eh) | HOMO→LUMO | +3.17e-4 | +1.26e-3 | +1.11e-2 | +2.91e-2 | +5.26e-2 |

The saddle's single negative direction is HOMO→LUMO, although its frontier gap (0.195 Eh) is unremarkable. A one-direction finite-difference energy probe separates the two states by more than three orders of magnitude above roundoff.

GPU4PySCF SCF restarted from the rotated saddle density:

| Start θ | Converged energy (Eh) | Relative to the saddle (Eh) |
| --- | --- | --- |
| 0.1 | −396.21321445 | −3.8e-10 (back to the saddle) |
| 0.3 | −396.21321445 | +1.4e-10 (back to the saddle) |
| 0.6 | −396.32306212 | −0.10985 (ground state) |

Small rotations fall back into the saddle under DIIS; a fix therefore needs a line search before restarting.

## Mechanism (summary)

1. Started cold from the modified-Hückel guess, the strict-FP64 CUDA RKS SCF can converge to an aufbau-occupied stationary point that is an internal (real RKS→RKS) saddle.
2. On this configuration that saddle lies 0.110 Eh above the ground state, and the negative mode is the HOMO→LUMO rotation.
3. The residual-based convergence test, the canonical-density proof and the QC gates all accept the saddle, because it is stationary.
4. Whether the SCF lands on it depends on small perturbations of the trajectory, such as the grid level.

## Fix options

1. **Post-convergence real RKS internal stability check with downhill restart (recommended).**
   - After a cold-start strict-FP64 closed-shell RKS solve converges, estimate the lowest eigenvalue of the real orbital Hessian (A+B).
   - Use a small Davidson or Rayleigh–Ritz block seeded by the smallest orbital-energy differences, so the frontier rotations come first.
   - If the eigenvalue is below −tolerance:
     - rotate the occupied orbitals along the eigenvector, with an angle search such as the existing `SpinRootPolicy` angles (0.15, 0.35, 0.65);
     - re-converge with a warm start;
     - publish only a lower-energy, stationary and stable state.
   - A stable state passes through unchanged, so its energy and forces stay bit-identical and only the time grows.
   - This is the only option that rejects saddles by construction. It still does not prove the global minimum.
   - The cost is the response builds for the probe. It has to be measured, and it should be bounded by the policy.
   - GQC already has the closest pieces:
     - closed-shell RHF internal stability with downhill restarts (#3528, `src/solver/orbital_stability.cpp`);
     - the CUDA coupled-response action used by the analytic Hessians (`_cuda_hessian_response.CudaSpinResponse.apply`, `induced_fock`).
2. **Change the cold start**, for example to MINAO where it is admitted. Here it reached the ground state with Direct at L5, but it guarantees nothing, and MINAO is not admitted for CUDA DF KS at F.
3. **More DIIS tuning.** #3599 shows this moves the trap rather than removing it.

### What would qualify the fix

1. This configuration at Treutler L3–L7, DF and Direct, plus #3599's two development-set structures: all reach the GPU4PySCF ground state.
2. On the development set, against GPU4PySCF: energies and forces within the frozen caps (DF 4e-8 Eh, Direct 5e-9 Eh, forces 5e-5 Eh/Bohr), and every stable state bit-identical to the unfixed build.
3. Throughput is checked on the tune block only.

## Files

- `scripts/`:
  - `reproduce.sh`: frozen-worker reproduction;
  - `capture.py`, `diag-run.sh`: GQC density capture;
  - `analyze_state.py`, `analyze-only.sh`: GPU4PySCF/PySCF characterization;
  - `variant.py`, `variants-run.sh`: variant sweep.
- `results/reproduce/`: worker outputs (summary, records, logs).
- `results/state3/`:
  - `analysis.json`;
  - the captured GQC densities (`gqc-{df-l3,df-l5,direct-l5}.npz`, with energies and forces);
  - logs and ledger.
- `results/variants/`: one JSON per variant, logs and ledger.
- `scripts/rotation_probe.py`, `scripts/rotation-run.sh` and `results/rotation/`: the frontier-rotation scan and restarts of section 5.
