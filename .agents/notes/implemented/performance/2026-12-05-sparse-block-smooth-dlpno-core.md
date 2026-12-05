# Decision: Bounded Sparse-Block Smooth/Hard DLPNO Execution Core on Unified Native Stack

Status: implemented
Date: 2026-12-05

## Problem

The existing analytic-force Smooth DLPNO drivers (`smooth_dlpno.cpp`,
`smooth_dlpno_spatial.cpp`, `smooth_dlpno_triples.cpp`) intentionally materialize
full $O^2 V^2$ and $O^3 V^3$ dense tensors so reverse-mode Fréchet, Lambda, CPL,
and CPHF pullbacks can be audited against finite differences on small systems.
On extended chains (such as $C_{10}\text{H}_{22}$ in a DZ basis: $O_{\text{act}} = 31$,
$V = 83$), dense `(T)` requires $O^3 V^3 \approx 1.7 \times 10^{10}$ doubles
($\sim 136\,\text{GB}$) and $O^3 V^4$ work, making medium/large molecules
infeasible (Issue `#183`).

Meanwhile, maintaining a separate Python local-CC runtime under
`tools/generativeqc_local_cc` would duplicate localization, PNO/TNO, and CC
logic across two incompatible stacks.

## Decision

Implement a bounded sparse-block CPU + bucketed CUDA execution core directly
inside the single native `generativeqc::local_cc` stack
(`src/posthf/smooth_dlpno_sparse.{hpp,cpp}`,
`src/posthf/smooth_dlpno_sparse_cuda.cu`):

1. **Zero $O^2 V^2$ and zero $O^3 V^3$ allocations**:
   - Compress per-pair PAO subspaces via the compact $m_{\text{ao}} \times m_{\text{ao}}$
     Gram trick ($G = X X^T$) when $m_{\text{ao}} < V$, and compress per-triple
     TNO subspaces via the compact $R_{\text{sum}} \times R_{\text{sum}}$ Gram trick.
   - Solve iterative LMP2 via exact 1-orbital-slice BLAS-3 coupling in
     $O(\deg(m) V^2)$ scratch (instead of per-neighbor $S T S^T$ calls, giving a
     $7\times$ LMP2 speedup on $C_8\text{H}_{18}$ with zero approximation).
   - Apply smooth $C^2$ MP2 pair-energy screening (`enable_pair_energy_screening`,
     `pair_energy_lo = 3e-5`, `pair_energy_hi = 1e-4` $E_h$): weak pairs retain
     100% of their LMP2 dispersion energy in `mp2_pno_recovery_energy` and are
     excluded from coupled CCSD and triples adjacency (`cc_neighbors`).
   - Materialize local-fit Cholesky factors `L_fit` transiently in Stage 2 and
     persistently only for strong CCSD pairs in Stage 4.
   - Factor $R_1$, $F_{vv}$, $F_{oo}$, and the Coulomb+$g_{voov}$ CCSD ring through
     a single shared $O(N_{\text{aux}} O V)$ intermediate $X_{r1}$, and stream
     the exchange $W_1/W_2$ ring outer-over-$k$ computing
     $K_{kl} = B_{ov}[l]^T B_{ov}[k]$ once per active $(k, l)$ pair.
   - Enumerate active unique triples $i \le j \le k$ via CSR strong-pair
     adjacency (never $O^3$), reuse 3 unordered pair splits across all 6 $S_3$
     permutations, stream `(T0)` in $O(r_{\text{tno}}^3)$ scratch (zero persistent
     $T_3$), and store `(T1)` only in compressed active $r_{\text{tno}}^3$ blocks
     guarded by `host_memory_budget_bytes`.
2. **Bucketed CUDA/cuBLAS execution**:
   - Group active CCSD pairs into 4-aligned `(r_pad, m_pad)` buckets and run the
     4-virtual PP DF ladder on GPU via two `cublasDgemmStridedBatched` calls plus
     one fused `[B, m, r, r] -> [B, r, m, r]` transpose kernel, reusing a single
     RAII `cublasHandle_t` across all CCSD iterations.
   - Automatically sub-batch buckets to obey `device_memory_budget_bytes` and
     fail closed if a single padded pair or triple cannot fit.

## Rejected alternatives

- **Extending `tools/generativeqc_local_cc` into a parallel local-CC solver**:
  Rejected per single-stack policy (consolidated in Issues `#183`/`#184`/`#185`/`#245`).
- **Spatial-overlap-only pair screening without MP2 pair-energy screening**:
  Measured on $C_8\text{H}_{18}$ DZ: diffuse basis tails kept `325/325` pairs and
  `2925/2925` triples active at `pair_lo = 1e-6`, causing quadratic pair growth
  and cubic triple growth. Adding smooth $C^2$ MP2 pair-energy screening reduced
  strong pairs and active triples to exact $O(N^{1.0})$ growth while preserving
  99.87% CCSD recovery on $C_4\text{H}_{10}$.
- **Per-pair/per-neighbor `(j, k, l)` inner `naux` projections in CCSD ring**:
  Measured 88% of CCSD runtime on $C_{10}\text{H}_{22}$; hoisting $K_{kl}$ to an
  outer-$k$ BLAS-3 loop and freeing transient Stage-2 `L_fit` cut $C_{10}$ CCSD
  wall time by 24% and peak pair memory by 46% (`326 MB -> 175 MB`) with bit-for-bit
  identical energies.

## Invariants

- Full-space canonical recovery (`FullCanonical`, all screening/domains off) must
  match `compute_smooth_local_triples_cpu` to `< 1e-10 Eh` for DF-MP2, DF-CCSD,
  canonical `(T0)`, and localized `(T1)`.
- Separated fragments (`H2O + H2 @ 1e7 bohr`) must satisfy strict size consistency
  (`< 1e-9 Eh`) with zero cross-fragment active pairs/triples.
- `host_memory_budget_bytes` and `device_memory_budget_bytes` must fail closed
  before allocating disallowed buffers; device budgets large enough for at least
  one pair must chunk deterministically with `< 1e-11 Eh` parity.
- CPU and RTX 5090 CUDA must agree to `< 1e-11 Eh` on both CCSD and `(T0)`.

## Evidence

Measured in Release build (`sccache 0.16.0`, OpenBLAS `OPENBLAS_NUM_THREADS=1`,
CUDA 12.9.1 `sm_120`, live NVIDIA GeForce RTX 5090 via Slurm `srun --partition=main --gres=gpu:5090:1`):

- **Canonical parity (`H2O` DZ)**:
  - Canonical `(T0)`: `dHF=0.0`, `dMP2=2.15e-16`, `dCCSD=5.05e-13`, `dT0=9.94e-15` $E_h$.
  - Localized `(T1)`: `dMP2=1.64e-14`, `dCCSD=1.58e-12`, `dT1=3.08e-14` $E_h$.
- **Fragment additivity (`H2O + H2 @ 1e7 bohr`)**:
  - `(T0)`: `dMP2=2.37e-11`, `dCCSD=3.12e-11`, `dT=6.96e-13` $E_h$; pairs `16 vs 16`, triples `36 vs 36`.
  - `(T1)`: `dMP2=2.37e-11`, `dCCSD=3.12e-11`, `dT=7.94e-13` $E_h$.
- **Linear alkane chains ($C_4\text{H}_{10} \dots C_{10}\text{H}_{22}$, DZ, frozen C 1s, 1 CPU thread)**:
  - $C_4$ accuracy vs canonical: CCSD recovery `99.872%` (`dE = 0.382 mEh`), `(T0)` recovery `95.272%`, `4.61x` CCSD+`(T0)` speedup (`15.76s -> 3.42s`).
  - $C_4 \to C_6 \to C_8 \to C_{10}$:
    - Strong CCSD pairs: `83/91 -> 139/190 -> 195/325 -> 251/496` (exact linear `+56` per $\text{C}_2\text{H}_4$).
    - Active triples: `423 -> 928 -> 1461 -> 1997` (exact linear `4.72x` vs dense $O^3 = 13.56\times$).
    - Mean PNO / TNO ranks: `11.77->11.68` and `24.48->24.93` (constant $O(1)$).
    - Peak pair / triples memory on $C_{10}$: `175.3 MB` / `42.9 MB` (vs $\sim 136\,\text{GB}$ dense $O^3 V^3$).
    - Single-thread CPU CCSD+`(T0)` wall time: `3.42s -> 13.13s -> 33.87s -> 75.34s` (effective $p = 3.38$, down from dense $O(N^6)/O(N^7)$ because global `naux`/`n_vir` DF projections remain exact $O(N^2)$ inside $O(N)$ pair/triple loops).
- **Live RTX 5090 CUDA parity (`C4H10` DZ)**:
  - `dCCSD = 0.000e+00`, `dT0 = 8.674e-19`, `buckets = 5`, `pad_overhead = 1.43x`; 8 MB chunked device budget parity `< 1e-11 Eh`; batched triples CUDA GEMM `max_diff = 4.44e-16`.
- **Regression**: All 6 native Smooth DLPNO CPU suites (`phase1`, `phase2`, `phase3`, `phase4_uhf`, `phase4_focal`, `sparse`) and `tools/check_scf_structure.py` (271/271) pass.

## Consequences

- `generativeqc::local_cc` now executes medium-to-large closed-shell DLPNO-MP2/CCSD/(T0)/(T1)
  within bounded host/device memory budgets without maintaining a second local-CC codebase.
- Analytic nuclear forces remain served by the full-derivative `smooth_dlpno_spatial` /
  `smooth_dlpno_triples` drivers until sparse-block reverse-mode adjoints are added.

## Revisit when

- Scaling to $C_{16+}$ or triple-zeta bases requires reducing the remaining $O(N^3)$
  global `naux`/`n_vir` projection work inside CCSD exchange rings and `(T0)` `bvv_qt`
  by restricting ring/triple contractions to pair/triple-local PAO and auxiliary domains.
- Larger PNO ranks ($r_{\text{pno}} \ge 32$) motivate keeping `b_vv_pno0` resident on
  GPU across CCSD iterations so H2D staging no longer masks cuBLAS speedups on small chains.

## References

- Issue `#183`, `#184`, `#185`, `#245`
- `src/posthf/smooth_dlpno_sparse.hpp`, `src/posthf/smooth_dlpno_sparse.cpp`, `src/posthf/smooth_dlpno_sparse_cuda.cu`
- `tests/native/test_smooth_dlpno_sparse.cpp`
- `docs/developer/local_spaces.md`
