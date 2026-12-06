**Stage 2, round 2: optimization plan (Claude designs → Codex executes).** User instruction, 2026-12-06T00:46:44Z: "主要由你提出详细的改进方案，codex去执行". This plan is the design. You implement and measure it, and report deviations instead of redesigning. If the code contradicts the plan, stop that item, write down the evidence, and continue with the next item.

**Technical basis.** Read these first. They are read-only code analyses of master `12b414de5` with `path:line` citations, marked verified ([V]) or inference ([I]). Treat [I] numbers as hypotheses to measure.
- `$S/design-A-direct-lr.md`: Direct LR erf K, MD-J, incremental ΔD.
- `$S/design-B-fitted-df.md`: the fitted DF erf force, dense-layout raw generation, and the spectral response.
- `$S/design-C-scf-setup.md`: per-build overhead, preparation, resident AO, build counts.

## 0. Where C1 left us (your measurements; projections are internal only)

- **DF exact route.** P1b shared population plus replay, with P2, gives 2.373 s at L3 and 2.859 s at L5, saving 3.99 s. The raw audit passed. This is a PR candidate, pending Claude's C1 review.
- **DF fitted.** Only the P3 wider derivative panel helped, by about 25–28 ms. P4 regressed, by −108 ms at L3 and −117 ms at L5, and is retired. The P3 packed-B raw lease never engaged and is retired; F1 supersedes it.
- **DF projection.** Development points are about 1.127 at L3 and 1.114 at L5. The fitted path needs about 8% more saving to reach the tune boundary. Design target: about 15% total on the ordinary fitted endpoint, which is ≥117 ms at L3 and ≥187 ms at L5 including P3-tile, for margin.
- **Direct.** P5 saves 90 ms at L3 and 249 ms at L5. That leaves 27 ms at L3 and 255 ms at L5 to the tune boundaries; the round target is a point of about 1.30.
- **User decision, 00:45:14Z:** no replay on ordinary Direct; P5 and P6 first.
- **Retired:** P1(a) (bounded fallback source, about 8× slower, with a changed predicate), P4, and the P3 packed-B lease.

## 1. Fitted DF track (the binding constraint), in priority order

The controls use the dense forward layout (storage enum 0), `auxiliary_tile = min(naux,128)`, a spherical 6-31G(d) basis (frame 9: n=122, naux=743), and a rank-deficient erf metric on the spectral-occupied force route (design-B §0).

**Before timing any switch below**, read in a trace that it actually engaged. A switch that never fired earns nothing; P3 and the P4 gate are the lesson.

**F1. Dense erf raw lease** (design-B §1.4, R1). No change in numerics.
- **Fill.** In the rank-deficient dense branch of `materialize_generated_tensor`, gather the lower pairs of each raw prep panel into a new immutable packed `[p(μ≥ν)][Q]` tensor owned by the erf plan (a new field `truncated_raw`). This adds no integral work.
- **Consume.** Pass it to the force through a NEW `CudaDfOccupiedResponseView` field. **Never through `packed_raw`**: that trips the occupied rejection and drops `range_shell_eligible`. The `read_values` branch unpacks from it instead of regenerating.
- **Capacity.** Quote it with the erf owner: n(n+1)/2·naux·8, about 45 MB on frame 9. On a refused quote, allocation failure, packed storage, full rank, batch > 1 or `GENERATIVEQC_DF_RAW_REUSE=off`, fall back to the unchanged regeneration.
- **Acceptance.**
  - The diagnostic hash of P (rr×naux) is bit-equal with the lease on and off.
  - Trace: lease slices = naux; spectral packed raw panels = 0.
  - Forced refusal falls back. The lease never engages on full-rank or packed owners.
- **Expected:** −55 to −63 ms per endpoint at both levels (bound: 63.8 ms measured).
- **Measure F1 alone first, before F2 lands.** It is the only bit-identical fitted item, so it can become a clean PR even if F2's parity qualification takes longer.

**F2. Packed lower-pair raw generation for dense owners, full and erf** (design-B §3.4a, R3). This is the largest fitted lever.
- **Why.** Dense prep evaluates both (μν|P) and (νμ|P). The packed erf regeneration costs 63.8 ms against 104 ms for dense prep.
- **Change.** Generate n(n+1)/2 pairs per panel, whiten in packed form (B_p = A_p·R, which also halves the GEMM), then expand into the dense `three_center` with `launch_unpack_df_values(…, auxiliary_major=false)`.
- **Combination with F1.** For the erf owner, the packed A is the F1 lease, so F1+F2 share the fill. Deduct shared costs once.
- **Numerics.** B becomes exactly μν-symmetric, an ulp-level change; thresholds stay as they are. Required checks:
  - max |ΔB| and the forward-energy difference against master per control;
  - SCF energy and forces against master and the operator-matched oracle under the frozen caps;
  - identical iteration and physical Fock counts;
  - the full-rank whitening on packed rows;
  - the dense-tile row-straddle logic.
- **Expected:** −80 to −105 ms per endpoint at both levels [I].

**F3. Batched spectral algebra** (design-B §4.1, R2).
- **erf.** Replace the per-Q GEMM pairs and unpacks (about 5·naux launches) with `launch_project_packed_df` from the F1/F2 packed A plus one GEMM for all P_Q, and one strided-batched GEMM per block for W_Q.
- **Full K.** Do the same for its per-Q loop.
- **Acceptance.** Roundoff-level reordering is allowed. Forces stay within the caps against master and the oracle. Test r=1 and tail blocks.
- **Expected:** erf −20 to −30 ms; full K −10 to −20 ms [I].

**F4. Capacity-driven spectral tile** (design-B §2.2, R4). This supersedes P3's fixed 128.
- **Change.** `min(naux, panel_capacity)`, optionally capped at 512, keeping the existing halving retry.
- **Tests.** Run under a squeezed budget so the retry halves the tile. Report the tile size actually used.
- **Expected:** −10 to −20 ms beyond F1 [I].

**F5. Preparation redundancies, both arms** (design-C, options 2–4). Each must be bit-identical, checked on final energies, forces and SCF history.
- **(a) AO-map discovery on device.** Probe `GENERATIVEQC_CUDA_KS_AO_DISCOVERY=device` first, with no code change; compare `discovery_seconds`. It removes one synchronizing round trip per tile.
- **(b) Spatial grid ordering** off the host critical path.
- **(c) Other redundancies:**
  - the unused core-Hamiltonian guess;
  - Hückel atomic solves recomputed every geometry;
  - seed validation's two GPU eigensolves and host O(n³) products;
  - duplicated one-electron integrals in the DF LR provider;
  - per-geometry cuBLAS/cuSOLVER handle creation.
- **Expected:** about 15–40 ms at L3 and 30–80 ms at L5 per endpoint, summed over (a)–(c) [I].

**F6. Small per-build items** (design-C, options 6–7).
- Probe `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=1` together with `…_REDUCTION=ordered`. Both are needed; the first alone changes the reduction order.
- Drop the masked copies.
- Adopt only if bit-identical. Expected 1–6 ms; low priority.

**F-probe. Attribute the erf derivative contraction (no code change).** It takes 69.8 ms against 10.7 ms for full K, and F1, F3 and F4 barely touch it.
- On one fitted control, record per-class launch times for the erf and full-K derivative contractions.
- Record which variant (warp or compact) and which lowering (Rys or Boys polynomial) the LR classes actually take. Design-B §2.3 could not settle this from the code.
- Together with the R5 ablation below, this tells Claude how much of the gap is screen, schedule or operator. A design for that gap comes after the data.

**Ablation only, never adopted in this round:** LR force screen `GENERATIVEQC_DF_SHELL_SCREEN_ABS=1e-10` (design-B R5). It adds an omission to the LR force. Record its time and force deltas for information. Adopting it would be a screening change and needs Claude's review.

**Deferred:**
- resident AO for ωB97X (design-C option 1). It needs a batched point launcher and force-memory handoff; worth at most 25 ms at L3 and 68 ms at L5;
- overlapping the full and erf force calls;
- packed-single storage as a production route. A zero-code `GENERATIVEQC_DF_VALUE_STORAGE=packed-single` endpoint probe is allowed for information.

## 2. Direct track, in priority order

**D0. Untraced ground truth, before any Direct code.**
- **Configurations:** tune 1941, tune 9 and the bin-0 control, at L3 and L5.
- **Per action:** record untraced CUDA-event or nsys time for J, full K and LR, without `GENERATIVEQC_DF_TRACE`. The census disables MD-J and adds atomics.
- **Also record:**
  - `diagnostic.schedule` (does it read `md-j-primitive/retained-k`?);
  - `materialized_value_launches`;
  - the generated-K admitted counts (`fp64_work_count`, `admitted_shell_counts`).
- **Already settled; do not re-investigate:**
  - The 22.3 M figure is the 8-control mean. 1941 has 35,158,305 unique positions with 31,228,167 retained.
  - The 613 ms/build is frame 1941, whose LR is about 450 ms/build.
  - The untraced replay control already bounds LR.

**D1. LR through the existing Rys engine in a new geometry-only mode** (design-A Option 1). This is the largest Direct lever: the LR action is about 290 ms/build, about half the Direct endpoint.

**Gated: do not implement D1 until Claude's C1 review says go.** After P5, Direct is only 27 ms (L3) and 255 ms (L5) from the tune boundary, and P6 is already being measured. The fitted DF track is the binding one and gets the implementation effort first. Claude decides D1 at C1 from two inputs:
- the projection with P5 + P6 (+ D2);
- the Rys class timings in your P1(a) attribution probe. If that probe ran the LR Rys kernels with density gates on, their time is a floor for geometry-only mode.

If cleared, D1 is:
- **Changes:**
  - Add `geometry_only` to `DirectRysValueLaunch`.
  - In the LR-only kernels actually dispatched (small_lr, subwarp_lr, warp_lr, cta for dddd):
    - skip the system and shell density gates;
    - set `prim_tol = 0`;
    - make `rys_shell_quartet_survives` skip its density reads.
  - Feed it the LR topology, and canonical AO bounds mirrored so both triangles carry the canonical `first ≥ second` value, with canonical shell keys and sort order.
  - Disable the asymptotic `direct_rys_lr_equals_full` shortcut in this mode.
  - Refuse to non-canonical, f-shell or UKS cases unless they are separately qualified; they fall back to the canonical route.
- **Hard acceptance: retained-set coverage.** Compare a per-bucket AO-quartet census (reduced per warp) with the canonical `canonical_values_visited` on every tested geometry.
  - **Equal:** continue.
  - **Strict superset** (every canonically retained AO quartet is evaluated, plus extra ones, as a shell-granular kernel may do): report the excess count and its work cost, then continue to parity. Extra quartets only remove omissions; that is a tightening.
  - **Any canonically retained quartet missing:** stop at a Claude checkpoint. That is a screening-predicate change.
- **Parity tests:**
  - K_LR matrix against canonical (max-abs and relative), on a dddd-containing molecule, at ω=0.3 and at one other ω;
  - SCF energy within 1e-10 Eh, with identical iterations and convergence flags;
  - endpoint E+F under the frozen Direct caps against the oracle.
- **Expected:** −170 to −240 ms/build, about −2 to −3 s per endpoint [I]. If its s/p/d timing disappoints, write up design-A Option 3 (generator-attenuated streaming K) as a proposal for Claude; do not implement it.

**D2. MD-J for Direct J.** Only if D0 shows that plain (untraced) endpoints do not run MD-J (design-A Option 2).
- Fix the admission, in the ledger and optional-Coulomb promise, within the existing 128 MiB cap.
- Test J parity against generated J, plus endpoint energies and iterations.

**D3. P6, as you designed it.** Measure it as a prototype only; any P6 PR needs Claude's review first.
- **Expect no LR saving.** Under the canonical predicate, ΔD does not reduce LR work (design-A §4.3, [V]). Also test the variant with LR on full D every build, which removes the LR anchor and its rounding chain at zero cost.
- **Record:**
  - `delta_builds` and `incremental_energy_full_builds ≥ 2`;
  - the canonical probe;
  - how incremental and closing builds count in `iterations`, `fock_builds` and the three stage counters.
- **Grid gate.** Admission is by workload. Decide the `grid_spec == default_grid_spec()` gate explicitly: either justify keeping it, or replace it with a workload criterion.
- **PR description** (paper session): state the admitted scope, in particular Direct ωB97M-V with VV10, and whether grid level 5 is admitted.

**D4. Fused full+LR K.** Not in this round. Revisit only if D1+D2+D3 leave Direct short.

## 3. PRs from C1 (after Claude's C1 review of your report)

- **DF exact-LR:** P1b shared canonical population plus GPU replay, together with P2 early refusal. This is the DF exact-LR correction only. Never ordinary Direct.
- **Direct:** P5 compact XC (4096-point SCF tile).
- **Process:** usual issue, PR, njzjz-bot review, CI and merge. Write the scope sections per the phase-B brief, with no stage-2 numbers or targets in outward text.

## 4. Measurement protocol (unchanged from phase B)

- **Cohorts:** the same off-block cohorts (21 configurations; 8 fitted controls; 13 exact; Direct 21), at L3 and L5.
- **Pairs:** alternating cold pairs repeated until the spread is below the claimed saving. Plain E+F for cost, separate traces for attribution.
- **Checks:**
  - frozen caps against the operator-matched oracle;
  - route identity, iteration counts and physical Fock counts unchanged;
  - peak live bytes reported, within the quoted capacity where an item adds memory by design (F1 about 45 MB resident, F4 the response scratch), and unchanged otherwise.
- **Order of measurement:**
  1. Each item alone.
  2. Then one combined DF build (F1–F5 adopted subset) and one combined Direct build (D1/D2/D3 adopted subset plus P5), measured once, with shared savings deducted once.
- **Projection:** your review-1 model with measured endpoints, for all four arms, tune and development. Internal only. Proceed to C2 only if, at both levels:
  - the projected DF tune lower bound is > 1.2, with its point at least 0.02 above the tune boundary;
  - the projected DF development lower bound is ≥ 1.22;
  - the projected Direct tune point is ≥ 1.30.

  Otherwise stop at a Claude checkpoint with the shortfall and the measured headroom left.

## 5. Order of work

1. **Before any Round 2 GPU work:** finish and archive what addendum 4 started (the queue, the field check, the P1(a) attribution, P6, and C1). Then stop at C1 as briefed. Claude reviews C1 and replies with go/no-go for the §3 PRs.
2. **GPU probes with no code change:** D0, F-probe, F5(a), F6, the R5 ablation and the packed-single probe. Run them while you implement F1–F4.
3. **Implementation, on separate diagnostic switches and branches from the latest master:**
   - F1 first, measured alone;
   - then F2 (sharing F1's fill);
   - then F3, F4 and F5(b,c);
   - D2 if D0 calls for it;
   - D1 only after Claude's go.

   Measure in that order.
4. **Checkpoint R2-C1.** Report per-item results, the combined results, the projections and the PR candidates, then stop for Claude.
5. **PRs** for items Claude clears, then C2 (all merged, gate build plan) and stop.

## 6. Carried requirements for C2 and the gate (paper session)

- **Gate manifest.** Add `stage2/phase-b/gate_run.py` and `remote/launch_streams_checked.py` to `gate-inputs.sha256`, accept the `remote/` path in `gate-run.sh`, verify both at launch, and report both hashes.
- **Launchers.** The re-measure and the extension block both launch through `launch_streams_checked.py`. Name the scripts used in the C2 report.
- **#3567 audit on the gate build.** Report the number of numbered units in the build tree, the number the audit read, and why they differ from the 32 generated source files.
- **Fields.**
  - The gate-round field counts (nonzero fails the gate) and the environment receipt, per `0a8f45044` and `a17ca67e4`.
  - If P6 is in the build: per grid level, the number of Direct records with `incremental_direct_jk` None and the number with `active` true.
- **Unchanged:** the worker hash stays `8619baf3…`, along with every rule of the phase-B brief and addenda 1–4. No paid Job without the user's in-session confirmation. Never touch measure-block or extension-block reactions. Never loosen numerics, thresholds, gates or caps.
