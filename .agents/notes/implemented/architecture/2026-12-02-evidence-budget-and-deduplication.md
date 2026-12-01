# Decision: Separate evidence cleanup from budget increases

Status: implemented
Date: 2026-12-02

## Decision

Issue #3417 removes execution-only streams and duplicate provenance without
changing numerical inputs, negative outcomes, sample order or replay. The
incoming-review check recognizes the specific embedded process-log envelope in
plain and compressed JSON/JSONL. It does not infer that a scientific trajectory
is disposable from its filename. The aggregate cap stays at 108,840,966 bytes.
Future increases require a separate policy PR and a permalink to explicit owner
approval for the exact change. The offline check verifies the approval record's
shape and byte bounds; reviewers verify the approver and approval text.

## Budget approval audit

The following are the actual aggregate-cap transitions in the merged commits,
not author estimates in PR descriptions. PR bodies, public reviews, issue
comments and inline comments were checked for a separate cap approval. None
explicitly approves the aggregate increase. In particular, #3348's
[approval comment](https://github.com/jinzhezenggroup/generativeqc/pull/3348#issuecomment-7270226417)
describes numerical replay, not the ceiling. Merge or scientific approval alone
was not treated as cap authorization. No historical allowances were reverted.

| PR | Merged commit | Before (bytes) | After (bytes) |
| --- | --- | ---: | ---: |
| #3178 | `cbedfc04d` | 101,151,565 | 101,568,277 |
| #3174 | `4a07b863b` | 101,568,277 | 102,602,283 |
| #3184 | `f3ced724d` | 102,602,283 | 102,877,283 |
| #3183 | `ac692c643` | 103,365,708 | 103,682,446 |
| #3208 | `6b1c07812` | 103,682,446 | 104,941,457 |
| #3218 | `eff37a623` | 104,941,457 | 106,805,175 |
| #3348 | `042126b5f` | 106,805,175 | 108,840,966 |

The intervening #3186 accounts for the gap between #3184 and #3183.

## Storage and replay audit

The indexed evidence delta from the parent of #3178 through the pre-cleanup
master revision (`e07b3378a00c5e943f6f878a32fc7dda8e5f2660`) contained 338
current files across eight families. The audit checked filenames, exact
provenance duplicates, and JSON/JSONL values (including gzip/XZ) for log,
profiler, telemetry and census candidates. CRBH20 contained the three detected
process-log envelopes. Its GPU streams merely echoed endpoint status. The CPU
streams contain periodic watchdog stacks; sampled phases are kept as counts,
while the journals retain actual completion and time-limit outcomes. The audit
also found repeated `cpu.txt` and `packages.txt` in the curvature addendum;
sharing their receipt text keeps original per-job hash bindings. The baseline
curvature receipts and the GPU trajectory `stderr.txt` streams, which include
optimizer history consumed by replay, were not bulk-deleted by filename.

| `benchmarks/results/` family | Before (bytes) | After (bytes) | Saved (bytes) |
| --- | ---: | ---: | ---: |
| `crbh20-cbs-20261125` | 275,000 | 274,223 | 777 |
| `ccsdt-rese-addendum-20261126` | 1,259,011 | 1,214,476 | 44,535 |
| `sgdml-ccsdt-pilot-20261128` | 1,863,718 | 1,861,018 | 2,700 |
| All indexed results | 108,840,966 | 108,792,954 | 48,012 |

CRBH20's four outputs and the sGDML throughput and both analyses matched the
published bytes. sGDML replay used locally extracted, hash-verified pinned
label archives. Curvature replay was byte-identical before and after the
migration. On the local platform, it differs from the published copy at six
angle aggregate values by at most `1.5e-14` degrees, including before the
migration. No run was repeated on a GPU.

## Historical recovery

Recover originals with `git show REVISION:PATH` using the full pre-cleanup
revision above. Verify byte count and SHA-256. Normal replay uses current local
files, never this recovery procedure. CRBH20 originals are pinned in its
`acquisition.json`. Other replaced originals are listed below; paths are
relative to the named family under `benchmarks/results/`.

| Family | Original path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Curvature addendum | `provenance.json` | 115890 | `6edaa615b36a2bc0396c4a0d9c58a64055f240527ae5275988c6c6324b805e59` |
| Curvature addendum | `superseded-cpu-difluoro.json.xz` | 780 | `7912018246d5d7f2848d62fe46904a0a24c4a6c163c41191aec4658c0705bfc6` |
| Curvature addendum | `superseded-cpu-formic.json.xz` | 804 | `36171f3e2beb68a694e2e46938165ecaf9d744891e5d97b32c65355dacb71b39` |
| Curvature addendum | `superseded-cpu-medium-resume40.json.xz` | 408 | `c33e53b8dc84cd7a98929d8932d92a7ca1c4daf91be795a5db971c58d6ce9ea8` |
| Curvature addendum | `superseded-cpu-medium.json.xz` | 1532 | `9ce73defe7d942fa34c5a87797561c32d7702c516e239c803124b503660b45f2` |
| Curvature addendum | `superseded-cpu-nox.json.xz` | 720 | `6104fac26c56b885abdd51647caa38027c7b3cec81c7325af576edd5c1ab5e74` |
| sGDML pilot | `gpu/received/tune-v1/nvidia-smi.txt` | 1682 | `353aa86cb8896d718691b29c82f429efbeb0cb6af88fd365dfca9ebad427965a` |
| sGDML pilot | `gpu/received/measure-v1/nvidia-smi.txt` | 1682 | `9d0db0cf88b1fcf3e43c350a698767660cb1e1d641d8d5450af5992a3a5712af` |
| sGDML pilot | `gpu/received/{tune-v1,measure-v1}/library-identity.txt` | 65 each | `5b476f1480ef1d75d6c9d48b867617c73fbec9735cc063b8edbb1047b0d0a8e2` |
| sGDML pilot | `gpu/received/{tune-v1,measure-v1}/library-sha256.txt` | 169 each | `112c3111fb0eb425aca2b3408883583413f4bd590e9da62ca0dda48c4ba17444` |
