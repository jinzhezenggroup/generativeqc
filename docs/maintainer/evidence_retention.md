# Scientific evidence retention

GenerativeQC keeps the independent fixtures and numerical/performance evidence
required by [the validation protocol](validation.md). Storage policy
does not change tolerances, reference independence, statistics or promotion
gates. Three classes have different lifetimes:

| Class | Examples | Retention |
| --- | --- | --- |
| Scientific references | `tests/reference_data/`, `tests/data/`, audited `upstream/` sources, `manifests/` provenance, generator inputs | Versioned permanently; tests work without an artifact service |
| Accepted benchmark evidence | Reproduction commands, source/equation/schedule identities, hardware/software versions, comparison samples, errors/residuals, memory, decisions and negative results | Compact reviewed records in `benchmarks/results/` |
| Transient runs | Retries, stdout/stderr, test XML, temporary checkpoints, profiler databases, scheduler receipts, compiler products | `.artifacts/`, build directories or external artifacts; excluded from Git by default |

"Accepted evidence" describes reviewed storage. It may document a rejected or
inconclusive candidate; it does not imply production promotion. Scientific
solver trajectories in NPZ files differ from temporary restart checkpoints.
Fixture location and explicit justification take precedence over suffixes.
Audited Libxc source snapshots remain versioned and unchanged.

## Retain information according to its consumer

An old report is not a permanent scientific fixture merely because a test hashes
or unpacks it. Review the actual consumer before retaining a campaign:

- **Independent inputs and regression references:** keep the exact numerical
  values required by current scientific tests, with provenance and offline access
- **Live numerical or performance claims:** retain the full-precision values,
  paired timing samples, cohort identities, failures and protocol needed to
  recompute the claim. Share repeated provenance instead of copying it per sample
- **Historical engineering reports:** keep readable Markdown with the question,
  decision, source/input identities, commands, gates, failures and limitations.
  Already-published full reports may leave the current tree when an exact verified
  Git snapshot makes them recoverable and no active numerical consumer needs them
- **Transient diagnostics:** summarize material failures and keep full build/test
  logs, retries, profiler streams and generated products in ignored run storage

Use the existing Git snapshot and restoration schemas for historical reports.
Pin the full published commit, original path, byte count and SHA-256; retain dirty
source reconstruction where needed. A local blob or an unmerged PR head alone is
not a durable history anchor. Verify recovery before retiring a payload and update
its current links, policy rows and consumers in the same change. Do not leave a
live publication manifest pointing at an intentionally archived member.

Ordinary archive unit tests use small synthetic data and temporary repositories;
hash/count-only tests must not force whole historical campaigns into every
checkout. Actual history recovery is a separate audit. It may require an explicit
fetch in a shallow clone; restoration never fetches implicitly. Current scientific
fixtures and normal offline tests must not depend on that history fetch.

This reduces checkout and routine CI payload, not the size of an existing full
historical Git clone. It does not authorize history rewriting or external uploads.

### Provenance granularity and JSON representation

Retain a measured full commit SHA, dirty-state reconstruction patch when needed,
runner identity, compiler/library identities, package versions and relevant build
options once per source/environment. Timing rows refer to that shared identity.
Do not copy a whole Git tree census, installed SDK file list, package-file census
or compiler command stream into every run. Keep observed verification counts,
failures and original stream hashes in the compact record. Already-published full
censuses can use verified Git recovery; new raw streams stay in ignored artifacts.
Hashes alone do not recover dirty source or independent numerical reference data.

Choose storage after choosing the information to retain:

| Content | Representation |
| --- | --- |
| Small decisions, protocols, versions and identities | Readable JSON or Markdown |
| Paired timing samples and bounded structured records | Shared JSON records; compress when material |
| Dense homogeneous numerical arrays | Typed NPY/NPZ with shape/dtype, provenance and numeric checks; never object arrays/pickle |
| Source/environment censuses, compiler/profiler/scheduler streams | Compact counts/diagnostics/hash in Git; full stream in ignored artifacts or verified published history |

JSON whitespace and repeated field names compress well. High-entropy per-file
hashes do not. Changing every `.json.xz` file to another format does not address
unnecessary provenance retention. Avoid JSON embedded as strings inside JSON
when a structured value or shared record is sufficient. Never round values, turn
integers into floats, discard negative runs, or change sample ordering to reduce
storage. A format change needs consumer updates and new storage hashes; it is not
a new scientific qualification.

Audit the actual indexed corpus before deciding on a format change:

```bash
python tools/evidence.py audit-json --revision HEAD \
  --output .artifacts/json-storage-audit.json
```

The read-only audit reports stored/expanded/minified bytes and equal-level gzip/XZ
estimates separately. Minification preserves number and string tokens. Failed
decodes are reported, not silently counted as savings. Estimates exclude new
metadata and do not authorize automatic migration of checksum-bound consumers.

For completed campaigns without live file-path consumers, consolidated historical
measurements use the [benchmark inspection tool](../../benchmarks/README.md).
Keep all original numerical records and a verified recovery inventory for the
old paths/scripts. Active numerical consumers must retain offline inputs and
acceptance checks; do not make normal CI fetch history just to pass a storage test.

## Shared storage for necessary publication records

Repeated source-file censuses may share a complete path table and base/delta
maps while retaining all original JSON fragments. The
[source-census reader](../../benchmarks/results/shared-source-censuses-20261108/README.md)
checks exact original JSON bytes and can reconstruct and hash-check original XZ
transports for compressed-identity consumers. Member descriptors, physical storage
bindings and current consumers must move together; this adds no Git-history or
network dependency to offline replay.

Retained datasets that still have numerical consumers use the shared plain/gzip
reader and the publication's declared role/path, rather than campaign-specific
decoders or hard-coded `.json` filenames. For example,
`load_publication_record(directory, role="samples", name="samples.json")` verifies
declared stored hashes and resolves the plain or gzip member. It verifies storage;
`validate_publication` and the campaign's scientific tests still enforce acceptance.

The shared compactor authenticates all original members, resolves child parts
before parent records, and updates their attachment/part bindings together. It
preserves scientific number tokens, sample ordering, strings and scientific
identities, editing only declared storage paths, sizes and checksums. Leaves
without metadata changes retain their exact decompressed bytes.

The first local pre-commit hook automatically compacts touched, staged
publications. Eligibility is an explicit storage contract, not a directory-wide
rule: a tracked `publication.json` using `generativeqc.benchmark-publication.v1`
(or its historical `vibeqc` spelling), a measured source revision/dirty state,
and declared `evidence` or `samples` JSON members of at least 128 KiB. New members
of an eligible publication need no per-file allowlist. Consumers must use the
shared publication reader before adopting this contract. Gzip output has zero
mtime and no original filename; existing compressed members are not recompressed
unless their declared child-storage bindings must change.

The hook runs before whitespace/JSON formatters, writes visible working-tree
changes, and stops the commit with review/restaging instructions. It never stages,
commits, measures, fetches or uploads anything. Apply normal source/JSON formatting before computing publication hashes; a later
formatter edit invalidates those identities and requires explicit republication.
The mutating hook stops immediately after a change so later formatters are not
invoked with retired plain paths. Stage the complete publication
(including removals/new companions and its manifest) and any updated legacy-review
metadata, review the diff, then commit again. The tool refuses visible index versus
working-tree differences and untracked dependencies; pre-commit's own unstaged-edit
stashing/restoration still applies. Do not partially stage an evidence bundle.
If that restoration conflicts, pre-commit restores the original tracked bytes and
may leave an untracked generated gzip companion. A retry can reuse an exact,
verified deterministic companion without rewriting it. A differing companion is
preserved and requires inspection; the hook never deletes or overwrites it.

Unsupported custom manifests and ordinary loose JSON are reported as outside
automatic scope. README files, scripts, source, inputs, reproduction patches,
summary-only data and unrelated compressed files are not selected. For example,
a campaign-specific `references.json` is not automatically eligible just because
it is large. Its consumers and any hash-pinned retention exceptions need an
explicit storage migration first. Compression never establishes scientific
acceptance or justifies retaining unnecessary reports or embedded logs.

All selected bundles and legacy-review updates are planned before mutation.
Unknown schemas/roles, unsafe or mixed paths, duplicate JSON keys, malformed or
truncated JSON/compression, stale identities, incompatible record parts, cycles,
companion collisions and unknown attachment targets fail closed when compaction
is needed. Input limits bound each stored member to 16 MiB, each expanded JSON to 32 MiB,
and a batch to 64 MiB stored / 256 MiB expanded / 4096 members (512 per bundle).
JSON nesting is capped at 64 levels and two million structural tokens; XZ decoding
has a 96 MiB memory limit (including the decoder overhead for existing 64 MiB dictionaries). Concatenated/trailing compressed streams are rejected.
Large inputs outside these bounds require a separately reviewed storage layout.

A batch write failure rolls back all files; original bytes are kept
in a recovery directory until the new companions and metadata are verified.
Each metadata replacement is atomic; the filesystem does not provide a single
atomic multi-file rename. A hard interruption or failed rollback leaves a
recovery directory and blocks another run until manually inspected. Never remove
that directory without recovering or verifying its retained originals.

CI retains a separate read-only check. Manual use is also available:

```bash
python tools/compact_evidence_publications.py --check
# Explicit source-archive/manual migration (no implicit staging):
python tools/compact_evidence_publications.py \
  --publication benchmarks/results/my-campaign/publication.json
# Local hook equivalent, restricted to publications containing these paths:
python tools/compact_evidence_publications.py --pre-commit \
  benchmarks/results/my-campaign/publication.json
```

An explicit publication path also works in a source archive without Git metadata.
Historical `reproduction`, `source-patch`, `input` and `summary` members are
opaque retained content: their file identities/JSON streams are checked, but
historical attachment fields inside them are never interpreted or rebound as
active storage metadata. Active dependency traversal belongs only to the declared
`evidence` and `samples` records.

Scientific acceptance remains the responsibility of `validate_publication` and
source-bound campaign tests; the compactor verifies storage, not new measurements.

## Run, inspect, publish

Benchmark writers use `.artifacts/benchmarks/` by default or require an explicit
output location. Existing `--output` arguments remain supported. Use separate
directories for repeated experiments; a working output is not a publication:

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:10:00 python tools/validate_xc.py --tier endpoint \
  --functionals PBE --output .artifacts/benchmarks/xc-run-1
```

Keep Slurm's device visibility. Record actual source identity and dirty state
at measurement time; the publishing checkout may be newer. Retain a source
reconstruction patch for dirty runs. Never infer missing historical provenance
from today's machine or manufacture a passing gate.

The publisher consumes the existing `generativeqc.validation` envelope. Its additional
`generativeqc.benchmark-publication.v1` storage manifest selects files for review:

- `source`: measured full `revision` and boolean `dirty`;
- `reproduction.command`: argument-vector form of the stable runner command;
- `files`: relative `path` and `role` (`evidence`, `summary`, `samples`, `input`,
  `reproduction`, or `source-patch`); exactly one `evidence` file is required;
- `decision`: `status` (`accepted`, `rejected`, `inconclusive`), `scope`
  (`numerical` or `performance`), and a concrete `reason`;
- `archives`: optional HTTPS `uri`, `sha256`, `bytes`, `retention`/expiry, and
  `required_for_reproduction: false` for each large debugging artifact.

The envelope retains mathematical identities, input hash/settings, measured
hardware/software/backend, raw timings, numerical errors/tolerances, residuals,
resources and stage outcomes. Inapplicable identity fields need explicit
reasons. The publisher validates existing scientific gates, computes file
sizes/checksums, rejects run debris and escaping paths, and creates a new
directory without overwriting evidence:

```bash
python tools/evidence.py publish \
  --run-directory .artifacts/benchmarks/xc-run-1/PBE-polarized-fused \
  --specification .artifacts/benchmarks/xc-publication-spec.json \
  --destination benchmarks/results/xc-reviewed-example
```

Prepare the specification from the measured run after reviewing its result.
The command writes local files only: it does not upload or authorize a GitHub
Release, tag, asset or publishing workflow. It does not infer a winner, rewrite
samples, stage Git changes or modify production selectors. Performance
acceptance still requires the comparison, numerical, endpoint, compilation and
resource gates of the validation protocol. Historical
schemas retain their original meaning; migration does not retroactively
certify incomplete provenance. The publisher adds storage metadata, not a
second numerical schema or a different promotion policy.

## Inventory and review guard

```bash
python tools/evidence.py inventory --output .artifacts/tracked-inventory.json
python tools/evidence.py check
```

The inventory lists each tracked path, byte count, SHA-256 and class, with
counts/bytes for references, accepted evidence, transients, generated products,
source and unknown files. It reads **Git index bytes**, so partially staged
files are checked exactly as they will be committed. Use `--revision SHA` on
`inventory` for a historical tree. Stage new files before checking them.

Pre-commit and CI reject tracked `attempts/`, routine logs/XML, checkpoint
suffixes, compressed profiler databases, generated binary/object products and raw
run archives (`.zip`, tar variants and `.7z`) by default. There is no global
XML/JSON/NPY/NPZ ban: scientific arrays remain contextual reference/evidence
inputs. Legacy archives that genuinely remain part of accepted evidence require
an exact-hash owner/reason exception; that grandfathering does not authorize new
archive bundles. The original
`check-added-large-files --maxkb=1024 --enforce-all` hook enforces a **hard 1 MiB
limit on every file it checks**, in both local pre-commit and all-file CI. The
index retention checker independently enforces the same cap. Entries in
`benchmarks/evidence-policy.json` can justify classification of small scientific
fixtures, but cannot waive or raise this size limit.

Keep compact summaries, raw comparison samples and reproduction commands in
Git. Group large JSON lists by workload or observable into readable companion
files; `tools.generativeqc_validation.record.load_record` reconstructs the original
record after checking each part's SHA-256 and size. No numerical values or
sample ordering are changed. Permanent array inputs can be stored as named NPY
files, preserving the original array bytes and numeric identity checks.

The same retention checker also enforces the optional
`benchmark_results_max_bytes` policy field across **all** indexed files under
`benchmarks/results/`, including manifests and summaries. Its current budget is
108,840,966 bytes. The
[rMD17 DFT label-production pilot](../../benchmarks/results/rmd17-pilot-20261129/README.md)
adds 2,035,791 bytes to the prior 106,805,175-byte limit. The
[sGDML CCSD(T) label-production pilot](../../benchmarks/results/sgdml-ccsdt-pilot-20261128/README.md)
adds 1,863,718 bytes to the prior 104,941,457-byte limit. The
[CCSD(T) equilibrium-geometry addendum](../../benchmarks/results/ccsdt-rese-addendum-20261126/README.md)
adds 1,259,011 bytes to the prior 103,682,446-byte limit. The
[conventional CCSD(T) force follow-up](../../benchmarks/results/ccsdt-external-forces-conv-20261126/README.md)
adds 316,738 bytes to the prior 103,365,708-byte limit. PR #3174 raised the
earlier 101,151,565-byte budget by 1,034,006 bytes for the
[external CCSD(T) force evidence](../../benchmarks/results/ccsdt-external-forces-20261125/README.md).

Earlier increases include an exact 2,171,627-byte addition for
the [two approved HF/DFT figure datasets](../../benchmarks/results/paper-hfdft-cold3-20261115/README.md),
including their original measurements, readable tables and source reconstruction.
A separately approved 377,467-byte increase retains the complete 377,913-byte
[Direct J/K runtime-policy qualification](../../benchmarks/results/issue597-direct-jk-policy-20261114/README.md)
in PR #3095, using the prior 446 bytes of remaining capacity. A separately
approved 91,884-byte increase retains the complete R1 force evidence and its
lossless historical storage reconciliation in PR #3090. PR #3083 explicitly
proposes a further 73,745 bytes for its two compact retained native
Hessian/saddle records: the 66,270-byte machine-readable evidence and
7,475-byte explanatory README. Those original bytes preserve source identities,
bounded failures, unresolved gates and historical numerical controls; the
allowance does not authorize new raw-array/log dumps or external uploads.
This exact combined
indexed total adds no unallocated headroom and preserves the original raw evidence,
per-file limit, incoming-review budget and scientific checks.
Many individually sub-limit files cannot
bypass this aggregate guard;
classification exceptions cannot waive it. Permanent fixtures under
`tests/reference_data/`, `tests/data/`, audited `upstream/` sources and
`manifests/` provenance are not counted. Reduce unnecessary storage first.
An increase requires a separate policy PR with no `benchmarks/results/`
changes. Record `benchmark_results_budget_approval` in the policy with
`previous_bytes`, `approved_bytes` and an `owner_approval` permalink to a
GitHub comment or review explicitly approving the new ceiling. CI compares
against the tested base and checks the record and separation offline. Policy
reviewers must verify the approver's authority and the linked approval text.

The 2026-09-21 checkout trim moves 15 non-test-consumed legacy evidence archives
(4,840,512 bytes) out of the current tree while preserving exact
Git-object recovery identities in `benchmarks/results/retention-2026-09-21/migration.json`.
Publication-bound records, live summarizer inputs, indexed f-shell reports and
test-consumed permanent evidence archives remain in Git. This does not rewrite
history, weaken scientific gates, or authorize a Release.

Full logs, retries and profiler traces belong in `.artifacts/` or external
storage. Do not compress them, rename them or split binary archives into chunks
to bypass the limit. New benchmark archive paths are also ignored by default.

## Incoming evidence review

The `check-change` command compares the staged index with an **explicit local
base revision**. The PR pre-commit workflow supplies the event's base SHA after
checking out the integration tree, so this checks the whole PR rather than only
its last commit:

```bash
# Stage the intended changes first. No fetch is performed by this command.
python tools/evidence.py check-change --base HEAD \
  --output .artifacts/evidence-change-review.json
python tools/evidence.py audit-campaigns \
  --output .artifacts/evidence-campaigns.json
```

`change_review_max_bytes` in the retention policy is **2 MiB per change set**.
This is an engineering review budget, not a scientific tolerance. It counts the
complete new contents of added or modified `benchmarks/results/` files, including
publication metadata. Unchanged historical files and permanent reference roots
are not charged. Deleted files are reported separately and provide **no credit**;
renaming, copying, or splitting data cannot hide its incoming size. The command
also runs the existing full-tree classification, checksum, per-file and aggregate
checks. Local ordinary pre-commit still runs those full-tree checks; use the
explicit command above for a local change-budget preflight. Missing base objects
fail instead of silently checking only the last commit or fetching history.

An exceptional measurement set can exceed this review budget only through
explicit per-file entries in the existing policy `exceptions`: retain the exact
`sha256`, a nonempty `owner` and scientific/storage `reason`, and add
`"review_change": true`. An ordinary classification exception is not automatically
a change-budget waiver. Changed bytes invalidate the old justification. Such
entries never waive the hard 1 MiB file cap, the checkout aggregate limit, or any
scientific acceptance criterion. A policy edit is itself part of PR review.

New or modified JSON or JSONL (plain, gzip or XZ) containing nonempty
`launch_records` or Chrome-style `traceEvents` arrays, or embedding `.txt`
process logs as strings in a `process_output` object, needs an exact-hash
retention justification. Renaming the file to `summary.json` does not evade
the check. This does not cover numerical arrays, NPZ inputs, structured
failure diagnoses, unsuccessful trials, or negative results.
An unchanged historical payload does not retroactively fail this new-change
check. Other legacy formats still require human audit; passing this storage
check is not proof of complete scientific provenance.

The campaign audit lists each result file's bytes/hash and every family's
counts/bytes. Its review status distinguishes complete hash-bound publication
inventories, exact-hash policy justifications, obvious transient/build files and
**manual-review** records. Unlike the coarse location-based inventory, arbitrary
JSON is not reported as reviewed just because it lives in `results/`.
`publication-bound` describes byte linkage, not independent validation of its
scientific claims. A manual-review status is **not permission to delete** data:
check test/production consumers, numerical samples, negative results, source
identity and recovery before any migration. Audit output is ignored local data,
not another bulk inventory automatically committed under `results/`.

### Legacy large-evidence review

The current checkout also carries a hash-bound review of every retained
`benchmarks/results/**` file at or above 128 KiB in
[`benchmarks/legacy-evidence-review.json`](../../benchmarks/legacy-evidence-review.json).
Each row records the exact path, byte count and SHA-256 plus a storage role and
one of the policy's retention classes (`required-compact-accepted-evidence` or
`test-reference-input`). Family metadata names an owner, a concrete review
document and the reason the large records remain in Git. This is a storage
classification, not a new numerical acceptance decision.

The root review file is now a **stable v2 index**, not a mutable ledger.
Each experiment owns `benchmarks/evidence-reviews/<family>.json`, which
contains its original owner, rationale, review document and hash-bound file
rows. The retention checker assembles these files deterministically and
enforces the same complete coverage, size, digest and review-document gates;
a missing or corrupt shard fails closed. New experiments create only their
own shard, so unrelated pull requests need not edit one global JSON.
The publication compactor updates only the owning family's shard. No generated
aggregate is checked into Git.

`tools/evidence.py check` requires complete coverage at the threshold configured
in `benchmarks/evidence-policy.json`. Missing review data, a changed hash, a
missing review document or a newly tracked large result fails closed. The 128 KiB
review threshold is intentionally below the separate hard 1 MiB file cap and the
2 MiB incoming-change budget: it makes legacy retained volume auditable without
turning every small JSON measurement into permanent policy metadata.

The [final-flow retention snapshot](../../benchmarks/results/retention-488/README.md) moves
progress/journal execution streams and four unreferenced root-level legacy dumps
out of the checkout while preserving their exact bytes in existing ancestor Git
objects. Clean samples, numerical/resource gates, independent inputs, summaries
and decision records remain in the normal tree.

All active source-tree benchmark CLIs route `--output*` destinations through the
shared `raw_output_path` guard, including directory-producing experiment and
resource-planning runners. Direct or symlink-aliased output into this checkout's
`benchmarks/results/` is rejected during argument parsing before calculation.
The shared `write_result` helper checks again before writing. Explicit scratch
destinations and existing `.artifacts/` defaults remain supported; use the
separate publisher to retain selected measurements. A structural test scans live
`benchmarks/**/*.py` runners so a newly added unguarded output parameter fails CI.
Frozen reproduction scripts already retained under `benchmarks/results/**` are
historical evidence and are deliberately excluded from this live-writer rule.

Rationale and scope: [incoming-evidence admission decision](../../.agents/notes/implemented/architecture/2026-09-19-incoming-evidence-admission.md).

## Restoring historical oversized archives

The [size-limit migration](../../benchmarks/results/retention-size-limit/migration.json)
records the path, original revision, bytes and SHA-256 of removed archives. The
current tree is smaller; existing Git history has **not** been rewritten and a
full clone still contains those historical objects. Restoring one for inspection
does not download or execute anything:

```bash
python tools/restore_retained_evidence.py \
  benchmarks/results/issue284-occupied-exchange/raw-evidence.zip
```

The default output is `.artifacts/retention-restore/` followed by the original
path. It must not already exist. A shallow clone may need to fetch the revision
recorded in the manifest. For a bundle with `raw-evidence.manifest.json`, pass
that restored archive to `tools/unpack_evidence.py --archive PATH --output NEW_DIR`.
Small test-consumed archives remain in the current tree. Historical numerical
claims retain their original identities and limitations; the migration itself
is not a new scientific qualification.

## Historical report snapshots

The [checkout snapshot](../../benchmarks/results/retention-checkout/README.md)
uses **existing ancestor Git objects**, not a Release or external archive.
Its `generativeqc.git-snapshot.v1` manifest pins the original full commit SHA and
inventories every original path, size and SHA-256, plus total files and bytes.
Concise summaries and test/production consumers remain in the current tree.
Historical Markdown links point to pinned Git revisions rather than missing
checkout files. Restore the complete snapshot before inspecting its original
campaign manifests or explicitly running historical reproduction scripts:

```bash
python tools/restore_retained_evidence.py --all \
  --manifest benchmarks/results/retention-checkout/snapshot.manifest.json \
  --output .artifacts/retention-snapshot
```

All members are verified before creating a new destination. Invalid identities,
unsafe/duplicate/conflicting paths, missing objects or checksum/size mismatches
leave no partial destination; existing files/directories are never overwritten.
Omit `--all` and provide an original repository-relative path to restore one
member. The legacy default migration and evidence-archive manifests still work.

The helper does not fetch, including promisor-object lazy fetches, upload or
execute anything. Missing history requires an explicit user-controlled Git
fetch; source archives without `.git` need a Git clone. Full-clone history must
remain available for recovery; cleanup does not rewrite it or reduce its size.
No new release, tag or external storage is necessary. Normal tests/builds remain
offline and do not depend on fetching these historical snapshots.

## External artifacts and expiry

CI uploads `.artifacts/` as debugging output with 14-day retention when present.
Full stdout, test XML, profiler databases and retries may go there. Compute
SHA-256 before upload; reference the immutable Actions run/artifact ID, checksum
and expiry from the publication when it helps explain a decision. Longer-lived
external storage requires separate, explicit user authorization, with checksums
and retention policy recorded. A cleanup or benchmark task does not authorize
creating GitHub Releases, release tags/assets or dispatching publishing workflows;
do not substitute a fork or another host to work around that boundary.

Expired archives must not break tests or reproduction. Permanent reference
inputs, mathematical definitions, accepted raw samples/statistics and stable
reproduction entrypoints stay in Git. A URL without a checksum is not evidence
identity. Availability of debugging archives is distinct from numerical truth.

## Recovering pre-migration artifacts

One prior cleanup moved transient profiling debris out of the baseline tree and
replaced it with a compact audit. That audit
([`retention-238/migration.json.gz`](../../benchmarks/results/retention-238/migration.json.gz))
records original hashes and byte counts, extracted JSON measurements, compiler
resource diagnostics, test totals, and retained profiler CSV exports for every
removed path.

Original debris remains recoverable from the baseline Git objects, with
`git:REVISION:PATH` identities in the audit. Use `git show REVISION:PATH` and
verify SHA-256 to inspect an old full trace. This does not rewrite history or
store new transient runs there. Profiling conclusions retain CSV/JSON exports;
stdout timing/memory measurements are extracted without resampling. Scientific
arrays, compact replay archives and measured-source patches retain their exact
bytes and pinned reasons.

To compare a checkout against the recorded inventory:

```bash
python tools/evidence.py inventory \
  --revision <baseline-revision> \
  --output .artifacts/inventory-before.json
python tools/evidence.py audit-migration \
  --revision <baseline-revision> \
  --output .artifacts/migration.json
```

Pass the revision named by a specific audit rather than assuming the current
baseline still matches it.

Recovery manifests can use `generativeqc.compressed-manifest.v1` storage records
with an adjacent XZ payload. `tools/restore_retained_evidence.py` verifies both
checksums and the bounded decoded size before validating the original manifest.
This representation preserves the original manifest bytes and existing recovery
paths; it does not change the retained Git objects or numerical evidence.

The common record reader and native Libxc metadata reader accept this same
authenticated local transport. Historical manifest pins still compare the
original decoded JSON bytes; the adjacent payload has its own checked SHA-256.
An unchanged receiver that requires raw original bytes must receive those bytes,
not the storage descriptor. This does not authorize implicit Git or network
recovery of missing scientific observations.
