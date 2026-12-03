# Transition1x ωB97M-V re-measure

Use the frozen 2026-12-02 protocol in [PROTOCOL.md](../PROTOCOL.md) and the
[re-measurement addendum](../PROTOCOL-remeasure-draft.md). Build from a
revision that includes #3470, which enlarges the automatic SCF tile. The
proposal-grid candidate was rejected on the tune block. Set the same
`TAG`, `METHOD`, `R` and `W` in every notebook and Job.
Keep the staged work tree fixed once the freeze is reviewed.

During the first run, both measure Jobs stalled for about 5.6 minutes at
14:28–14:34 UTC on 2026-12-02 during an unfiltered rsync of qz cache trees
(`../measure/RESULTS.md`, “Stall”). During any timed re-tune or measure run,
avoid bulk reads and writes on the qz shared disk, compilation on shared
paths, and other GPU work on the same card. Use tiny polls of exit files
and pull only small files. Every rsync from qz must use
`--exclude='*-cache' --exclude='pytest-cache-*' --exclude=basis`.

## 1. Pin and stage the build

From the local pilot checkout, use Python 3.11+ and set `CPU_HOST` to the SSH alias for the CPU
notebook with the shared mount. Fetch master and verify that it contains
the #3470 merge.

```sh
set -eu
: "${CPU_HOST:?set the CPU notebook SSH alias}"
TILE_MERGE=60dcb8bfc2aa9a03a771f9fd8e91ba409b5d3224
git fetch origin master
REV=$(git rev-parse 'FETCH_HEAD^{commit}')
git merge-base --is-ancestor "$TILE_MERGE" "$REV"
TAG=$(git rev-parse --short=7 "$REV")
FETCH_UTC=$(date -u +%FT%TZ)
TREE=$(git rev-parse "$REV^{tree}")
METHOD=wb97mv
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
W=$R/work-v8
B=$R/build-$TAG
LOCAL_R=benchmarks/results/t1x-dft-pilot-20261201
STAGE=$(mktemp -d "$LOCAL_R/.stage-$TAG.XXXXXXXX")
trap 'rm -rf "$STAGE"' 0
mkdir "$STAGE/source"
cp "$LOCAL_R/build-9d0b83c/build_task.py" "$LOCAL_R/build-9d0b83c/stage_remote.py" "$STAGE/"
# Use the private /tmp socket path set by the notebook launcher.
sed 's|SCCACHE_SERVER_UDS=str(ROOT / "build-cache.sock"),|SCCACHE_SERVER_UDS=os.environ["SCCACHE_SERVER_UDS"],|' "$LOCAL_R/build-9d0b83c/build_task.py" > "$STAGE/build_task.py"
git archive --format=tar.gz -o "$STAGE/source.tar.gz" "$REV"
tar -xf "$STAGE/source.tar.gz" -C "$STAGE/source"
python3 -B - "$STAGE" "$REV" "$TREE" "$FETCH_UTC" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
source = stage / "source"
sys.path.insert(0, str(source / "tools"))
from generate_build_identity import _inventory, _source_identity

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

contract = {
    "revision": sys.argv[2],
    "tree": sys.argv[3],
    "fetch_utc": sys.argv[4],
    "source_archive_sha256": sha(stage / "source.tar.gz"),
    "native_source_identity": _source_identity(
        source, _inventory(source, source / "cmake/GenerativeQCSourceIdentity.json"),
    ),
    "task_files": {name: sha(stage / name) for name in ("build_task.py", "stage_remote.py")},
    "protocol": {"use": "Transition1x ωB97M-V re-measurement after #3470"},
}
(stage / "source.json").write_text(json.dumps(contract, indent=2) + "\n")
PY
ssh -n "$CPU_HOST" "test ! -e '$B' && test ! -L '$B' && test ! -e '$W' && test ! -L '$W' && mkdir '$B' && mkdir '$W' && mkdir '$W/remote' '$W/stream' && mkdir -p '$R/runs'"
scp "$STAGE/build_task.py" "$STAGE/stage_remote.py" "$STAGE/source.json" \
  "$STAGE/source.tar.gz" "$CPU_HOST:$B/"
scp "$LOCAL_R/remote/"*_v2.sh "$LOCAL_R/remote/make_campaign_config_v2.py" "$CPU_HOST:$W/remote/"
scp "$LOCAL_R/stream/"*.py "$LOCAL_R/stream/gates-tune.json" "$CPU_HOST:$W/stream/"
```

On the CPU notebook, export the same `R`, `W`, `TAG` and `METHOD` values, and verify the sources.

```sh
B=$R/build-$TAG
"$HOME/.local/bin/python3.11" -I -B "$B/stage_remote.py"
```

Run the copied `build_task.py` on the existing H100 notebook
`gqc-dft-t1x-1201` in `分布式训练空间`, using the original image, compiler,
sccache 0.16.0, base reference site and build flags. The workspace reclaims
notebooks after three hours below 15% GPU utilization or after 18 hours of
runtime (`inspire resources policy`). The first build was interrupted by
auto-reclaim at 17:46 UTC on 2026-12-02 (`inspire notebook events`). The
coordinator restarted the notebook at 17:57 UTC. The new runtime window
ends around 11:57 UTC on 2026-12-03. Start L3 promptly after build acceptance
and smoke.

The retry retains the pinned source, task files and `work-v8`. The original
`claim`, `build`, `build-receipts` and `build-notebook.stdout` were moved
under `build-bb066df/interrupted-20261202T1746Z/`. See
`moved-paths.txt` there for the exact moves.

Budget **about 0.89 H100 card-hours** from the original build receipt's
configure, build and audit phases. Cache misses can extend this.

Stage the launcher as `$B/build-notebook.sh` through the CPU notebook.

```sh
#!/bin/sh
set -eu
B=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
socket_dir=$(mktemp -d /tmp/t1x-sccache.XXXXXXXX)
trap 'rm -f "$socket_dir/s"; rmdir "$socket_dir"' 0
export SCCACHE_SERVER_UDS=$socket_dir/s
code=0
"$PY" -I -B -u "$B/build_task.py" || code=$?
printf '%s\n' "$code" > "$B/build-notebook.exit"
exit "$code"
```

Launch through restricted notebook exec with stdin closed.

```sh
inspire --no-env-file --account default notebook exec gqc-dft-t1x-1201 \
  --workspace 分布式训练空间 \
  "nohup sh '$B/build-notebook.sh' > '$B/build-notebook.stdout' 2>&1 < /dev/null &" \
  2>&1 | grep -v InspireSkill | grep -v -i token
```

## 2. Generate the campaign config on the CPU notebook

Check the notebook build's exit, AOT audit and before/after sccache stats.
Check the latest GPU4PySCF version on PyPI from the CPU notebook. If it is
newer than 1.9.3, stop. Otherwise use the existing 12-02 GPU4PySCF 1.9.3
site and its resolved dependency set.

The original generator rejected CMake's standard `libgenerativeqc.so`
SONAME symlink chain. The corrected generator requires its resolved file
to stay in the same `build/` directory and records it as `library_file`.
The SHA-256 changed from
`98f038663f5d3b58473e8023ce509b5c8fadf578313b112e8c549717d610287c` to
`71d1929c9714dab8419627f37abad26692fa0ef312300607ef9ae546812c0045`.
The old generator and `NOTE.txt` are in
`work-v8/remote/superseded-20261202T1900Z/`.

```sh
B=$R/build-$TAG
CPU_PY=$HOME/.local/bin/python3.11
G4P_SITE=$R/g4p-latest-20261202/site
"$CPU_PY" -I - "$B" <<'PY'
import json
import sys
from pathlib import Path

build = Path(sys.argv[1])
assert json.loads((build / "task-exit.json").read_text())["returncode"] == 0
assert json.loads((build / "build-receipts/build.json").read_text())["aot_audit"] == "PASS"
PY
"$CPU_PY" -I -B "$W/remote/make_campaign_config_v2.py" "$B" "$G4P_SITE" \
  "$B/campaign-config-g4p-latest.json"
```

Verify the two engine paths, package versions, library SHA-256 and native
source identity against the build and original reference receipts. Reuse
the existing `inputs/t1x-v3`, `inputs/t1x-v3-protocol`,
`inputs/t1x-v3-short`, `inputs/basis`, `prep-out/manifest-v3.json` and
`pytools` on the shared mount. Confirm they are visible in all environments.
Use fresh launcher shells with the diagnostic SCF seed, tile and trace
overrides cleared.

## 3. Re-tune on H100

First smoke one short tune stream on the H100 notebook with the GQC DF
and Direct arms at both levels using `run_streams.py` and `dft_stream.py`.
Require energies and forces and compare matching structures against the
`9d0b83c` re-tune.

On the H100 **notebook**, run L3 and its four tight protocol steps plus the
default protocol pass. Budget **about 3.3 H100 card-hours** including the
protocol passes (1.70 for the recorded L3 tune processes, about 1.63 for the
two protocol passes estimated at the default tune rate).

```sh
sh "$W/remote/run_h100_retune_v2.sh" "$TAG" "$METHOD" --l3-only
```

Fetch `origin master` again immediately before submitting the L5
single-H100 **Job** and record the fetched head. Keep the pinned build.
Budget **about 2.1 H100
card-hours** from the recorded L5 tune processes.

```sh
sh "$W/remote/run_h100_retune_v2.sh" "$TAG" "$METHOD" --l5-only
```

Both levels write under `$R/runs/retune-$METHOD-$TAG`. Check `l3.exit`,
`l5.exit` and the individual step exit files. The default invocation runs
all steps in order in one allocation. The per-level claim directories
prevent duplicate launches against the same output.

## 4. Freeze on the CPU notebook

```sh
RUN=$R/runs/retune-$METHOD-$TAG
test "$(cat "$RUN/l3.exit")" = 0
test "$(cat "$RUN/l5.exit")" = 0
sh "$W/remote/freeze_v2.sh" "$TAG" "$METHOD"
```

The freeze uses `tune-l3` and `tune-l5`. It uses G3 = 1e-8 Eh/Bohr and
rounds up twice the maximum tune net torque to one significant digit for G4.
For each J/K treatment, it applies the same rule to the maximum absolute
engine energy and force-component differences. Caps are reported independently
of QC.

## 5. Review and commit the freeze

Copy the four tagged files into the repository. Confirm 12 tune streams and
275 paired production configurations per arm at each level, the recorded
maxima and rules, the build identity, and the hashes of the remote and local
freeze files. Fill the addendum's pre-measure placeholders from these records.
The coordinator commits the freeze before either measure Job starts.
Confirm the Git index contains only the intended files before committing.

```sh
for LEVEL in 3 5; do
  SUFFIX=measure-$METHOD-l$LEVEL-$TAG.json
  for KIND in gates caps; do
    FILE=$KIND-$SUFFIX
    test ! -e "$LOCAL_R/stream/$FILE"
    scp "$CPU_HOST:$W/stream/$FILE" "$LOCAL_R/stream/$FILE"
    ssh "$CPU_HOST" "sha256sum '$W/stream/$FILE'"
    shasum -a 256 "$LOCAL_R/stream/$FILE"
  done
done
git add -- "$LOCAL_R/stream/gates-measure-$METHOD-l3-$TAG.json" \
  "$LOCAL_R/stream/gates-measure-$METHOD-l5-$TAG.json" \
  "$LOCAL_R/stream/caps-measure-$METHOD-l3-$TAG.json" \
  "$LOCAL_R/stream/caps-measure-$METHOD-l5-$TAG.json" \
  "$LOCAL_R/remote/README-remeasure.md" \
  "$LOCAL_R/remote/run_h100_measure_v2.sh" \
  "$LOCAL_R/remote/run_h100_retune_v2.sh" \
  "$LOCAL_R/remote/run_measure_analysis_v2.sh" \
  "$LOCAL_R/PROTOCOL-remeasure-draft.md"
git diff --cached --check
git diff --cached --name-only
git commit -m "benchmarks(t1x): freeze the ωB97M-V re-measurement on $TAG"
```

## 6. Run the two formal measure Jobs

Use one H100 per **Job**, with 20 CPUs and 200 GiB on
`开发区-H100-cuda13.2版本-183核` as in the frozen run. Set the shared
variables in each Job's entry point. Both levels include the warm-cache
start-up pair. L3 also includes the thread pair. From
`tune/retune-bb066df/tune-l{3,5}-analysis.json`, L3 budgets **about 9.1
H100 card-hours** (7.11 measure + 4 × 0.506 extras). L5 budgets **about
9.4** (8.33 measure + 2 × 0.552). The same method gave 7.94 and 9.53 for the
`9d0b83c` measure steps, which took 7.78 and 10.05 hours. L5 therefore ran
about 5% over its estimate, so allow about 9.9 for L5 and about 19 in total.

Each Job verifies the frozen build before timing. Pass the library SHA-256 and
native source identity from the build receipt. The script compares them with
the library on disk, the campaign config and `build-receipts/build.json`,
writes `build-identity.txt`, and exits 4 on any mismatch. Fetch
`origin master` again just before submitting and record the head. Do not
rebuild. If a commit since `bb066df` targets the performance of this path
(VV10, the SCF tile policy, RSH Direct or DF Fock builds, or the ωB97M-V
AOT kernels), stop and report before submitting. The addendum lists the
drift through `9ef9807aa`. The list comes from reading the source and was not
measured. #3474 changes host admission on the ωB97M-V paths, so the
start-up and device-memory behaviour of `bb066df` does not represent later
revisions. That includes the GQC DF memory jump.

```sh
ID="EXPECT_LIBRARY_SHA256=cfc4cf2d1459cc0a00b15001880bdbea67d842d4e0943b21fcc5cd57bb195480 EXPECT_NATIVE_SOURCE_IDENTITY=637e0dc09e25fa4dee121c55f02381a7250c9881e659ef9a9bec5aec21a57f21"
env $ID EXTRAS=1 sh "$W/remote/run_h100_measure_v2.sh" "$TAG" "$METHOD" 3
```

```sh
env $ID EXTRAS=startup sh "$W/remote/run_h100_measure_v2.sh" "$TAG" "$METHOD" 5
```

The historical tune budgets use whole-process times in
`tune/retune-9d0b83c/tune-l{3,5}-analysis.json`. For each arm, the formal
estimate projects 60 streams at the new tune-stream mean of start-up
overhead plus the first structure and 20 steady calls. Budget the extras at
12 streams of start-up overhead, the first structure and three steady
calls per pass, with four passes at L3 and two at L5. The estimate uses
cold start-up overhead for every pass. Actual allocated card-hours include
Job overhead.

## 7. Analyze on the CPU notebook

After Job completion, verify the launcher status, `job-context.txt` and all
expected step receipts (zero exit codes, `finished` timestamps and complete
stream lists). Run the original analyses through the tagged launcher.

```sh
for LEVEL in 3 5; do
  sh "$W/remote/run_measure_analysis_v2.sh" "$TAG" "$METHOD" "$LEVEL"
done
```

Results are under `$R/analysis/measure-$METHOD-l$LEVEL-$TAG`. Apply the
original extension rule per level, using the interval width in either arm.
Report both builds and both levels.
