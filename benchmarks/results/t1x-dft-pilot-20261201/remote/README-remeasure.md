# Transition1x ωB97M-V re-measure

Use the frozen 2026-12-02 protocol in [PROTOCOL.md](../PROTOCOL.md) and the
[re-measurement addendum](../PROTOCOL-remeasure-draft.md). The commands below
are for the coordinator after both #3461 changes merge. Use the same project
root and set the same `TAG`, `METHOD`, `R` and `W` in every notebook and Job.
Keep the staged work tree fixed once the freeze is reviewed.

## 1. Pin and stage the build

From the local pilot checkout, use Python 3.11+ and set `CPU_HOST` to the SSH alias for the CPU
notebook with the shared mount. Fetch master and verify both merges in that
history. The local candidate commits were `4bee18637` and `5088c7850`. For a
squash merge, use the corresponding landed commits in the ancestry checks.

```sh
set -eu
: "${CPU_HOST:?set the CPU notebook SSH alias}"
: "${PROPOSAL_MERGE:?set the landed proposal-grid commit}"
: "${TILE_MERGE:?set the landed SCF-tile commit}"
git fetch origin master
REV=$(git rev-parse 'FETCH_HEAD^{commit}')
git merge-base --is-ancestor "$PROPOSAL_MERGE" "$REV"
git merge-base --is-ancestor "$TILE_MERGE" "$REV"
TAG=$(git rev-parse --short=7 "$REV")
TREE=$(git rev-parse "$REV^{tree}")
METHOD=wb97mv
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
W=$R/work-v8
B=$R/build-$TAG
LOCAL_R=benchmarks/results/t1x-dft-pilot-20261201
STAGE=$(mktemp -d)
mkdir "$STAGE/source"
cp "$LOCAL_R/build-9d0b83c/build_task.py" "$LOCAL_R/build-9d0b83c/stage_remote.py" "$STAGE/"
git archive --format=tar.gz -o "$STAGE/source.tar.gz" "$REV"
tar -xf "$STAGE/source.tar.gz" -C "$STAGE/source"
python3 -B - "$STAGE" "$REV" "$TREE" <<'PY'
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
    "source_archive_sha256": sha(stage / "source.tar.gz"),
    "native_source_identity": _source_identity(
        source, _inventory(source, source / "cmake/GenerativeQCSourceIdentity.json"),
    ),
    "task_files": {name: sha(stage / name) for name in ("build_task.py", "stage_remote.py")},
    "protocol": {"use": "Transition1x ωB97M-V re-measurement after #3461"},
}
(stage / "source.json").write_text(json.dumps(contract, indent=2) + "\n")
PY
ssh "$CPU_HOST" "mkdir '$B' '$W' && mkdir '$W/remote' '$W/stream' && mkdir -p '$R/runs'"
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

Run the copied `build_task.py` in the matching H100 **build Job**, using
the original image, compiler, cache, base reference site and build flags.
Budget **about 0.89 H100 card-hours** from the original build receipt's
configure, build and audit phases. Cache misses can extend this.

```sh
B=$R/build-$TAG
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
"$PY" -I -B -u "$B/build_task.py"
```

## 2. Generate the campaign config on the CPU notebook

Check the build Job's exit and the AOT audit. Use the existing 12-02
GPU4PySCF 1.9.3 site and its resolved dependency set.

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

On the H100 **notebook**, run L3 and its four tight protocol steps plus the
default protocol pass. Budget **about 3.3 H100 card-hours** including the
protocol passes (1.70 for the recorded L3 tune processes, about 1.63 for the
two protocol passes estimated at the default tune rate).

```sh
sh "$W/remote/run_h100_retune_v2.sh" "$TAG" "$METHOD" --l3-only
```

Launch L5 as its own single-H100 **Job**. Budget **about 2.1 H100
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
  "$LOCAL_R/PROTOCOL-remeasure-draft.md"
git diff --cached --check
git diff --cached --name-only
git commit -m "benchmarks(t1x): freeze the ωB97M-V re-measurement on $TAG"
```

## 6. Run the two formal measure Jobs

Use one H100 per **Job**, with 20 CPUs and 200 GiB on
`开发区-H100-cuda13.2版本-183核` as in the frozen run. Set the shared
variables in each Job's entry point. L3 includes the start-up and thread
pairs and budgets **about 10.3 H100 card-hours** (7.94 measure + 2.33
extras). L5 budgets **about 9.5 H100 card-hours**.

```sh
EXTRAS=1 sh "$W/remote/run_h100_measure_v2.sh" "$TAG" "$METHOD" 3
```

```sh
EXTRAS=0 sh "$W/remote/run_h100_measure_v2.sh" "$TAG" "$METHOD" 5
```

The tune and measurement budgets use whole-process times in
`tune/retune-9d0b83c/tune-l{3,5}-analysis.json`. The formal estimates
project 60 streams × (observed per-stream start-up overhead + first-structure
time + 20 steady calls), using the tune-stream mean for each arm. The L3
extras estimate uses four sets of 12 streams with three steady calls and
cold overhead for all four sets. Actual allocated card-hours include any
notebook idle time and Job overhead. Tight reference convergence and the
new build can change the durations.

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
