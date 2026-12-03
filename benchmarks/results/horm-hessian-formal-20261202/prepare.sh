#!/bin/zsh
# Stage the HORM Hessian formal rerun on a freshly fetched origin/master; submit only with SUBMIT=1.
# Usage: REPO=<clone> prepare.sh            (fetch, archive, stage, verify)
#        SUBMIT=1 prepare.sh   (then submit claim-exclusive jobs a (CQ-NexChem) and b (原子级化学反应基座模型2.0))
set -euo pipefail
REPO=${REPO:?set REPO to a GenerativeQC clone}
HERE=${HERE:-$PWD}
cd $HERE
if [[ ! -e source.json ]]; then
  git -C $REPO fetch -q origin master
  REV=$(git -C $REPO rev-parse origin/master)
  TREE=$(git -C $REPO rev-parse "origin/master^{tree}")
  COPYFILE_DISABLE=1 git -C $REPO archive --format=tar.gz -o $HERE/source.tar.gz $REV
  python3 - "$REV" "$TREE" <<'PY'
import hashlib, json, sys, datetime
rev, tree = sys.argv[1:3]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
files = ["source.tar.gz", "run_task.py", "gqc_hessian.py", "g4p_hessian.py", "PROTOCOL.md", "stage_remote.py",
         "inputs/6-31gs-pyscf270.json", "inputs/cc-pvdz-jkfit-pyscf270.json", "inputs/speed-ts1x.npz", "inputs/tuning-ts1x.npz"]
c = {"revision": rev, "tree": tree, "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
     "note": "GenerativeQC origin/master after #3458 and #3459 merged; unmodified git archive",
     "authorization": "qz H100 standing benchmark authorization (2026-11-11); formal HORM rerun planned with the user 2026-12-02",
     "files": {f: sha(f) for f in files}}
json.dump(c, open("source.json", "w"), indent=1); open("source.json", "a").write("\n")
print("source.json", rev, tree, c["files"]["source.tar.gz"])
PY
fi
REV=$(python3 -c "import json;print(json.load(open('source.json'))['revision'])")
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/horm-hessian-formal-20261202-${REV:0:7}
if ! ssh -o ConnectTimeout=30 qz "test -e $R/staged.json" 2>/dev/null; then
  ssh qz "test ! -e $R && mkdir -p $R/inputs" 2>/dev/null
  scp -q source.tar.gz run_task.py gqc_hessian.py g4p_hessian.py PROTOCOL.md stage_remote.py source.json qz:$R/
  scp -q inputs/* qz:$R/inputs/
  ssh qz "cd $R && python3 stage_remote.py" 2>/dev/null
fi
echo "REMOTE $R"
[[ "${SUBMIT:-0}" == 1 ]] || exit 0
I() { inspire --no-env-file --account default "$@"; }
PY=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
for pair in "a:CQ-NexChem" "b:原子级化学反应基座模型2.0"; do
  s=${pair%%:*}; P=${pair#*:}; J=gqc-horm-hess-formal-${REV:0:7}-$s
  CMD="cd $R && test ! -e claim && export GQC_QZ_JOB_NAME=$J GQC_QZ_PROJECT=$P && $PY -u run_task.py > run-$s.log 2>&1"
  I --json job create -n $J --workspace 分布式训练空间 --project "$P" --group 开发区-H100-cuda13.2版本-183核 \
    --quota 1,20,200 --image generativeqc-science-py311-cuda129:20261015 --nodes 1 --shm-size 16 --priority 4 \
    --max-time 5 --no-auto-fault-tolerance --no-enable-notification --command "$CMD" 2>&1 | grep -v InspireSkill > submit-$s.json
  head -c 400 submit-$s.json; echo
done
