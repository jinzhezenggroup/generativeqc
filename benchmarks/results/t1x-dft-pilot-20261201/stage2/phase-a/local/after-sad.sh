#!/bin/zsh
set -euo pipefail
Q=${0:A:h}
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
P=$R/stage2/phase-a
ssp() { ssh -n -o ConnectTimeout=10 qz "$@" 2> >(grep -v InspireSkill | grep -v -i token >&2); }
get() { scp -q "qz:$P/$1" "$Q/" 2> >(grep -v InspireSkill | grep -v -i token >&2); }
wait_phase() {
    local phase="$1" placed
    while ! ssp "test -r '$P/$phase.exit'"; do
        sleep 30
        set +e
        placed=$(inspire --no-env-file --account default notebook status gqc-dft-t1x-wb97x-1203 --workspace 分布式训练空间 2>&1 | grep -v InspireSkill | grep -v -i token)
        local rc=$?
        set -e
        if [[ $rc -eq 0 ]]; then
            printf '%s\n' "$placed" | grep -q '^Status: RUNNING'
        else
            printf '%s\n' "$placed" >&2
        fi
    done
    get "$phase.exit"
    get "$phase.window"
    cat "$Q/$phase.window"
    [[ $(cat "$Q/$phase.exit") = 0 ]]
}
if ! wait_phase sad; then
    test -s "$Q/sad.window" || exit 1
fi
"$Q/launch.sh" coarse | tee "$Q/coarse-launch.txt"
if wait_phase coarse; then
    get coarse.jsonl.gz
    get coarse-native.jsonl.gz
else
    get coarse.jsonl.gz
    get coarse-native.jsonl.gz
    exit 1
fi
