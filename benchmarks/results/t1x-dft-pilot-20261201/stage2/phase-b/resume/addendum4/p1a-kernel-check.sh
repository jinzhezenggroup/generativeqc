#!/bin/bash
set -euo pipefail
project=$1
shared=$2
config=$3
drivers=$4
work=$5
node=$6
python=$7
revision=$8
reducer=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/summarize_p1a.py
mkdir "$work"
cp "$drivers/"{dft_stream.py,bse_inputs.py,arm_exec.py,verify_build.py,profile_one.py} "$work/"
cd "$work"
printf '%s  dft_stream.py\n' 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de | sha256sum -c -
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader
begin=$(date -u +%FT%TZ)
finish() {
    rc=$?
    trap - EXIT
    printf '%s\t%s\t%s\ts2r1-c1-p1a-kernel-census\t%s\n' "$begin" "$(date -u +%FT%TZ)" "$node" "$rc" |
        tee -a "$project/wb97x-20261203/windows.txt" > "$shared/p1a-census.window"
    [[ ! -f receipt.json ]] || cp receipt.json "$shared/p1a-census.json"
    [[ ! -f identity.json ]] || cp identity.json "$shared/p1a-census-identity.json"
    printf '%s\n' "$rc" > "$shared/p1a-census.exit"
    exit "$rc"
}
trap finish EXIT
export THREADS=1
"$python" -I -B arm_exec.py "$config" gqc "$work/cache-id" verify_build.py "$config" "$revision" > identity.json
stream=C6H12O/rxn5941
sid=t1x:$stream:1941
grep -Fx "$stream" "$project/inputs/t1x-v3/tune-streams.txt"
grep -Fx "$sid" "$project/inputs/t1x-v3/ids/C6H12O__rxn5941.txt"
for arm in incumbent canonical bounded; do
    switches=()
    if [[ "$arm" == canonical ]]; then
        switches=(GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1)
    elif [[ "$arm" == bounded ]]; then
        switches=(GENERATIVEQC_DIAG_BOUNDED_ERF=1 GENERATIVEQC_DIAG_ERF_CENSUS=1)
    fi
    env "${switches[@]}" "$python" -I -B arm_exec.py "$config" gqc "$work/cache-$arm" profile_one.py \
        "$project" "$project/work-wb97x-589b5c1" "$work/$arm" gqc-direct "$stream" 3 "$sid" trace
done
"$python" -I -B "$reducer" "$work" "$work/receipt.json"
