#!/bin/bash
set -euo pipefail
project=$1
shared=$2
bundle=$3
work=$4
node=$5
config=$6
revision=$7
cutoff=$8
nsys=$9
shift 9
python=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python
end=$(date -u -d "$cutoff" +%s)
ledger=$project/wb97x-20261203/windows.txt
mkdir "$work"
mkdir -p "$shared"
cp -a "$bundle/." "$work/drivers"
cd "$work/drivers"
sha256sum -c SHA256SUMS
test "$(sha256sum dft_stream.py | cut -d ' ' -f 1)" = 8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de
THREADS=1 "$python" -I -B arm_exec.py "$config" gqc "$work/identity-cache" \
  "$work/drivers/verify_build.py" "$config" "$revision" > "$shared/base-build-id.json"
controls=(
  t1x:C6H12O/rxn5941:1941
  t1x:C6H12O/rxn5941:9
  t1x:C2H4O2/rxn1312:1065
)
unset GENERATIVEQC_DF_TRACE GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
unset GENERATIVEQC_CUDA_KS_AO_DISCOVERY GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM
unset GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION GENERATIVEQC_DF_VALUE_STORAGE
unset GENERATIVEQC_DF_SHELL_SCREEN_ABS
export THREADS=1

probe_one() {
  local probe=$1 mode=$2 level=$3 sid=$4 args=$5
  shift 5
  local stream=${sid#t1x:}
  stream=${stream%:*}
  local case_dir=$work/$probe/L$level/$mode/${sid##*:}/$args
  mkdir -p "$case_dir"
  local -a command=( "$python" -I -B "$work/drivers/arm_exec.py" "$config" gqc
    "$case_dir/cold-cache" "$work/drivers/profile_one.py"
    "$project" "$project/work-wb97x-589b5c1" "$case_dir/result" "$mode"
    "$stream" "$level" "$sid" plain )
  local -a extra=( "$@" )
  if [[ "$probe" == d0 || "$probe" == f-probe || "$probe" == f-probe-packed ]]; then
    command=( "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --export=none
               --output "$case_dir/cuda" "${command[@]}" )
    extra+=( "GENERATIVEQC_DF_PROGRESS_TRACE=$case_dir/progress.jsonl" )
  fi
  printf '%q ' env "${extra[@]}" "${command[@]}" > "$case_dir/command.txt"
  printf '\n' >> "$case_dir/command.txt"
  env "${extra[@]}" "${command[@]}" > "$case_dir/run.log" 2>&1
}

stage() (
  set -e
  local probe=$1
  mkdir "$work/$probe" "$shared/$probe"
  local start
  start=$(date -u +%FT%TZ)
  finish() {
    local rc=$?
    local archive_rc=0
    trap - EXIT
    (cd "$work/$probe" && find . -type f ! -path '*/cold-cache/*' \
        -print0 | tar --null -T - -czf "$shared/$probe/raw.tar.gz") || archive_rc=$?
    if (( archive_rc == 0 )); then
      sha256sum "$shared/$probe/raw.tar.gz" > "$shared/$probe/raw.sha256" || archive_rc=$?
    fi
    printf '%s\n' "$archive_rc" > "$shared/$probe/archive.exit"
    if (( rc == 0 )); then rc=$archive_rc; fi
    printf '%s\n' "$rc" > "$shared/$probe/exit"
    printf '%s\t%s\t%s\ts2r1-round2-%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$node" \
      "$probe" "$rc" | tee -a "$ledger" > "$shared/$probe/window"
    exit "$rc"
  }
  trap finish EXIT
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  nvidia-smi --query-gpu=name,uuid --format=csv,noheader > "$shared/$probe/placement.txt"
  for level in 3 5; do
    case "$probe" in
      d0)
        for sid in "${controls[@]}"; do probe_one "$probe" gqc-direct "$level" "$sid" master; done ;;
      f-probe)
        probe_one "$probe" gqc "$level" "${controls[1]}" master ;;
      f-probe-packed)
        probe_one "$probe" gqc "$level" "${controls[1]}" packed-single \
          GENERATIVEQC_DF_VALUE_STORAGE=packed-single ;;
      f5a|f6)
        for mode in gqc gqc-direct; do
          for sid in "${controls[@]:1}"; do
            if [[ "$probe" == f5a ]]; then
              probe_one "$probe" "$mode" "$level" "$sid" incumbent S2R2_COLLECT_AO_DIAGNOSTIC=1
              probe_one "$probe" "$mode" "$level" "$sid" candidate S2R2_COLLECT_AO_DIAGNOSTIC=1 \
                GENERATIVEQC_CUDA_KS_AO_DISCOVERY=device
            else
              probe_one "$probe" "$mode" "$level" "$sid" incumbent
              probe_one "$probe" "$mode" "$level" "$sid" candidate \
                GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=1 \
                GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION=ordered
              probe_one "$probe" "$mode" "$level" "$sid" engagement \
                GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=1 \
                GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION=ordered \
                "GENERATIVEQC_DF_PROGRESS_TRACE=$work/$probe/diis-$mode-$level-${sid##*:}.jsonl"
            fi
          done
        done ;;
      r5|packed-single)
        if [[ "$probe" == r5 ]]; then
          extra=GENERATIVEQC_DF_SHELL_SCREEN_ABS=1e-10
        else
          extra=GENERATIVEQC_DF_VALUE_STORAGE=packed-single
        fi
        for sid in "${controls[@]:1}"; do
          probe_one "$probe" gqc "$level" "$sid" incumbent
          probe_one "$probe" gqc "$level" "$sid" candidate "$extra"
          probe_one "$probe" gqc "$level" "$sid" engagement "$extra" \
            "GENERATIVEQC_DF_PROGRESS_TRACE=$work/$probe/$level-${sid##*:}.jsonl"
        done ;;
      *) exit 2 ;;
    esac
  done
)
overall=0
for probe; do
  remaining=$((end - $(date -u +%s)))
  if (( remaining < 1800 )); then
    printf '%s\t%s\tdeferred with %s seconds left\n' "$(date -u +%FT%TZ)" "$probe" "$remaining" >> "$shared/outcomes.tsv"
    exit 3
  fi
  rc=0
  set +e
  stage "$probe"
  rc=$?
  set -e
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$probe" "$rc" >> "$shared/outcomes.tsv"
  if (( rc != 0 )); then overall=$rc; fi
done
exit "$overall"
