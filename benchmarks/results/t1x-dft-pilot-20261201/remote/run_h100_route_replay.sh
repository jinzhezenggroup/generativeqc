#!/bin/sh
# Replay only the GQC DF force endpoint, one process and trace file per stream.
set -u
if [ "$#" -ne 4 ]; then
  echo "usage: $0 TAG METHOD LEVEL STREAMS_FILE" >&2
  exit 2
fi
TAG=$1 METHOD=$2 LEVEL=$3 STREAMS_FILE=$4
case "$TAG" in ''|*[!0-9a-f]*) echo "invalid revision tag: $TAG" >&2; exit 2 ;; esac
case "$METHOD" in b3lyp|wb97x|wb97mv) ;; *) echo "unknown method: $METHOD" >&2; exit 2 ;; esac
case "$LEVEL" in 3|5) ;; *) echo "unknown XC grid level: $LEVEL" >&2; exit 2 ;; esac

R=${R:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201}
B=$R/build-$TAG
C=$B/campaign-config-g4p-latest.json
PY=${PY:-/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python}
W=${W:-$R/work-v8}
IN=$R/inputs/t1x-v3
BS=$R/inputs/basis
GATES=$W/stream/gates-measure-$METHOD-l$LEVEL-$TAG.json
CAPS=$W/stream/caps-measure-$METHOD-l$LEVEL-$TAG.json
OUT=$R/runs/route-replay-$METHOD-l$LEVEL-$TAG
for input in "$GATES" "$CAPS" "$C" "$B/build-receipts/build.json" "$STREAMS_FILE" "$IN/measure-streams.txt"; do
  if [ ! -f "$input" ] || [ ! -r "$input" ]; then
    printf 'Missing or unreadable replay input: %s\n' "$input" >&2
    exit 2
  fi
done
for value in "${EXPECT_LIBRARY_SHA256:-}" "${EXPECT_NATIVE_SOURCE_IDENTITY:-}"; do
  case "$value" in ''|*[!0-9a-f]*) value= ;; esac
  if [ "${#value}" -ne 64 ]; then
    echo 'EXPECT_LIBRARY_SHA256 and EXPECT_NATIVE_SOURCE_IDENTITY must be 64-digit hex' >&2
    exit 2
  fi
done
mkdir "$OUT" || exit 3
# Parse whitespace just as run_streams.py does. Reject non-measure names and duplicates.
awk '
  NR == FNR { for (i = 1; i <= NF; ++i) allowed[$i] = 1; next }
  { for (i = 1; i <= NF; ++i) {
    if (!allowed[$i] || seen[$i]++ || $i !~ /^[A-Za-z0-9]+\/rxn[0-9]+$/) exit 2
    print $i
    ++count
  } }
  END { if (!count) exit 2 }
' "$IN/measure-streams.txt" "$STREAMS_FILE" > "$OUT/selected-streams.txt" || {
  echo 'Expected a nonempty, unique subset of the measure streams' >&2
  exit 2
}
case "$0" in /*) launcher=$0 ;; *) launcher=$PWD/$0 ;; esac

cd "$B/source" || exit 1

verify_build() {
  library=$(sha256sum "$B/build/libgenerativeqc.so") || return 1
  library=${library%% *}
  recorded=$("$PY" -I -B -c 'import json, sys
from pathlib import Path
c, r = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
b = Path(sys.argv[3])
if (Path(c["source"]) != b / "source" or
    Path(c["arm_environment"]["gqc"]["GENERATIVEQC_LIBRARY"]) != b / "build/libgenerativeqc.so" or
    r["aot_audit"] != "PASS" or "wb97mv_rks" not in r["profiles"]):
    raise SystemExit("expected the pinned source, library and audited WB97M-V AOT profile")
print(c["library_sha256"], c["native_source_identity"], r["library_sha256"], r["native_source_identity"])' \
    "$C" "$B/build-receipts/build.json" "$B") || return 1
  printf 'build_identity library_sha256=%s config/receipt=%s\n' "$library" "$recorded"
  [ "$recorded" = "$EXPECT_LIBRARY_SHA256 $EXPECT_NATIVE_SOURCE_IDENTITY $EXPECT_LIBRARY_SHA256 $EXPECT_NATIVE_SOURCE_IDENTITY" ] &&
    [ "$library" = "$EXPECT_LIBRARY_SHA256" ]
}
if ! verify_build > "$OUT/build-identity.txt" 2>&1; then
  echo 'build identity does not match the frozen build' >> "$OUT/build-identity.txt"
  echo 4 > "$OUT/build-identity.exit"
  exit 4
fi
echo 0 > "$OUT/build-identity.exit"

write_context() {
  printf 'utc=' && date -u +%FT%TZ || return 1
  printf 'hostname=' && hostname || return 1
  printf '%s\n' 'gpu (name,uuid,pci.bus_id,driver_version,power.limit):'
  nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,power.limit --format=csv,noheader || return 1
  printf 'nproc=' && nproc || return 1
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    printf 'cpu.max=' && cat /sys/fs/cgroup/cpu.max || return 1
  fi
  awk 'BEGIN {
    for (name in ENVIRON) {
      if (name == "CUDA_VISIBLE_DEVICES" ||
          name ~ /^GQC_QZ_(JOB_ID|JOB_NAME|INSTANCE_ID|INSTANCE_NAME|PROJECT|PROJECT_ID|PROJECT_NAME)$/)
        field = name
      else if (name ~ /^INSPIRE_JOB_(ID|NAME|INSTANCE_ID)$/)
        field = "GQC_QZ_" name
      else
        continue
      value = ENVIRON[name]
      gsub(/[[:cntrl:]]/, "?", value)
      print field "=" value
    }
  }' || return 1
  printf '%s\n' 'sha256:'
  sha256sum "$launcher" "$W/stream/run_streams.py" "$W/stream/dft_stream.py" \
    "$W/stream/bse_inputs.py" "$C" "$GATES" "$CAPS" "$B/build/libgenerativeqc.so" "$OUT/selected-streams.txt"
}

write_context > "$OUT/job-context.txt" 2>&1 || exit 1
date -u +%FT%TZ > "$OUT/started" || exit 1
unset CACHE_ROOT THREADS RESIDUALS GQC_CONV STEP_SAMPLER
unset GENERATIVEQC_DF_PROGRESS_TRACE GENERATIVEQC_DF_HOST_TRACE
export NLC_GRID=3 WARMUP=1
mkdir "$OUT/traces" "$OUT/streams" || exit 1
printf 'stream\treturncode\n' > "$OUT/stream-exits.tsv" || exit 1
failed=0
while IFS= read -r stream; do
  name=${stream%/*}__${stream#*/}
  dir=$OUT/streams/$name
  date -u +%FT%TZ > "$dir.started" || exit 1
  # Same environment as the measure step; only the DF trace file is added.
  THREADS=1 GENERATIVEQC_DF_TRACE="$OUT/traces/$name.jsonl" \
    "$PY" -I -B "$W/stream/run_streams.py" "$C" "$IN" "$BS" measure \
      "$METHOD" "$LEVEL" "$GATES" "$dir" default gqc:df "$stream" > "$dir.log" 2>&1
  code=$?
  printf '%s\n' "$code" > "$dir.exit" || exit 1
  printf '%s\t%s\n' "$stream" "$code" >> "$OUT/stream-exits.tsv" || exit 1
  date -u +%FT%TZ > "$dir.finished" || exit 1
  if [ "$code" -ne 0 ]; then failed=1; fi
done < "$OUT/selected-streams.txt"
date -u +%FT%TZ > "$OUT/finished" || exit 1
exit "$failed"
