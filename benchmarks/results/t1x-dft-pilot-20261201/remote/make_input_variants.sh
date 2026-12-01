#!/bin/sh
# Tune-block input variants: "protocol" = the 8 protocol IDs per stream, "short" = the first 3 of them.
set -eu
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
SRC=$R/inputs/t1x-v3
for v in protocol short; do
  d=$R/inputs/t1x-v3-$v
  mkdir "$d" "$d/ids"
  cp "$SRC/geometries.json" "$SRC/tune-streams.txt" "$d/"
done
for f in "$SRC"/ids-protocol/*.txt; do
  n=$(basename "$f")
  cp "$f" "$R/inputs/t1x-v3-protocol/ids/$n"
  head -n 3 "$f" > "$R/inputs/t1x-v3-short/ids/$n"
done
ls "$R/inputs/t1x-v3-protocol/ids" | wc -l
cat "$R"/inputs/t1x-v3-protocol/ids/*.txt | wc -l
cat "$R"/inputs/t1x-v3-short/ids/*.txt | wc -l
sha256sum "$R"/inputs/t1x-v3-protocol/geometries.json "$SRC/geometries.json"
