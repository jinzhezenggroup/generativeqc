#!/bin/bash
# Entry gate on F. Re-run the 42-call qualification on the exact gate library 61fdb2c2 (NB1 snapshot) on NB3.
# Requested so that qualification, gate, re-measurement and extension name one build artifact.
set -euo pipefail
project=$1
Q=$2
node=$3
cutoff=$4
label=entry-gate-on-F
tarball=$project/stage2/round2/entry-gate-F/NB1/snapshot-$label.tar
gate_work=/tmp/gqc-entry-gate-on-F-5f8269e5c
test ! -e "$gate_work"
test "$(sha256sum "$tarball" | cut -d' ' -f1)" = "$(cat "$tarball.sha256")"
mkdir "$gate_work" "$gate_work/runtime-sccache"
tar -C "$gate_work" -xf "$tarball"
test "$(sha256sum "$gate_work/snapshot/build/libgenerativeqc.so.0.1.0" | cut -d' ' -f1)" = 61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4
printf 'tarball %s\nlibrary 61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4\n' "$(cat "$tarball.sha256")" > "$Q/receipts/build-F/adopted-snapshot.txt"
bash "$Q/qual-input/qualify-entry.sh" "$project" "$Q" /tmp/gqc-requal-61fdb2c2 "$node" "$cutoff"
