#!/bin/bash
# Entry gate on F. Requalification on the gate library 61fdb2c2, attempt 2.
# Attempt 1 (requalify-gate-library-entry-gate-on-F.sh) extracted and verified the snapshot, then
# stopped before any device work: qualify-entry.sh could not mkdir its drivers under the missing
# work root /tmp/gqc-requal-61fdb2c2. Attempt 2 re-verifies the extracted snapshot, creates the
# work root, and runs the same unmodified qualify-entry.sh. The science settings are unchanged.
set -euo pipefail
project=$1
Q=$2
node=$3
cutoff=$4
gate_work=/tmp/gqc-entry-gate-on-F-5f8269e5c
test "$(sha256sum "$gate_work/snapshot/build/libgenerativeqc.so.0.1.0" | cut -d' ' -f1)" = 61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4
test -d "$gate_work/runtime-sccache"
test ! -e /tmp/gqc-requal-61fdb2c2
mkdir /tmp/gqc-requal-61fdb2c2
test -d "$Q/receipts/qualification-attempt1-setup-failed"
test ! -e "$Q/receipts/qualification"
bash "$Q/qual-input/qualify-entry.sh" "$project" "$Q" /tmp/gqc-requal-61fdb2c2 "$node" "$cutoff"
