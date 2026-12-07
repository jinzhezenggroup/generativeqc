#!/bin/bash
set -euo pipefail
root=$1
original=$root/logs/ci-C-69798d3c0
retry=$root/logs/ci-C-69798d3c0-core-b-stat
combined=ci-C-69798d3c0-qualified
out=$root/logs/$combined
test "$(cat "$original/pre-commit.exit")" = 0
test "$(cat "$original/build.exit")" = 0
test "$(cat "$original/core-a/exit")" = 0
test "$(cat "$original/core-c/exit")" = 0
test "$(cat "$retry/core-b/exit")" = 0
test "$(git -C "$retry/core-b/checkout" rev-parse HEAD)" = 69798d3c041204aa57e4b3a1b9b49a287320cf2c
for list in selected-tests.txt selection-arguments.txt; do
    cmp "$original/core-b/$list" "$retry/core-b/$list"
done
mkdir "$out"
for file in build.exit build.txt pre-commit.exit pre-commit.txt start.utc core-a core-c; do
    ln -s "$original/$file" "$out/$file"
done
ln -s "$retry/core-b" "$out/core-b"
bash "$root/final-ci-receipt.sh" "$root" "$combined" "$root/C2-qz-final-core.json.gz"
sha256sum "$retry/run-ci-noble-highres-stat.sh" "$root/C2-qz-final-core.json.gz"
