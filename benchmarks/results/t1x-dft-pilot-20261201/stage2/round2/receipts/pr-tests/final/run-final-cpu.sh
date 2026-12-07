#!/bin/bash
set -euo pipefail
work=$1
base=a0db0526fecd6c9bab2a9299e3a4987081f16b7e
cd "$work"
date -u +%FT%TZ > add15.start
for spec in A:0207d721 AC:112707e0 ACB:3e8dc193; do
    arm=${spec%%:*}
    head=${spec#*:}
    src=$work/add14-final/$arm
    git -C "$src" rev-parse --verify "$head^{commit}"
    test "$(git -C "$src" rev-parse HEAD)" = "$(git -C "$src" rev-parse "$head")"
    test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
    git -C "$src" diff --name-only --diff-filter=ACM "$base" HEAD > "$work/add15-$arm-changed-files.txt"
done
pids=()
for arm in A AC ACB; do
    (
        arm_name=add15-$arm
        src=$work/add14-final/$arm
        for phase in hooks build tests; do
            bash "$work/add15-qz-validate.sh" "$work" "$arm_name" "$src" "$phase" \
                "$work/$arm_name-changed-files.txt"
        done
        test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
    ) > "$work/add15-$arm-driver.log" 2>&1 &
    pids+=("$!")
done
status=0
for i in "${!pids[@]}"; do
    code=0
    wait "${pids[$i]}" || code=$?
    printf '%s %s\n' "$i" "$code" >> "$work/add15-arm.exit"
    if (( code != 0 )); then status=$code; fi
done
date -u +%FT%TZ > add15.end
printf '%s\n' "$status" > add15.exit
exit "$status"
