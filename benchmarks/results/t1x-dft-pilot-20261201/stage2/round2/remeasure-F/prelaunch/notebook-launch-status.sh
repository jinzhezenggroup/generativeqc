#!/bin/zsh
# Record each notebook's status, node and recent start/stop events (event times are local PST) before launch.
inspire() { /Users/xshengrui/.local/share/uv/tools/inspire-skill/bin/inspire --no-env-file --account default "$@"; }
out=$1
{
  echo "recorded_utc=$(date -u +%FT%TZ)"
  for nb in gqc-dft-t1x-wb97x-1203 gqc-dft-t1x-wb97x-1207b gqc-dft-t1x-wb97x-1207c gqc-dft-t1x-wb97x-1208d; do
    echo "== $nb"
    inspire --json notebook status $nb --workspace 分布式训练空间 2>&1 | grep -v InspireSkill | grep -v -i token | python3 -c "
import json,sys
d=json.load(sys.stdin)['data']
print(json.dumps({k:d.get(k) for k in ('name','status','compute_group','resource','priority','priority_level','image','node')},ensure_ascii=False))"
    inspire notebook events $nb --workspace 分布式训练空间 --tail 200 2>&1 | grep -v InspireSkill | grep -v -i token | grep -E 'Started container|Notebook is ready|stopped|auto-recycle|Pushed' | sort | tail -4
  done
} > "$out" 2>&1
cat "$out"
