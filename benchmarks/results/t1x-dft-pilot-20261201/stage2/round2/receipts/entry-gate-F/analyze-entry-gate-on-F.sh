#!/bin/bash
# Entry gate on F. Inspect the gate-result receipt after every grid.
set -euo pipefail
frozen=$1
python=$2
out=$3
receipt=$4
step=$5
shift 5
label=entry-gate-on-F
revision=5f8269e5c630855e07bde02e06caedecb14d4ffb
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir "$out"
analysis_python=$python
scope=()
if [[ "$step" != all ]]; then
    scope=(--grid "$step")
    export GQC_ENTRY_GATE_F_SLICE="$step" GQC_ENTRY_GATE_F_PYTHON="$python"
    export GQC_ENTRY_GATE_F_ANALYSIS_DRIVER="$here/dispatch-analysis-$label.py"
    analysis_python=$out/python-$label
    cat > "$analysis_python" <<'SHIM'
#!/bin/bash
set -euo pipefail
if [[ $# -ge 4 && "$3" == */stage2/phase-b/gate_run.py && "$4" == analyze ]]; then
    exec "$GQC_ENTRY_GATE_F_PYTHON" -I -B "$GQC_ENTRY_GATE_F_ANALYSIS_DRIVER" "${@:3}"
fi
exec "$GQC_ENTRY_GATE_F_PYTHON" "$@"
SHIM
    chmod 700 "$analysis_python"
fi
"$python" -I -B "$here/reduce-$label.py" join "$out/raw" ${scope[@]+"${scope[@]}"} "$@"
analysis_exit=0
bash "$frozen/gate-run.sh" "$frozen" "$analysis_python" analyze --results "$out/raw" --out "$out/analysis" \
    --revision "$revision" > "$out/frozen-analysis-$label.log" 2>&1 || analysis_exit=$?
if [[ "$analysis_exit" != 0 && ! -f "$out/analysis/gate-result.json" ]]; then
    tail -n 50 "$out/frozen-analysis-$label.log"
    exit "$analysis_exit"
fi
"$python" -I -B "$here/reduce-$label.py" report "$out/raw" "$frozen" "$out/analysis" "$receipt" ${scope[@]+"${scope[@]}"}
exit "$analysis_exit"
