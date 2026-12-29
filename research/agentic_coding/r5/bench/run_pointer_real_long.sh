#!/usr/bin/env bash
# Execute only when campaign authorizes this long-budget followup and independent
# local reviewer marker is present. No final eval, no command generation.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"; elif [[ -x ../../spinor-r1/venv/bin/python ]]; then PY=../../spinor-r1/venv/bin/python; else PY=python; fi
OUT="${OUT:-results-pointer-real-1200-s301}"
mkdir -p "$OUT"
test -s pointer_real_long_review_approval.json
pin=()
if [[ -n "${CPU_CORE:-}" ]]; then pin=(taskset -c "$CPU_CORE"); fi
for model in transformer transformer_pointer_copy transformer_pointer_scrambled; do
  run="$OUT/real-completion_action-$model-250000-1200-s301"
  mkdir -p "$run"
  (
    flock -n 9 || exit 0
    [[ -s "$run/report.json" ]] && exit 0
    extra=()
    [[ ! -s "$run/checkpoint.pt" ]] || extra=(--resume)
    echo "$(date -u +%T) starting $model"
    "${pin[@]}" "$PY" train_pointer_real_long.py --name "$model" --out "$OUT" "${extra[@]}" > "$OUT/$model.log" 2>&1
    echo "$(date -u +%T) done $model"
  ) 9>"$run/.lock"
done
