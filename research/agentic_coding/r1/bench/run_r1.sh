#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="${PYTHON:-python}"
DATA=../data
OUT=results
mkdir -p "$OUT"
while [[ ! -s "$DATA/code_train.npy" || ! -s "$DATA/code_val.npy" || ! -s "$DATA/agent_eval.jsonl" ]]; do sleep 3; done
# Let generator finalize manifests and atomic writes before running.
sleep 2
for pair in "101 transformer" "101 spinor_gated" "101 spinor_loopfilm" "102 spinor_gated" "102 spinor_loopfilm" "102 transformer" "103 spinor_loopfilm" "103 transformer" "103 spinor_gated" "101 spinor_local" "101 spinor_selective" "101 spinor_hybrid" "101 spinor" "102 spinor_local" "102 spinor_selective" "102 spinor_hybrid" "102 spinor" "103 spinor_local" "103 spinor_selective" "103 spinor_hybrid" "103 spinor"; do
  read -r seed name <<< "$pair"
  path="$OUT/$name-250000-s$seed"
  if [[ -s "$path/report.json" ]]; then continue; fi
  extra=()
  if [[ -s "$path/checkpoint.pt" ]]; then extra=(--resume); fi
  echo "$(date -u +%T) starting $name seed=$seed"
  "$PY" train.py --name "$name" --seed "$seed" --data "$DATA" --out "$OUT" "${extra[@]}" > "$OUT/$name-s$seed.log" 2>&1
  "$PY" aggregate.py "$OUT" --out "$OUT/summary.json" > /dev/null
  echo "$(date -u +%T) done $name seed=$seed"
done
