#!/usr/bin/env bash
# Run policies x workloads on real vLLM, one fresh server per run (so every
# run starts with an empty prefix cache):
#
#   POLICIES="fcfs /home/cc/best.pt" WORKLOADS="tracelab_c10_seed1000000" \
#     benchmarks/rl_sessions/run_eval.sh <workload dir> <output dir>
#
# <workload dir> holds Frontier's exported <workload>_seed<seed>.csv files and
# manifest.json (Frontier scripts/rl/export_vllm_workloads.py). Each run
# writes <output dir>/<workload>/<policy label>/{calls.csv,summary.json,
# server.log,decisions.jsonl}; finished runs (summary.json present) are
# skipped, so the script can be restarted. Runs take as long as the
# simulated episode: about 1.5-2 h each.
set -uo pipefail
WORKLOAD_DIR=$(cd "$1" && pwd)
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-8000}
POLICIES=${POLICIES:-"fcfs sjf_prefill_tokens sjf_prefill_tokens_age200 sjf_prefill_tokens_rel30"}
WORKLOADS=${WORKLOADS:?set WORKLOADS, e.g. \"tracelab_c10_seed1000000\"}
PYTHON=${PYTHON:-python}

label() {
  case "$1" in
    *.pt) echo "ckpt_$(basename "$(dirname "$1")")_$(basename "$1" .pt)" ;;
    *) echo "$1" ;;
  esac
}

for workload in $WORKLOADS; do
  csv="$WORKLOAD_DIR/$workload.csv"
  [ -f "$csv" ] || { echo "missing $csv"; exit 1; }
  read -r num_scored warmup_s < <("$PYTHON" -c "
import json, sys
m = json.load(open('$WORKLOAD_DIR/manifest.json'))['$workload.csv']
print(m['num_scored'], m['warmup_s'])")
  for policy in $POLICIES; do
    run="$OUT/$workload/$(label "$policy")"
    if [ -f "$run/summary.json" ]; then
      echo "done already: $run"
      continue
    fi
    mkdir -p "$run"
    rm -f "$run/decisions.jsonl"
    echo "=== $(date) $workload / $policy -> $run"
    PORT=$PORT "$HERE/serve.sh" "$policy" "$run" > "$run/server.log" 2>&1 &
    server=$!
    until curl -sf "localhost:$PORT/health" > /dev/null; do
      if ! kill -0 $server 2> /dev/null; then
        echo "server died; see $run/server.log"
        tail -20 "$run/server.log"
        exit 1
      fi
      sleep 5
    done
    "$PYTHON" "$HERE/replay_sessions.py" --workload "$csv" --output-dir "$run" \
      --url "http://localhost:$PORT" --num-scored "$num_scored" \
      --warmup-s "$warmup_s" --label "$policy" ${REPLAY_ARGS:-} \
      2>&1 | tee "$run/replay.log"
    kill $server
    wait $server 2> /dev/null
    sleep 5
  done
done
