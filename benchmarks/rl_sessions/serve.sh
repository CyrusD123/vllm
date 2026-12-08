#!/usr/bin/env bash
# Start vLLM with the RL scheduler and a priority policy, configured like
# Frontier's a100_llama31_8b preset (A100 80GB, Llama-3.1-8B, vLLM 0.10.2,
# FlashInfer, 2048-token steps, 256 sequences, 128k context, 28,318 KV
# blocks, piecewise CUDA graphs) with prefix caching on:
#
#   benchmarks/rl_sessions/serve.sh <policy> <log dir> [extra vllm args]
#
# <policy>: fcfs | sjf_prefill_tokens | sjf_prefill_tokens_age200 |
#           sjf_prefill_tokens_rel30 | /path/to/checkpoint.pt
# The decision log goes to <log dir>/decisions.jsonl.
set -euo pipefail
POLICY=$1
LOG_DIR=$2
shift 2
mkdir -p "$LOG_DIR"

# Frontier's A100 profile was measured with FlashInfer attention
export VLLM_ATTENTION_BACKEND=FLASHINFER
export VLLM_RL_POLICY="$POLICY"
export VLLM_RL_DECODING="${VLLM_RL_DECODING:-argmax}"
export VLLM_RL_LOG="$LOG_DIR/decisions.jsonl"
# Frontier's eval workloads (rl_runs/chameleon/*/config.yaml num_blocks)
# simulate 28,318 usable KV blocks. vLLM reserves block 0 as its null block,
# so it allocates one more; RLScheduler refuses to start on a mismatch.
USABLE_BLOCKS=${USABLE_BLOCKS:-28318}
export VLLM_RL_EXPECT_USABLE_BLOCKS=$USABLE_BLOCKS

exec vllm serve "${MODEL:-meta-llama/Llama-3.1-8B-Instruct}" \
  --port "${PORT:-8000}" \
  --seed 0 \
  --max-model-len 131072 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 256 \
  --num-gpu-blocks-override "$((USABLE_BLOCKS + 1))" \
  --enable-prefix-caching \
  --scheduling-policy priority \
  --scheduler-cls vllm.v1.core.sched.rl.scheduler.RLScheduler \
  --logits-processors vllm.v1.sample.logits_processor.forced_tokens:ForcedTokensLogitsProcessor \
  --enable-prompt-tokens-details \
  "$@"
