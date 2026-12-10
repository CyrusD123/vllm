# RL scheduling policies on real vLLM: agent-session replay

Runs the queue-ranking policies trained in the Frontier simulator (Frontier
`frontier/rl`) inside vLLM 0.10.2's V1 scheduler and replays Frontier's
closed-loop agent workloads (TraceLab / FreeInference, 8 or 10 agents)
against it.

## Pieces

| Piece | What it does |
|---|---|
| `vllm/v1/core/sched/rl/scheduler.py` (`RLScheduler`) | Priority-mode scheduler that lets a policy re-rank the whole waiting queue before each admission, exactly where Frontier's hook does (steps that preempted nothing). A ranking that admits nothing is undone. Keeps the request histories, sliding windows, recent hit rate and per-request prefix-cache state (hit, idle part, eviction distance) that the policy observes. |
| `vllm/v1/core/sched/rl/policies.py` | `fcfs`, `sjf_prefill_tokens[_age<r>][_rel<s>][_cap<s>]` (Frontier's `OracleSJFAgent` on uncached prefill tokens), or a Frontier checkpoint `*.pt` (argmax decoding, as in Frontier's eval). |
| `vllm/v1/core/sched/rl/frontier/` | Frontier's `features.py`, `observation.py`, `model.py` and `history.py`, vendored unchanged except imports (`tools/sync_frontier_rl.py`; `--check` diffs them against a Frontier checkout). |
| `vllm/v1/sample/logits_processor/forced_tokens.py` | Forces each call's output tokens (`vllm_xargs.forced_token_ids`), so decoded blocks hash like the agent's next prompt. |
| `vllm/v1/core/sched/scheduler.py` | Two no-op hooks around waiting admission (`_before_schedule_waiting`, `_after_schedule_waiting`); the only change to stock code. |
| `benchmarks/rl_sessions/replay_sessions.py` | Closed-loop client with Frontier's scoring window. |
| `benchmarks/rl_sessions/{serve.sh,run_eval.sh,compare.py,install_overlay.py}` | Server launch, the policy × workload loop, result tables, install. |

## Prefix caching: why vLLM reuses the same blocks Frontier does

The traces name every full 16-token block by a chained id (an id fixes its
whole prefix). The client turns block id `b` into 16 fixed token ids (a hash of
`b`), so two calls share their first k blocks of tokens exactly when they share
their first k ids, and vLLM's chained block hashes match wherever the trace's
ids do. The ids also cover each call's output (`ids_cover_output`). The output
is forced to those tokens, so the blocks vLLM caches while decoding are the
ones the agent's next prompt starts with. Checked on the exported workloads:
over 3,598 consecutive calls of the same agent, the token-level shared prefix
equals the id-level one in every case. About 1% of the reused blocks are
previously decoded output. Tokens past a call's last full block are per-call
filler, as the trace has no id for them.

## On the node (A100 80GB)

```bash
# 1. vLLM 0.10.2 (the version Frontier's A100 profile was validated against)
#    plus FlashInfer 0.3.1 (Frontier's profile used FlashInfer). Python 3.12.
python3.12 -m venv ~/venv && source ~/venv/bin/activate
pip install -U pip
pip install vllm==0.10.2 flashinfer-python==0.3.1 aiohttp pandas
# FlashInfer JIT-compiles at first start: it needs CUDA 12.8 nvcc and the cuRAND/cuBLAS headers
# (apt: cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 libcurand-dev-12-8 libcublas-dev-12-8;
# without libcurand-dev the server dies on `curand.h: No such file or directory`).
# 0.10.2 has no upper bound on transformers; 5.x breaks it. Pin the 4.56 line it shipped with.
pip install "transformers==4.56.1" && pip uninstall -y kernels; pip check
# 2. This fork's branch (push it, or rsync the checkout) and its RL files
#    copied over the installed package. Pure Python: no build.
git clone -b rl-scheduler git@github.com:CyrusD123/vllm.git ~/vllm
python ~/vllm/benchmarks/rl_sessions/install_overlay.py
# 3. Model access (Llama 3.1 is gated)
huggingface-cli login
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct
# 4. Workloads and checkpoint from the laptop (Frontier repo):
#    .venv/bin/python scripts/rl/export_vllm_workloads.py \
#        --config rl_runs/chameleon/ppo_pure_e2e_w1/config.yaml --output-dir data/vllm_workloads
#    rsync -a data/vllm_workloads rl_runs/chameleon/ppo_pure_e2e_w1/best.pt cc@<node>:~/
```

Do not use `VLLM_USE_PRECOMPILED=1 pip install -e .` without
`VLLM_PRECOMPILED_WHEEL_LOCATION=<the vllm-0.10.2 wheel>`. Without it,
0.10.2's `setup.py` falls back to the *nightly* wheel's kernels.

### Smoke test (about 10 minutes)

Run everything from outside `~/vllm` (e.g. `~`). vLLM inspects the model in a
`python -m` subprocess, which puts the current directory first on the import
path, so started inside the checkout the server dies with `No module named 'vllm._C'`.

```bash
cd ~
mkdir -p /tmp/smoke
~/vllm/benchmarks/rl_sessions/serve.sh ~/best.pt /tmp/smoke > /tmp/smoke/server.log 2>&1 &
until curl -sf localhost:8000/health > /dev/null; do sleep 10; done   # first start JIT-compiles FlashInfer: minutes
grep -m1 -E "FlashInfer|FLASHINFER" /tmp/smoke/server.log   # the attention backend
grep -m1 "RLScheduler: policy" /tmp/smoke/server.log         # policy + 28318 usable KV blocks
python ~/vllm/benchmarks/rl_sessions/replay_sessions.py \
    --workload ~/vllm_workloads/tracelab_c10_seed1000000.csv --output-dir /tmp/smoke \
    --think-scale 0.05 --warmup-s 30 --num-scored 40
# expect num_errors 0, num_token_mismatches 0, prefix_hit_rate ~0.7-0.9,
# and /tmp/smoke/decisions.jsonl growing (decision_ms ~1-2)
```

`--think-scale` shortens think times for smoke tests only: it changes the load.

### Full runs

Each run takes as long as Frontier's simulated episode: the 600 s warm-up
plus each agent's 30 (c10) or 38 (c8) scored calls. Frontier's 18-seed eval
averaged 1.9 h (TL c10), 1.9 h (FI c10), 1.6 h (TL c8) and 1.7 h (FI c8) per
run, with the longest at 4 h. One seed of 5 policies × 4 workloads is therefore
about 35 h.

```bash
cd ~
POLICIES="fcfs $HOME/best.pt sjf_prefill_tokens sjf_prefill_tokens_age200 sjf_prefill_tokens_rel30" \
WORKLOADS="tracelab_c10_seed1000000 freeinference_c10_seed1000000" \
  nohup ~/vllm/benchmarks/rl_sessions/run_eval.sh ~/vllm_workloads ~/runs > ~/run_eval.log 2>&1 &
python ~/vllm/benchmarks/rl_sessions/compare.py ~/runs        # any time; add --frontier-requests
```

`run_eval.sh` starts a fresh server per run (empty prefix cache) and skips
runs that already have `summary.json`, so it can be restarted. To compare
with the simulator, copy Frontier's
`rl_runs/chameleon/final_eval18/requests.csv.gz` to the node and pass it as
`--frontier-requests`.

## Settings that must match Frontier

- `VLLM_ATTENTION_BACKEND=FLASHINFER`, set in `serve.sh`.
- `--max-num-batched-tokens 2048 --max-num-seqs 256 --max-model-len 131072`.
- 28,318 usable KV blocks, the `num_blocks` of every workload in
  `rl_runs/chameleon/*/config.yaml`. Frontier's block pool has no null block,
  while vLLM reserves block 0, so `serve.sh` passes
  `--num-gpu-blocks-override 28319`. `RLScheduler` refuses to start unless
  the usable count equals `VLLM_RL_EXPECT_USABLE_BLOCKS` (28318, set by
  `serve.sh`). Memory pressure is then the same as in simulation. The
  override fixes the count however much memory vLLM profiles on the node; the
  extra block is 2 MiB, and vLLM chose 28,318 by itself at
  `--gpu-memory-utilization 0.9`.
- `--scheduling-policy priority`; FCFS also runs through `RLScheduler` with
  all-zero priorities, as in Frontier, so preemption order is the same for
  every policy.
- Async scheduling off (the 0.10.2 default).

## Known differences from the simulator

- Real step times include CPU overhead and the policy's own ~1-2 ms per
  ranking, which Frontier does not charge.
- Client-side TTFT includes the HTTP and detokenization path.
- Batch-time window features use measured wall time between `schedule()` and
  `update_from_output()`.

## Tests

```bash
# from outside the checkout, so the installed (compiled) vllm is imported, not the source tree
mkdir -p ~/rltest && cp tests/v1/core/test_rl_scheduler.py ~/rltest/ && cd ~/rltest
FRONTIER_RL_CHECKPOINT=~/best.pt pytest test_rl_scheduler.py -p no:cacheprovider && cd -
python tools/sync_frontier_rl.py --frontier ../Frontier --check
```

The tests check SJF and FCFS admission order, `cache_state` and the
eviction-order tracker against linear scans of vLLM's cache, the checkpoint
policy running inside the scheduler, and the forced-token processor. They run
on CPU (macOS included).

## Why vLLM 0.10.2 and not a newer release

Frontier models vLLM 0.10.x (its profiling environment pins
`vllm>=0.10,<0.11`, and the A100 profile was validated against 0.10.2).
Newer vLLM fixes nothing in Frontier's model for this setup, and changes
defaults that would make real vLLM diverge from it:

- **Full-prompt admission** (`scheduler_reserve_full_isl=True` on main):
  a new request is admitted only if its whole prompt fits in KV. 0.10.2 and
  Frontier admit once the first chunk fits. With 100k-token prompts under
  memory pressure, this changes the admissions and preemptions the policy was
  trained on.
- **Async scheduling** (on by default on main): step N+1 is scheduled before
  step N's output returns, so the scheduler sees state one step late.
  Frontier schedules synchronously.
- **CUDA graphs**: FULL_AND_PIECEWISE by default, against Frontier's piecewise
  profile. **Kernels**: torch 2.13 and FlashInfer 0.7, against 2.8 and 0.3.1.
  Both change step times.
- The parts that matter here are unchanged: waiting admission is skipped in
  steps that preempt, the victim is the running request with the largest
  (priority, arrival), and preemption frees all blocks and recomputes. Main
  also breaks (priority, arrival) ties by request id, which RLScheduler's
  queue does on 0.10.2.
- RLScheduler would need porting to main's scheduler, which is about 3,400
  lines against 1,300 and adds KV-holding and deferred waiting queues.
