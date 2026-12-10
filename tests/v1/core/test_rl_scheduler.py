# SPDX-License-Identifier: Apache-2.0
"""RLScheduler (vllm/v1/core/sched/rl) and the forced-tokens logits processor.

The checkpoint test runs a Frontier checkpoint when FRONTIER_RL_CHECKPOINT
points at one (e.g. Frontier rl_runs/chameleon/ppo_pure_e2e_w1/best.pt)."""

import json
import os
import random

import numpy as np
import pytest
import torch

from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils import sha256
from vllm.v1.core.kv_cache_utils import (get_request_block_hasher,
                                         init_none_hash)
from vllm.v1.core.sched.rl.scheduler import RLScheduler
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                        KVCacheGroupSpec)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.sample.logits_processor.forced_tokens import (
    ForcedTokensLogitsProcessor)
from vllm.v1.sample.logits_processor.interface import BatchUpdate
from vllm.v1.structured_output import StructuredOutputManager

BLOCK = 16


def make_scheduler(monkeypatch, policy: str, num_blocks: int = 200,
                   max_num_batched_tokens: int = 256,
                   max_num_seqs: int = 16) -> RLScheduler:
    monkeypatch.setenv("VLLM_RL_POLICY", policy)
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        policy="priority",
    )
    model_config = ModelConfig(model="facebook/opt-125m",
                               trust_remote_code=True,
                               dtype="float16",
                               seed=42,
                               max_model_len=2048)
    cache_config = CacheConfig(block_size=BLOCK,
                               gpu_memory_utilization=0.9,
                               swap_space=0,
                               cache_dtype="auto",
                               enable_prefix_caching=True)
    vllm_config = VllmConfig(scheduler_config=scheduler_config,
                             model_config=model_config,
                             cache_config=cache_config)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(['layer'],
                             FullAttentionSpec(BLOCK, 1, 1, torch.float32,
                                               False))
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return RLScheduler(vllm_config=vllm_config,
                       kv_cache_config=kv_cache_config,
                       log_stats=True,
                       structured_output_manager=StructuredOutputManager(
                           vllm_config))


_hasher = None


def make_request(name: str, tokens: list[int], max_tokens: int = 4,
                 arrival: float = 0.0) -> Request:
    global _hasher
    if _hasher is None:
        init_none_hash(sha256)
        _hasher = get_request_block_hasher(BLOCK, sha256)
    return Request(request_id=name,
                   prompt_token_ids=tokens,
                   sampling_params=SamplingParams(max_tokens=max_tokens,
                                                  ignore_eos=True),
                   pooling_params=None,
                   eos_token_id=None,
                   arrival_time=arrival,
                   block_hasher=_hasher)


def step(scheduler: RLScheduler) -> list[str]:
    """One schedule + model step; returns the ids of newly admitted
    requests, in admission order."""
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    sampled = []
    for req_id in req_ids:
        request = scheduler.requests[req_id]
        done_prefill = request.num_computed_tokens >= request.num_tokens
        sampled.append([7] if done_prefill else [])
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(req_ids=req_ids,
                          req_id_to_index={r: i
                                           for i, r in enumerate(req_ids)},
                          sampled_token_ids=sampled,
                          logprobs=None,
                          prompt_logprobs_dict={},
                          pooler_output=[]))
    return [r.req_id for r in output.scheduled_new_reqs]


def tokens(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(100, 30000) for _ in range(n)]


@pytest.mark.parametrize("policy,first", [("fcfs", "long"),
                                          ("sjf_prefill_tokens", "short")])
def test_policy_orders_admission(monkeypatch, policy, first):
    # a small token budget and batch cap: one request admitted per step
    scheduler = make_scheduler(monkeypatch, policy, max_num_seqs=1)
    scheduler.add_request(make_request("long", tokens(1, 200), arrival=1.0))
    scheduler.add_request(make_request("mid", tokens(2, 100), arrival=2.0))
    scheduler.add_request(make_request("short", tokens(3, 40), arrival=3.0))
    assert step(scheduler) == [first]


def test_lone_and_empty_rankings_are_undone(monkeypatch):
    scheduler = make_scheduler(monkeypatch, "sjf_prefill_tokens",
                               max_num_seqs=1)
    scheduler.add_request(make_request("a", tokens(1, 40), arrival=1.0))
    scheduler.add_request(make_request("b", tokens(2, 30), arrival=2.0))
    assert step(scheduler) == ["b"]
    # batch cap reached: the ranking of "a" admits nothing and is undone
    while scheduler.running:
        before = scheduler.requests["a"].priority
        step(scheduler)
        if scheduler.running and "a" not in [
                r.request_id for r in scheduler.running
        ]:
            assert scheduler.requests["a"].priority == before
    assert scheduler.rl_history  # rankings of 2 requests were recorded


def _check_free_order(scheduler: RLScheduler) -> None:
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.free_block_queue.get_all_free_blocks()
    order = scheduler._free_order
    for position in sorted(random.Random(0).sample(range(len(free)),
                                                   min(40, len(free)))):
        assert order.ahead(free[position]) == position


def _scan_cache_state(scheduler: RLScheduler, request: Request):
    """cache_state by a linear scan of the request's blocks."""
    pool = scheduler.kv_cache_manager.block_pool
    limit = max(request.num_tokens - 1, 0) // BLOCK
    hit = []
    for block_hash in request.block_hashes[:limit]:
        blocks = pool.get_cached_block(block_hash, [0])
        if blocks is None:
            break
        hit.append(blocks[0])
    idle = [b for b in hit if b.ref_cnt == 0]
    if not idle:
        return len(hit) * BLOCK, 0, -1
    free = pool.free_block_queue.get_all_free_blocks()
    position = {id(b): i for i, b in enumerate(free)}
    return len(hit) * BLOCK, len(idle), min(position[id(b)] for b in idle)


def test_cache_state_and_free_order_match_scans(monkeypatch):
    """Agent-like sessions: each call extends its session's previous prompt,
    so prompts share prefixes and evict each other's cached blocks."""
    scheduler = make_scheduler(monkeypatch, "sjf_prefill_tokens_rel30",
                               num_blocks=120, max_num_seqs=4)
    rng = random.Random(0)
    sessions = {s: tokens(100 + s, rng.randrange(20, 200)) for s in range(6)}
    checked = 0
    calls = 0
    kinds = set()
    for _ in range(400):
        if calls < 40 and rng.random() < 0.3:
            s = rng.randrange(6)
            sessions[s] = sessions[s] + tokens(1000 + calls,
                                               rng.randrange(5, 120))
            sessions[s] = sessions[s][-900:]
            scheduler.add_request(
                make_request(f"c{calls}", list(sessions[s]),
                             max_tokens=rng.randrange(1, 20),
                             arrival=float(calls)))
            calls += 1
        for request in list(scheduler.waiting):
            state = scheduler.cache_state(request)
            assert state == _scan_cache_state(scheduler, request)
            checked += 1
            # miss / hit held by a running request / idle hit / partly idle
            held = state[0] // BLOCK - state[1]
            kinds.add((state[0] > 0, held > 0, state[1] > 0))
        _check_free_order(scheduler)
        if scheduler.waiting or scheduler.running:
            step(scheduler)
    assert checked > 50
    # the walk covered every kind of hit, with nonzero eviction distances
    assert {(False, False, False), (True, False, True),
            (True, True, False)} <= kinds, kinds


def _run_sessions(monkeypatch, policy: str, skip: bool, log) -> tuple:
    """Agent-like sessions on a small KV pool, so steps run out of token
    budget, batch slots and free blocks. Returns every step's scheduled
    tokens per request, the final histories, and the scheduler."""
    monkeypatch.setenv("VLLM_RL_SKIP_EXACT", "1" if skip else "0")
    monkeypatch.setenv("VLLM_RL_LOG", str(log))
    scheduler = make_scheduler(monkeypatch, policy, num_blocks=90,
                               max_num_batched_tokens=128, max_num_seqs=4)
    rng = random.Random(3)
    sessions = {s: tokens(200 + s, rng.randrange(20, 200)) for s in range(8)}
    schedule = []
    calls = 0
    for _ in range(3000):
        if calls < 80 and rng.random() < 0.25:
            s = rng.randrange(8)
            sessions[s] = (sessions[s] +
                           tokens(2000 + calls, rng.randrange(5, 200)))[-1200:]
            scheduler.add_request(
                make_request(f"c{calls}", list(sessions[s]),
                             max_tokens=rng.randrange(1, 40),
                             arrival=float(calls)))
            calls += 1
        if not (scheduler.waiting or scheduler.running):
            continue
        output = scheduler.schedule()
        schedule.append(dict(output.num_scheduled_tokens))
        req_ids = list(output.num_scheduled_tokens)
        sampled = [[7] if scheduler.requests[r].num_computed_tokens >=
                   scheduler.requests[r].num_tokens else [] for r in req_ids]
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(req_ids=req_ids,
                              req_id_to_index={
                                  r: i
                                  for i, r in enumerate(req_ids)
                              },
                              sampled_token_ids=sampled,
                              logprobs=None,
                              prompt_logprobs_dict={},
                              pooler_output=[]))
    assert calls == 80 and not scheduler.waiting and not scheduler.running
    scheduler.shutdown()
    return schedule, dict(scheduler.rl_history), scheduler


_SKIP_POLICIES = ["sjf_prefill_tokens_rel30"] + (
    [os.environ["FRONTIER_RL_CHECKPOINT"]]
    if os.environ.get("FRONTIER_RL_CHECKPOINT") else [])


@pytest.mark.parametrize("policy", _SKIP_POLICIES)
def test_skipping_steps_that_admit_nothing_is_exact(monkeypatch, tmp_path,
                                                    policy):
    base, base_history, base_scheduler = _run_sessions(
        monkeypatch, policy, False, tmp_path / "base.jsonl")
    skip, skip_history, skip_scheduler = _run_sessions(
        monkeypatch, policy, True, tmp_path / "skip.jsonl")
    # with the skip off, no step predicted empty admitted anything
    assert base_scheduler._num_skip_errors == 0
    assert skip_scheduler._num_skip_errors == 0
    assert skip == base
    assert skip_history == base_history
    reasons = [
        json.loads(line).get("skipped")
        for line in (tmp_path / "skip.jsonl").read_text().splitlines()
    ]
    assert reasons.count("blocked") > 10 and reasons.count("nofit") > 10, (
        reasons.count("blocked"), reasons.count("nofit"))
    assert len(reasons) == base_scheduler._num_rankings


@pytest.mark.skipif(not os.environ.get("FRONTIER_RL_CHECKPOINT"),
                    reason="set FRONTIER_RL_CHECKPOINT to a Frontier .pt")
def test_checkpoint_policy_ranks(monkeypatch, tmp_path):
    log = tmp_path / "decisions.jsonl"
    monkeypatch.setenv("VLLM_RL_LOG", str(log))
    scheduler = make_scheduler(monkeypatch,
                               os.environ["FRONTIER_RL_CHECKPOINT"],
                               num_blocks=300, max_num_seqs=4)
    rng = random.Random(1)
    shared = tokens(5, 300)
    for i in range(30):
        prompt = (shared[:rng.randrange(0, 300)] +
                  tokens(50 + i, rng.randrange(10, 300)))
        scheduler.add_request(
            make_request(f"r{i}", prompt, max_tokens=rng.randrange(1, 30),
                         arrival=float(i) * 0.01))
    for _ in range(2000):
        if not (scheduler.waiting or scheduler.running):
            break
        step(scheduler)
    assert not scheduler.waiting and not scheduler.running
    policy = scheduler.rl_policy
    assert policy.decision_times
    scheduler.shutdown()
    lines = log.read_text().splitlines()
    assert len(lines) == scheduler._num_rankings > 0
    print(f"{len(policy.decision_times)} decisions, "
          f"{1e3 * np.mean(policy.decision_times):.2f} ms mean")


def test_forced_tokens_processor():
    processor = ForcedTokensLogitsProcessor(None, torch.device("cpu"), False)
    forced = [5, 9, 2]
    output: list[int] = []
    other: list[int] = []
    params = SamplingParams(max_tokens=3,
                            extra_args={"forced_token_ids": "5,9,2"})
    processor.update_state(
        BatchUpdate(batch_size=2,
                    removed=[],
                    added=[(0, params, [1, 2], output),
                           (1, SamplingParams(max_tokens=3), [3], other)],
                    moved=[]))
    for expected in forced:
        logits = torch.randn(2, 16)
        unforced = logits[1].clone()
        logits = processor.apply(logits)
        assert int(logits[0].argmax()) == expected
        assert torch.equal(logits[1], unforced)
        output.append(expected)
        processor.update_state(None)
    assert processor.rows is None


def test_expected_usable_blocks(monkeypatch):
    # block 0 is vLLM's null block: 200 allocated -> 199 usable
    monkeypatch.setenv("VLLM_RL_EXPECT_USABLE_BLOCKS", "199")
    assert make_scheduler(monkeypatch, "fcfs", num_blocks=200).rl_num_blocks == 199
    monkeypatch.setenv("VLLM_RL_EXPECT_USABLE_BLOCKS", "200")
    with pytest.raises(ValueError, match="--num-gpu-blocks-override 201"):
        make_scheduler(monkeypatch, "fcfs", num_blocks=200)
