# SPDX-License-Identifier: Apache-2.0
"""
RLScheduler: vLLM's V1 scheduler in priority mode with a priority policy
(policies.py) that re-ranks the waiting queue before every admission, the way
Frontier's RL scheduler hook does (Frontier frontier/rl/scheduler.py and
frontier/rl/frontier_env.py _BridgePolicy / FrontierFeatureScheduler):

    VLLM_RL_POLICY=/path/best.pt vllm serve ... --scheduling-policy priority \\
        --scheduler-cls vllm.v1.core.sched.rl.scheduler.RLScheduler

What it reproduces from Frontier:
- When: in every step that preempted nothing (the only steps that admit), on
  a non-empty waiting queue, before admission (Scheduler._before_schedule_
  waiting). Every waiting request gets a priority, even a lone one.
- Order: the queue sorts by (priority, arrival, request order), vLLM's
  priority order with Frontier's id tie-break; admission then takes requests
  from the front until budget, batch cap or KV memory runs out, and
  preemption evicts the running request with the largest (priority, arrival),
  both stock vLLM.
- A ranking that admitted nothing is undone (old priorities restored).
- Observation: Frontier's own feature code (vendored in rl/frontier/), fed
  views of vLLM's requests and KV cache: request histories (rankings seen,
  times passed over, ...), sliding windows of queue length, free memory,
  batch tokens and batch time, the recent prefix hit rate, and per waiting
  request its prefix-cache hit, the idle part of the hit, and the hit's
  eviction distance (blocks allocated before it loses a block).

Settings (environment, read by the EngineCore process):
  VLLM_RL_POLICY      fcfs (default), sjf_prefill_tokens[_age<r>|_rel<s>],
                      or a Frontier checkpoint path ending in .pt
  VLLM_RL_DECODING    argmax (default, Frontier's eval decoding) or rank
  VLLM_RL_LOG         optional JSONL path: one line per ranking
  VLLM_RL_EXPECT_USABLE_BLOCKS
                      optional: refuse to start unless the KV cache has
                      exactly this many usable blocks (the simulation's
                      num_blocks; serve.sh sets 28318)
"""

import heapq
import json
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional  # noqa: F401

import numpy as np

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import (PriorityRequestQueue,
                                              SchedulingPolicy)
from vllm.v1.core.sched.rl.frontier.history import (WINDOW_METRICS,
                                                    WINDOW_SIZES,
                                                    RequestHistory,
                                                    SlidingWindow)
from vllm.v1.core.sched.rl.frontier.observation import (ObservationConfig,
                                                        build_observation)
from vllm.v1.core.sched.rl.policies import make_policy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Frontier frontier/rl/scheduler.py: rankings of fewer waiting requests are
# not RL decisions (no history update)
MIN_WAITING_TO_RECORD = 2
# Frontier FrontierFeatureScheduler.HIT_RATE_WINDOW
HIT_RATE_WINDOW = 32
# an observation with no features: what the baselines need (times, ids)
_NO_FEATURES = ObservationConfig((), (), ())


class _OrderedPriorityQueue(PriorityRequestQueue):
    """vLLM's priority queue with Frontier's full sort key (priority,
    arrival, request order). Stock vLLM compares Request objects on a
    (priority, arrival) tie, which raises."""

    def add_request(self, request: Request) -> None:
        heapq.heappush(self._heap, _entry(request))

    def resort(self) -> None:
        self._heap = [_entry(r) for _, _, r in self._heap]
        heapq.heapify(self._heap)


def _entry(request: Request):
    return (request.priority, (request.arrival_time, request.rl_order),
            request)


class _FreeQueueOrder:
    """Position of blocks in the KV free queue (eviction order), tracked
    exactly by patching the queue's mutators: each block entering the queue
    gets the next sequence number (the queue is FIFO), `queued` marks the
    sequence numbers still in it, and the number of blocks ahead of a block is
    a count over that bitmap. Frontier keeps the same with a Fenwick tree;
    numpy keeps append_n of a finished long prompt (thousands of blocks)
    cheap."""

    def __init__(self, queue, num_blocks: int,
                 capacity: int = 1 << 22) -> None:
        self._queue = queue
        self._seq = np.zeros(num_blocks, dtype=np.int64)
        self._queued = np.zeros(capacity, dtype=bool)
        self._next = 0
        self._renumber()
        popleft, popleft_n = queue.popleft, queue.popleft_n
        remove, append_n = queue.remove, queue.append_n

        def tracked_popleft():
            block = popleft()
            self._queued[self._seq[block.block_id]] = False
            return block

        def tracked_popleft_n(n):
            blocks = popleft_n(n)
            if blocks:
                ids = np.fromiter((b.block_id for b in blocks), np.int64,
                                  len(blocks))
                self._queued[self._seq[ids]] = False
            return blocks

        def tracked_remove(block):
            remove(block)
            self._queued[self._seq[block.block_id]] = False

        def tracked_append_n(blocks):
            append_n(blocks)
            self._add(blocks)

        queue.popleft, queue.popleft_n = tracked_popleft, tracked_popleft_n
        queue.remove, queue.append_n = tracked_remove, tracked_append_n
        # BlockPool never calls append; route it through append_n anyway
        queue.append = lambda block: tracked_append_n([block])

    def _free_list(self) -> list:
        return self._queue.get_all_free_blocks()

    def _renumber(self) -> None:
        self._queued[:] = False
        self._next = 0
        self._add(self._free_list(), check=False)

    def _add(self, blocks, check: bool = True) -> None:
        n = len(blocks)
        if not n:
            return
        if check and self._next + n > len(self._queued):
            # the blocks are already linked in: renumbering covers them
            self._renumber()
            return
        ids = np.fromiter((b.block_id for b in blocks), np.int64, n)
        self._seq[ids] = np.arange(self._next, self._next + n)
        self._queued[self._next:self._next + n] = True
        self._next += n

    def ahead(self, block) -> int:
        """Blocks evicted before this one (it must be in the queue)."""
        head = self._queue.fake_free_list_head.next_free_block
        start = int(self._seq[head.block_id])
        return int(np.count_nonzero(
            self._queued[start:self._seq[block.block_id]]))


def _prefix_length(n: int, holds: Callable[[int], bool]) -> int:
    """Largest k <= n with holds(i) for every i < k, for a predicate that is
    true on a prefix (Frontier kv_cache _prefix_length)."""
    low, high = 0, n
    while low < high:
        mid = (low + high + 1) // 2
        if holds(mid - 1):
            low = mid
        else:
            high = mid - 1
    return low


@dataclass
class _RequestView:
    """The request attributes Frontier's features read (frontier_env
    _RequestView), and the job size its SJF baselines read (_OracleRequest:
    num_prefill_tokens is what admission must compute)."""

    id: int
    arrived_at: float
    num_prefill_tokens: int
    num_processed_tokens: int
    num_processed_prefill_tokens: int
    num_processed_decode_tokens: int
    num_restarts: int
    is_prefill_complete: bool
    prefill_completed_at: float
    num_cached_prefill_tokens: int = 0
    num_idle_cached_blocks: int = 0
    evict_distance_blocks: int = -1
    num_decode_tokens: int = 0


class _SchedulerView:
    """What Frontier's observation and baselines read from its scheduler
    (frontier_env._SchedulerView)."""

    tie_break = "arrival"
    decision_mode = "every_batch"

    def __init__(self, scheduler: "RLScheduler", now: float,
                 num_waiting: int) -> None:
        self._scheduler = scheduler
        self.num_priority_levels = scheduler.rl_policy.num_priority_levels
        self.rank_mask = [True] * num_waiting
        self.current_time = now
        self.num_blocks = scheduler.rl_num_blocks
        self.num_free_blocks = scheduler.rl_num_free_blocks
        self.block_size = scheduler.rl_block_size
        self.batch_size_cap = scheduler.max_num_running_reqs
        self.max_num_batched_tokens = scheduler.max_num_scheduled_tokens
        # requests holding KV cache
        self.num_running_requests = len(scheduler.running)
        self.recent_prefix_hit_rate = scheduler.recent_prefix_hit_rate
        self._blocks_held: Optional[dict[int, int]] = None

    @property
    def running_requests(self) -> list[_RequestView]:
        return [
            self._scheduler.request_view(r, waiting=False)
            for r in self._scheduler.running
        ]

    def num_allocated_blocks_of(self, request_id: int) -> int:
        # request_id is the view's id (Request.rl_order)
        if self._blocks_held is None:
            manager = (self._scheduler.kv_cache_manager.coordinator.
                       single_type_managers[0])
            self._blocks_held = {
                r.rl_order: len(manager.req_to_blocks.get(r.request_id, ()))
                for r in self._scheduler.running
            }
        return self._blocks_held.get(request_id, 0)

    def request_history(self, request_id: int) -> RequestHistory:
        return self._scheduler.rl_history.setdefault(request_id,
                                                     RequestHistory())

    def window_stats(self, metric: str, window: str):
        return self._scheduler.rl_windows[(metric, window)].stats()


class RLScheduler(Scheduler):

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.policy == SchedulingPolicy.PRIORITY, (
            "RLScheduler needs --scheduling-policy priority")
        assert not self.waiting
        self.waiting = _OrderedPriorityQueue()
        self.rl_policy = make_policy(
            os.environ.get("VLLM_RL_POLICY", "fcfs"),
            os.environ.get("VLLM_RL_DECODING", "argmax"))
        self._observation_config = (self.rl_policy.observation_config
                                    or _NO_FEATURES)
        self.rl_block_size = self.cache_config.block_size
        pool = self.kv_cache_manager.block_pool
        # usable blocks (block 0 is vLLM's null block; Frontier has none, so
        # matching a simulation with N blocks takes N + 1 here)
        self.rl_num_blocks = pool.num_gpu_blocks - 1
        expected = os.environ.get("VLLM_RL_EXPECT_USABLE_BLOCKS")
        if expected and int(expected) != self.rl_num_blocks:
            raise ValueError(
                f"{self.rl_num_blocks} usable KV blocks, expected {expected}: "
                f"pass --num-gpu-blocks-override {int(expected) + 1}")
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "RLScheduler supports one KV cache group")
        self._caching = bool(self.cache_config.enable_prefix_caching)
        self._free_order = (_FreeQueueOrder(pool.free_block_queue,
                                            pool.num_gpu_blocks)
                            if self._caching else None)
        self._next_order = 0
        self.rl_history: dict[int, RequestHistory] = {}
        self.rl_windows = {(metric, window): SlidingWindow(size)
                           for metric in WINDOW_METRICS
                           for window, size in WINDOW_SIZES.items()}
        self._recent_hits: deque = deque(maxlen=HIT_RATE_WINDOW)
        self._first_token_at: dict[str, float] = {}
        self._preemptions: dict[str, int] = {}
        self._pending: Optional[tuple] = None
        self._skipped: Optional[tuple] = None
        self._predicted_empty: Optional[str] = None
        self._num_skip_errors = 0
        # skip the policy at steps that admit nothing in any order (exact);
        # with 0 it runs anyway and the prediction is only checked
        self._skip_exact = os.environ.get("VLLM_RL_SKIP_EXACT", "1") != "0"
        self._step_started: Optional[float] = None
        self._num_rankings = 0
        log_path = os.environ.get("VLLM_RL_LOG")
        self._log = open(log_path, "a") if log_path else None  # noqa: SIM115
        logger.info(
            "RLScheduler: policy %s, %d usable KV blocks, prefix caching %s",
            self.rl_policy.name, self.rl_num_blocks, self._caching)

    # -- state the observation reads ------------------------------------

    @property
    def rl_num_free_blocks(self) -> int:
        return self.kv_cache_manager.block_pool.get_num_free_blocks()

    @property
    def recent_prefix_hit_rate(self) -> float:
        cached = sum(c for c, _ in self._recent_hits)
        prompt = sum(p for _, p in self._recent_hits)
        return cached / prompt if prompt else 0.0

    def _record(self, metric: str, value: float) -> None:
        for window in WINDOW_SIZES:
            self.rl_windows[(metric, window)].add(value)

    def cache_state(self, request: Request) -> tuple[int, int, int]:
        """(cached tokens, idle cached blocks, eviction distance) of a
        waiting request, as Frontier's RLVLLMv1EngineReplicaScheduler.
        cache_state reads them: the hit admission would get (capped so the
        last token is computed), how many of its blocks no running request
        holds, and how many blocks will be allocated before the hit loses one
        (-1: none idle). vLLM's block hashes are chained, and requests free
        blocks tail first, so the cached blocks and the held blocks of a
        request are both prefixes: binary searches find them."""
        if not self._caching:
            return 0, 0, -1
        hashes = request.block_hashes
        limit = min(len(hashes),
                    max(request.num_tokens - 1, 0) // self.rl_block_size)
        cached = self.kv_cache_manager.block_pool.cached_block_hash_to_block
        found: dict[int, Any] = {}

        def block(i: int):
            if i not in found:
                blocks = cached.get(make_block_hash_with_group_id(
                    hashes[i], 0))
                found[i] = next(iter(blocks.values())) if blocks else None
            return found[i]

        num_hit = _prefix_length(limit, lambda i: block(i) is not None)
        held = _prefix_length(num_hit, lambda i: block(i).ref_cnt > 0)
        idle = num_hit - held
        distance = (self._free_order.ahead(block(num_hit - 1))
                    if idle else -1)
        return num_hit * self.rl_block_size, idle, distance

    def request_view(self, request: Request, waiting: bool,
                     cache_state=(0, 0, -1)) -> _RequestView:
        prompt = request.num_prompt_tokens
        computed = request.num_computed_tokens
        if waiting:
            # a preempted request recomputes its prompt and kept output
            # (Frontier folds them into the waiting view's prompt)
            prompt = request.num_tokens
            computed = (request.num_tokens if self._preemptions.get(
                request.request_id) else 0)
        return _RequestView(
            id=request.rl_order,
            arrived_at=request.arrival_time,
            num_prefill_tokens=prompt,
            num_processed_tokens=computed,
            num_processed_prefill_tokens=min(computed, prompt),
            num_processed_decode_tokens=max(
                request.num_computed_tokens - request.num_prompt_tokens, 0),
            num_restarts=self._preemptions.get(request.request_id, 0),
            is_prefill_complete=(not waiting and request.num_computed_tokens
                                 >= request.num_prompt_tokens),
            prefill_completed_at=self._first_token_at.get(
                request.request_id, 0.0),
            num_cached_prefill_tokens=int(cache_state[0]),
            num_idle_cached_blocks=int(cache_state[1]),
            evict_distance_blocks=int(cache_state[2]),
            num_decode_tokens=max(
                request.max_tokens - request.num_output_tokens, 0),
        )

    # -- request bookkeeping --------------------------------------------

    def add_request(self, request: Request) -> None:
        request.rl_order = self._next_order
        self._next_order += 1
        super().add_request(request)

    def _free_request(self, request: Request):
        self.rl_history.pop(request.rl_order, None)
        self._first_token_at.pop(request.request_id, None)
        self._preemptions.pop(request.request_id, None)
        return super()._free_request(request)

    # -- the step ---------------------------------------------------------

    def schedule(self) -> SchedulerOutput:
        self._record("queue_length", len(self.waiting))
        self._record("free_block_fraction",
                     self.rl_num_free_blocks / self.rl_num_blocks)
        running_before = list(self.running)
        output = super().schedule()
        running_now = set(id(r) for r in self.running)
        for request in running_before:
            if (id(request) not in running_now
                    and request.status == RequestStatus.PREEMPTED):
                self._preemptions[request.request_id] = (
                    self._preemptions.get(request.request_id, 0) + 1)
        if output.total_num_scheduled_tokens > 0:
            self._record("batch_num_tokens",
                         output.total_num_scheduled_tokens)
            self._step_started = time.time()
        else:
            self._step_started = None
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if self._step_started is not None:
            self._record("batch_time", time.time() - self._step_started)
            self._step_started = None
        outputs = super().update_from_output(scheduler_output,
                                             model_runner_output)
        now = time.time()
        for request in self.running:
            if (request.num_output_tokens > 0
                    and request.request_id not in self._first_token_at):
                self._first_token_at[request.request_id] = now
        return outputs

    def _waiting_in_order(self) -> list[Request]:
        # Frontier passes preempted requests first, then the rest, each in
        # queue order
        ordered = [r for _, _, r in sorted(self.waiting._heap,
                                           key=lambda e: e[:2])]
        return ([r for r in ordered if self._preemptions.get(r.request_id)] +
                [r for r in ordered
                 if not self._preemptions.get(r.request_id)])

    def _before_schedule_waiting(self, token_budget: int) -> None:
        self._pending = None
        self._skipped = None
        self._predicted_empty = None
        if not self.waiting:
            return
        start = time.perf_counter()
        now = time.time()
        waiting = self._waiting_in_order()
        states = [self.cache_state(r) for r in waiting]
        reason = self._admits_nothing(waiting, states, token_budget)
        self._predicted_empty = reason
        if reason is not None and self._skip_exact:
            # Whatever the ranking, this step admits nothing, and a ranking
            # that admits nothing is undone (_after_schedule_waiting), so
            # skipping the policy is exact (Frontier
            # scripts/rl/decision_anatomy.py skip_exact). Histories update as
            # for any ranking that admitted nothing.
            self._skipped = (reason, waiting, time.perf_counter() - start,
                             now)
            return
        views = [
            self.request_view(r, True, state)
            for r, state in zip(waiting, states)
        ]
        view = _SchedulerView(self, now, len(waiting))
        obs = build_observation(views, view, self._observation_config)
        action = np.asarray(self.rl_policy.act(obs, views, view),
                            dtype=np.int64)
        assert action.shape == (len(waiting), ) and action.min() >= 0
        previous = [(r, r.priority) for r in waiting]
        for request, priority in zip(waiting, action.tolist()):
            request.priority = int(priority)
        self.waiting.resort()
        ranked = sorted(waiting, key=lambda r: _entry(r)[:2])
        self._pending = (ranked, previous, views, action,
                         time.perf_counter() - start, now)

    def _admits_nothing(self, waiting: list[Request], states,
                        token_budget: int) -> Optional[str]:
        """Why admission from the waiting queue will admit nothing this
        step in any order, or None if it may admit something.

        blocked: no token budget left, or the batch is at max_num_seqs
        (Scheduler.schedule's loop condition). nofit: no waiting request's
        first chunk fits the free KV blocks (KVCacheManager.allocate_slots:
        new blocks plus the idle blocks its prefix hit takes off the free
        queue), and admission stops at the first that does not fit."""
        if (token_budget <= 0
                or len(self.running) >= self.max_num_running_reqs):
            return "blocked"
        if self.connector is not None or self.lora_config is not None:
            return None
        free = self.rl_num_free_blocks
        threshold = self.scheduler_config.long_prefill_token_threshold
        block = self.rl_block_size
        for request, (hit, idle, _) in zip(waiting, states):
            if (request.num_computed_tokens != 0
                    or request.has_encoder_inputs
                    or (request.sampling_params is not None and
                        request.sampling_params.prompt_logprobs is not None)
                    or request.status != RequestStatus.WAITING
                    and request.status != RequestStatus.PREEMPTED):
                return None
            chunk = request.num_tokens - hit
            if 0 < threshold < chunk:
                chunk = threshold
            chunk = min(chunk, token_budget)
            need_tokens = min(hit + chunk, self.max_model_len)
            need = -(-need_tokens // block) - hit // block + idle
            if need <= free:
                return None
        return "nofit"

    def _after_schedule_waiting(self, admitted: list[Request]) -> None:
        for request in admitted:
            # a first admission (Frontier FrontierFeatureScheduler)
            if not self._preemptions.get(request.request_id):
                self._recent_hits.append(
                    (max(request.num_cached_tokens, 0),
                     request.num_prompt_tokens))
        if self._predicted_empty is not None and admitted:
            # a step predicted to admit nothing admitted something: with the
            # skip on, the stale order chose it
            self._num_skip_errors += 1
            logger.error(
                "RLScheduler: predicted %s, but %d request(s) were admitted "
                "(%d such errors)", self._predicted_empty, len(admitted),
                self._num_skip_errors)
        self._predicted_empty = None
        if self._skipped is not None:
            reason, waiting, decision_s, now = self._skipped
            self._skipped = None
            self._num_rankings += 1
            if len(waiting) >= MIN_WAITING_TO_RECORD:
                self._update_history(waiting, [])
            if self._log is not None:
                self._write_skip_log(reason, waiting, admitted, decision_s,
                                     now)
            return
        if self._pending is None:
            return
        ranked, previous, views, action, decision_s, now = self._pending
        self._pending = None
        self._num_rankings += 1
        if len(ranked) >= MIN_WAITING_TO_RECORD:
            self._update_history(ranked, admitted)
        if not admitted:
            # no effect on this step: undo it, so it has none on preemption
            for request, priority in previous:
                request.priority = priority
            self.waiting.resort()
        if self._log is not None:
            self._write_log(ranked, admitted, views, action, decision_s, now)

    def _update_history(self, ranked: list[Request],
                        admitted: list[Request]) -> None:
        # Frontier _BridgePolicy._update_history
        admitted_ids = {r.rl_order for r in admitted}
        admitted_arrivals = sorted(r.arrival_time for r in admitted)
        for position, request in enumerate(ranked):
            history = self.rl_history.setdefault(request.rl_order,
                                                 RequestHistory())
            history.num_decisions_seen += 1
            if admitted:
                history.last_rank_percentile = position / max(
                    1, len(ranked) - 1)
            if request.rl_order in admitted_ids or not admitted:
                continue
            history.times_passed_over += 1
            history.num_overtaken_by += sum(
                1 for arrival in admitted_arrivals
                if arrival > request.arrival_time)

    def _write_log(self, ranked, admitted, views, action, decision_s,
                   now) -> None:
        self._log.write(json.dumps({
            "time": now,
            "decision_ms": 1e3 * decision_s,
            "free_blocks": self.rl_num_free_blocks,
            "num_running": len(self.running),
            "waiting": [{
                "id": v.id,
                "prompt": v.num_prefill_tokens,
                "cached": v.num_cached_prefill_tokens,
                "idle_blocks": v.num_idle_cached_blocks,
                "evict": v.evict_distance_blocks,
                "wait": now - v.arrived_at,
                "priority": int(p),
            } for v, p in zip(views, action.tolist())],
            "ranked": [r.rl_order for r in ranked],
            "admitted": [r.rl_order for r in admitted],
        }) + "\n")
        if self._num_rankings % 100 == 0:
            self._log.flush()

    def _write_skip_log(self, reason, waiting, admitted, decision_s,
                        now) -> None:
        self._log.write(json.dumps({
            "time": now,
            "decision_ms": 1e3 * decision_s,
            "skipped": reason,
            "free_blocks": self.rl_num_free_blocks,
            "num_running": len(self.running),
            "num_waiting": len(waiting),
            "admitted": [r.rl_order for r in admitted],
        }) + "\n")
        if self._num_rankings % 100 == 0:
            self._log.flush()

    def shutdown(self) -> None:
        if self._log is not None:
            self._log.close()
        super().shutdown()
