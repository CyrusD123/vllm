# SPDX-License-Identifier: Apache-2.0
"""
Priority policies for RLScheduler, the ones Frontier's RL stack evaluates
(frontier/rl/agents.py, frontier/rl/torch_agent.py):

  fcfs                              all priorities 0: (arrival) order
  sjf_prefill_tokens[_age<r>][_rel<s>][_cap<s>]
                                    SJF on uncached prefill tokens, with
                                    absolute aging (r tokens per second
                                    waited), relative aging (size / (1 +
                                    wait / s)) or a wait cap
  <path>.pt                         a Frontier checkpoint (argmax decoding,
                                    or VLLM_RL_DECODING=rank)

act(obs, waiting, scheduler) returns one int priority per waiting request (in
obs order); lower runs first.
"""

import re
import time
from typing import Optional

import numpy as np
import torch

from vllm.v1.core.sched.rl.frontier.history import job_size
from vllm.v1.core.sched.rl.frontier.model import (ModelConfig, SchedulerModel,
                                                  collate, full_actions,
                                                  modeled_indices)
from vllm.v1.core.sched.rl.frontier.observation import (Observation,
                                                        ObservationConfig)

# Frontier's training default (TrainConfig.num_priority_levels)
NUM_PRIORITY_LEVELS = 16


class Policy:
    name = "policy"
    # the checkpoint's observation features; baselines only need the
    # per-request cache state, so None skips building the observation
    observation_config: Optional[ObservationConfig] = None
    num_priority_levels = NUM_PRIORITY_LEVELS

    def act(self, obs: Observation, waiting, scheduler) -> np.ndarray:
        raise NotImplementedError


class FCFSPolicy(Policy):
    name = "fcfs"

    def act(self, obs, waiting, scheduler):
        return np.zeros(obs.num_requests, dtype=np.int64)


class SJFPolicy(Policy):
    """frontier/rl/agents.py OracleSJFAgent with key="prefill_tokens" (needs
    no output length). `waiting` holds _OracleRequest-like views:
    num_prefill_tokens is what admission must compute (prompt plus kept
    output for a preempted request), num_cached_prefill_tokens the prefix
    cache hit."""

    def __init__(self, name: str, aging: float = 0.0,
                 relative_aging: Optional[float] = None,
                 cap: Optional[float] = None) -> None:
        self.name = name
        self._aging = aging
        self._relative_aging = relative_aging
        self._cap = cap

    def act(self, obs, waiting, scheduler):
        sizes = np.array([
            job_size(r, "prefill_tokens", scheduler.max_num_batched_tokens)
            for r in waiting
        ], dtype=float)
        waited = obs.time - obs.arrival_times
        sizes -= self._aging * waited
        if self._relative_aging is not None:
            sizes /= 1.0 + waited / self._relative_aging
        if self._cap is not None:
            overdue = waited >= self._cap
            sizes = np.where(overdue, obs.arrival_times, sizes)
            group = np.where(overdue, 0, 1)
        else:
            group = np.zeros(len(sizes), dtype=int)
        order = np.lexsort((obs.request_ids, obs.arrival_times, sizes, group))
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        return ranks


class CheckpointPolicy(Policy):
    """A Frontier checkpoint (frontier/rl/train.py Trainer.save) acting like
    TorchAgent with "argmax" (Frontier's eval decoding) or "rank"."""

    def __init__(self, path: str, decoding: str = "argmax") -> None:
        assert decoding in ("argmax", "rank"), decoding
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        train_config = checkpoint["train_config"]
        self.name = f"checkpoint:{path}@{checkpoint.get('iteration')}"
        self.observation_config = ObservationConfig(
            **train_config.get("observation", {}))
        self.num_priority_levels = int(
            train_config.get("num_priority_levels", NUM_PRIORITY_LEVELS))
        self.model = SchedulerModel(ModelConfig(**checkpoint["model_config"]))
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        config = self.model.config
        assert (config.num_waiting_features ==
                self.observation_config.num_waiting_features
                and config.num_running_features ==
                self.observation_config.num_running_features
                and config.num_global_features ==
                self.observation_config.num_global_features), (
                    "checkpoint and observation feature counts differ: "
                    "re-sync vllm/v1/core/sched/rl/frontier")
        assert config.num_priority_levels == self.num_priority_levels
        self._decoding = decoding
        self.decision_times: list[float] = []

    @torch.no_grad()
    def act(self, obs, waiting, scheduler):
        start = time.perf_counter()
        modeled = modeled_indices(obs, self.model.config.max_queue_len)
        batch = collate([obs], self.model.config, [modeled])
        out = self.model(batch, with_value=False)
        if self._decoding == "argmax":
            levels = out.dist.mode()[0].numpy()
        else:
            levels = self._rank_levels(obs, modeled, out.dist)
        action = full_actions(obs, modeled, levels)
        self.decision_times.append(time.perf_counter() - start)
        return np.asarray(action, dtype=np.int64)

    @staticmethod
    def _rank_levels(obs, modeled, dist) -> np.ndarray:
        # frontier/rl/torch_agent.py TorchAgent._rank_levels
        num_levels = dist.num_levels
        probs = dist.level_log_probs()[0, :len(modeled)].exp()
        expected = (probs * torch.arange(num_levels,
                                         dtype=probs.dtype)).sum(-1)
        order = np.lexsort((
            np.asarray(obs.request_ids)[modeled],
            np.asarray(obs.arrival_times)[modeled],
            expected.numpy(),
        ))
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(len(order))
        return ranks * num_levels // max(1, len(order))


_SJF_NAME = re.compile(r"^sjf_prefill_tokens(?:_age(?P<aging>[0-9.]+))?"
                       r"(?:_rel(?P<rel>[0-9.]+))?(?:_cap(?P<cap>[0-9.]+))?$")


def make_policy(spec: str, decoding: str = "argmax") -> Policy:
    """A policy from its VLLM_RL_POLICY spec (module docstring)."""
    if spec == "fcfs":
        return FCFSPolicy()
    match = _SJF_NAME.match(spec)
    if match:
        return SJFPolicy(
            spec,
            aging=float(match["aging"]) if match["aging"] else 0.0,
            relative_aging=float(match["rel"]) if match["rel"] else None,
            cap=float(match["cap"]) if match["cap"] else None,
        )
    if spec.endswith(".pt"):
        return CheckpointPolicy(spec, decoding)
    raise ValueError(f"unknown VLLM_RL_POLICY {spec!r}. {__doc__}")
