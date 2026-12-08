# SPDX-License-Identifier: Apache-2.0
"""
Force a request's output tokens: a request whose SamplingParams.extra_args
has "forced_token_ids" (comma-separated token ids; the OpenAI server's
`vllm_xargs`) samples exactly those tokens, in order, while they last.

    vllm serve ... --logits-processors \\
        vllm.v1.sample.logits_processor.forced_tokens:ForcedTokensLogitsProcessor

Trace replay uses it to make a call's output the tokens the trace says the
agent's next call will carry, so the KV blocks vLLM caches while decoding
hash the same as the next prompt's blocks and that prompt hits them, as it
would in production (benchmarks/rl_sessions). Combine with ignore_eos,
min_tokens = max_tokens = len(forced) and temperature 0.
"""

from typing import TYPE_CHECKING, Optional

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import (BatchUpdate,
                                                       LogitsProcessor)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

EXTRA_ARGS_KEY = "forced_token_ids"


def parse_forced_token_ids(value) -> list[int]:
    if isinstance(value, str):
        return [int(t) for t in value.split(",") if t]
    return [int(t) for t in value]


class ForcedTokensLogitsProcessor(LogitsProcessor):

    def __init__(self, vllm_config: "VllmConfig", device: torch.device,
                 is_pin_memory: bool) -> None:
        self.device = device
        self.pin_memory = is_pin_memory
        # batch index -> (forced ids, the request's live output id list)
        self.forced: dict[int, tuple[list[int], list[int]]] = {}
        self.rows = self.cols = None

    def is_argmax_invariant(self) -> bool:
        return False

    @staticmethod
    def _new_state(params: SamplingParams, _prompt: list[int],
                   output: list[int]):
        extra = params.extra_args or {}
        if EXTRA_ARGS_KEY not in extra:
            return None
        return parse_forced_token_ids(extra[EXTRA_ARGS_KEY]), output

    def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
        process_dict_updates(self.forced, batch_update, self._new_state)
        rows, cols = [], []
        for index, (forced, output) in self.forced.items():
            if len(output) < len(forced):
                rows.append(index)
                cols.append(forced[len(output)])
        if rows:
            self.rows = self._tensor(rows)
            self.cols = self._tensor(cols)
        else:
            self.rows = self.cols = None

    def _tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device="cpu",
                            pin_memory=self.pin_memory).to(self.device,
                                                           non_blocking=True)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if self.rows is None:
            return logits
        logits[self.rows] = float("-inf")
        logits[self.rows, self.cols] = 0.0
        return logits
