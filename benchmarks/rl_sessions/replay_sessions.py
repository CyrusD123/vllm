# SPDX-License-Identifier: Apache-2.0
"""
Replay a Frontier closed-loop agent workload against a vLLM server, the way
Frontier simulates it, and score it the way Frontier's RL eval does.

    python benchmarks/rl_sessions/replay_sessions.py \\
        --workload tracelab_c10_seed1000000.csv --output-dir runs/x

The workload CSV is a Frontier eval workload (Frontier
scripts/rl/export_vllm_workloads.py): one row per call with arrived_at,
num_prefill_tokens, num_decode_tokens, session_id (the agent slot),
block_hash_ids, think_time and ids_cover_output.

Closed loop (Frontier Simulator._hold_closed_loop_session_calls): each agent
slot sends its calls in order; its first call at arrived_at, every later one
think_time seconds after the previous call completes.

Prompts carry the trace's prefix sharing: block hash id b stands for 16 fixed
token ids (a hash of b), so two calls whose first k ids agree have the same
first 16k tokens, and vLLM's chained block hashes agree exactly where the
trace's ids do (the ids are chained: an id fixes its whole prefix). Where the
ids cover the call's output too (ids_cover_output, as in Frontier, which
caches decoded blocks), the output is forced to those tokens
(vllm/v1/sample/logits_processor/forced_tokens.py), so the blocks vLLM
caches while decoding are the ones the agent's next prompt starts with.
Tokens past the last full block are per-call filler.

Scoring (Frontier frontier/rl/scoring.py ScoreWindow): each agent's first
ceil(num_scored / agents) calls arriving after --warmup-s are scored; the run
stops once all of them complete (calls in flight are aborted).
"""

import argparse
import asyncio
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

BLOCK_SIZE = 16
# token ids used for prompts and outputs: below Llama 3's special tokens
# (128000-128255) and above the ids small byte/punctuation tokens use
TOKEN_LOW, TOKEN_HIGH = 1000, 128000
_BLOCK_SALT = np.uint64(0x9E3779B97F4A7C15)
_FILL_SALT = np.uint64(0xD1B54A32D192ED03)


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer, vectorized over uint64."""
    with np.errstate(over="ignore"):
        x = x.astype(np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _to_tokens(keys: np.ndarray) -> np.ndarray:
    return (TOKEN_LOW + _mix(keys) % np.uint64(TOKEN_HIGH - TOKEN_LOW)).astype(np.int64)


def decode_block_hash_ids(text) -> np.ndarray:
    """Frontier frontier/utils/block_hash_ids.py decode_block_hash_ids."""
    if not isinstance(text, str) or not text.strip():
        return np.zeros(0, dtype=np.int64)
    stripped = text.strip().strip("[]")
    delimiter = "|" if "|" in stripped else ","
    chunks = []
    for part in (p.strip() for p in stripped.split(delimiter)):
        if not part:
            continue
        dash = part.find("-", 1)
        if dash < 0:
            chunks.append(np.array([int(part)], dtype=np.int64))
        else:
            chunks.append(
                np.arange(int(part[:dash]), int(part[dash + 1 :]) + 1, dtype=np.int64)
            )
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def call_tokens(
    index: int, block_ids: np.ndarray, num_prompt: int, num_output: int
) -> tuple[list[int], list[int]]:
    """(prompt token ids, forced output token ids) of a call."""
    total = num_prompt + num_output
    with np.errstate(over="ignore"):
        keys = (
            block_ids.astype(np.uint64)[:, None] * np.uint64(BLOCK_SIZE)
            + np.arange(BLOCK_SIZE, dtype=np.uint64)
        ) ^ _BLOCK_SALT
    sequence = _to_tokens(keys.ravel())[:total]
    if len(sequence) < total:
        with np.errstate(over="ignore"):
            fill = (
                (np.uint64(index + 1) << np.uint64(32))
                + np.arange(total - len(sequence), dtype=np.uint64)
            ) ^ _FILL_SALT
        sequence = np.concatenate([sequence, _to_tokens(fill)])
    return sequence[:num_prompt].tolist(), sequence[num_prompt:].tolist()


@dataclass
class Call:
    index: int
    slot: int
    position: int
    num_prompt: int
    num_output: int
    think_time: Optional[float]
    trace_arrived_at: float
    block_ids: np.ndarray = field(repr=False)
    # filled in by the replay (seconds from the replay's origin)
    arrived: float = math.nan
    first_token: float = math.nan
    completed: float = math.nan
    num_chunks: int = 0
    completion_tokens: int = -1
    cached_tokens: int = -1
    tokens_match: Optional[bool] = None
    error: str = ""
    scored: bool = False

    def record(self) -> dict:
        row = asdict(self)
        row.pop("block_ids")
        row["ttft"] = self.first_token - self.arrived
        row["e2e"] = self.completed - self.arrived
        return row


class Replay:
    def __init__(self, frame: pd.DataFrame, args) -> None:
        self.args = args
        self.url = args.url.rstrip("/") + "/v1/completions"
        self.slots: dict[int, list[Call]] = {}
        for index, row in enumerate(frame.itertuples(index=False)):
            think = getattr(row, "think_time", float("nan"))
            ids = decode_block_hash_ids(getattr(row, "block_hash_ids", ""))
            calls = self.slots.setdefault(int(row.session_id), [])
            calls.append(
                Call(
                    index=index,
                    slot=int(row.session_id),
                    position=len(calls),
                    num_prompt=int(row.num_prefill_tokens),
                    num_output=int(row.num_decode_tokens),
                    think_time=None if think != think else float(think),
                    trace_arrived_at=float(row.arrived_at),
                    block_ids=ids,
                )
            )
        self.calls = [c for calls in self.slots.values() for c in calls]
        self.per_agent = -(-args.num_scored // len(self.slots))
        self.done = asyncio.Event()
        self.origin = 0.0

    def now(self) -> float:
        return time.perf_counter() - self.origin

    # -- scoring (Frontier ScoreWindow) ----------------------------------

    def scored_calls(self) -> list[Call]:
        late = [
            c
            for c in self.calls
            if c.arrived == c.arrived and c.arrived >= self.args.warmup_s
        ]
        late.sort(key=lambda c: (c.arrived, c.index))
        taken: dict[int, int] = {}
        scored = []
        for call in late:
            if taken.get(call.slot, 0) < self.per_agent:
                taken[call.slot] = taken.get(call.slot, 0) + 1
                scored.append(call)
        return scored

    def maybe_stop(self) -> None:
        scored = self.scored_calls()
        if len(scored) == self.per_agent * len(self.slots) and all(
            c.completed == c.completed for c in scored
        ):
            self.done.set()

    # -- sending ----------------------------------------------------------

    async def run_slot(self, session, calls: list[Call]) -> None:
        for call in calls:
            if call.think_time is None:
                wait = call.trace_arrived_at * self.args.think_scale - self.now()
            else:
                wait = call.think_time * self.args.think_scale
            if wait > 0:
                await asyncio.sleep(wait)
            await self.send(session, call)
            self.maybe_stop()
            if self.done.is_set():
                return
        print(f"slot {calls[0].slot} ran out of calls", flush=True)

    async def send(self, session, call: Call) -> None:
        import aiohttp

        prompt, forced = call_tokens(
            call.index, call.block_ids, call.num_prompt, call.num_output
        )
        body = {
            "model": self.args.model,
            "prompt": prompt,
            "max_tokens": call.num_output,
            "min_tokens": call.num_output,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": self.args.verify_tokens,
        }
        if not self.args.no_force_output:
            body["vllm_xargs"] = {"forced_token_ids": ",".join(map(str, forced))}
        call.arrived = self.now()
        received: list[int] = []
        try:
            async with session.post(
                self.url, json=body, timeout=aiohttp.ClientTimeout(total=None)
            ) as response:
                if response.status != 200:
                    call.error = (
                        f"HTTP {response.status}: {(await response.text())[:300]}"
                    )
                    call.completed = self.now()
                    return
                async for raw in response.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[5:])
                    usage = chunk.get("usage")
                    if usage:
                        call.completion_tokens = usage.get("completion_tokens", -1)
                        details = usage.get("prompt_tokens_details") or {}
                        call.cached_tokens = int(details.get("cached_tokens") or 0)
                    for choice in chunk.get("choices") or ():
                        token_ids = choice.get("token_ids")
                        if token_ids:
                            received.extend(token_ids)
                        if token_ids or choice.get("text"):
                            if call.first_token != call.first_token:
                                call.first_token = self.now()
                            call.num_chunks += 1
            call.completed = self.now()
            if self.args.verify_tokens:
                call.tokens_match = received == (
                    forced if not self.args.no_force_output else received
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded per call
            call.error = repr(exc)[:300]
            call.completed = self.now()

    async def run(self) -> None:
        import aiohttp

        # a fresh connection per call: reusing a pooled one the server has just
        # closed for idling (uvicorn's keep-alive timeout) fails the call at
        # once with ServerDisconnectedError, before the server sees it
        connector = aiohttp.TCPConnector(limit=0, force_close=True)
        async with aiohttp.ClientSession(
            connector=connector, read_bufsize=1 << 26
        ) as session:
            self.origin = time.perf_counter() + self.args.lead_s
            tasks = [
                asyncio.create_task(self.run_slot(session, calls))
                for calls in self.slots.values()
            ]
            progress = asyncio.create_task(self.report())
            finished = asyncio.create_task(self.done.wait())
            await asyncio.wait([finished, *tasks], return_when=asyncio.FIRST_COMPLETED)
            if not self.done.is_set():
                # every slot ran out of calls: wait for the rest
                await asyncio.gather(*tasks, return_exceptions=True)
            for task in (*tasks, progress, finished):
                task.cancel()
            await asyncio.gather(*tasks, progress, finished, return_exceptions=True)

    async def report(self) -> None:
        while True:
            await asyncio.sleep(self.args.report_every_s)
            sent = sum(c.arrived == c.arrived for c in self.calls)
            done = sum(c.completed == c.completed for c in self.calls)
            scored = self.scored_calls()
            print(
                f"[{self.now():7.0f}s] sent {sent} done {done} in flight "
                f"{sent - done} scored {sum(c.completed == c.completed for c in scored)}"
                f"/{len(scored)}/{self.per_agent * len(self.slots)} errors "
                f"{sum(bool(c.error) for c in self.calls)}",
                flush=True,
            )


def summarize(calls: pd.DataFrame, per_agent: int, num_agents: int) -> dict:
    scored = calls[calls.scored]
    ok = scored[scored.error.isna() | (scored.error.astype(str) == "")]
    e2e, ttft = ok.e2e.to_numpy(), ok.ttft.to_numpy()

    def q(values, p):
        return float(np.quantile(values, p)) if len(values) else math.nan

    spans = ok.groupby("slot").apply(
        lambda g: g.completed.max() - g.arrived.min(), include_groups=False
    )
    prompt = ok.num_prompt.sum()
    summary = {
        "num_scored": int(len(scored)),
        "num_expected": int(per_agent * num_agents),
        "num_errors": int(
            (calls.error.notna() & (calls.error.astype(str) != "")).sum()
        ),
        "num_token_mismatches": int((calls.tokens_match == False).sum()),  # noqa: E712
        "end_time": float(np.nanmax(calls.completed)),
        "prefix_hit_rate": float(ok.cached_tokens.clip(lower=0).sum() / prompt)
        if prompt
        else math.nan,
        "agent_span_p50": q(spans, 0.5),
        "agent_span_p90": q(spans, 0.9),
        "agent_span_max": float(spans.max()) if len(spans) else math.nan,
    }
    for name, values in (("e2e", e2e), ("ttft", ttft)):
        summary[f"mean_{name}"] = float(values.mean()) if len(values) else math.nan
        for p in (0.5, 0.9, 0.95, 0.99, 1.0):
            summary[f"p{round(100 * p)}_{name}"] = q(values, p)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument(
        "--num-scored", type=int, default=300, help="the eval workload's num_requests"
    )
    parser.add_argument("--warmup-s", type=float, default=600.0)
    parser.add_argument("--lead-s", type=float, default=2.0)
    parser.add_argument("--report-every-s", type=float, default=60.0)
    parser.add_argument(
        "--no-force-output",
        action="store_true",
        help="let the model generate (outputs miss the cache)",
    )
    parser.add_argument(
        "--no-verify-tokens", dest="verify_tokens", action="store_false"
    )
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument(
        "--label", default="", help="the server's policy, stored in summary.json"
    )
    parser.add_argument(
        "--think-scale",
        type=float,
        default=1.0,
        help="smoke tests only: scale think times and start offsets (changes the load)",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.workload)
    too_long = frame.num_prefill_tokens + frame.num_decode_tokens > args.max_model_len
    assert not too_long.any(), f"{too_long.sum()} calls exceed max_model_len"
    os.makedirs(args.output_dir, exist_ok=True)
    replay = Replay(frame, args)
    print(
        f"{len(replay.calls)} calls over {len(replay.slots)} agents, "
        f"{replay.per_agent} scored per agent after {args.warmup_s:.0f} s",
        flush=True,
    )
    start = time.time()
    try:
        asyncio.run(replay.run())
    finally:
        for call in replay.scored_calls():
            call.scored = True
        calls = pd.DataFrame([c.record() for c in replay.calls])
        calls.to_csv(os.path.join(args.output_dir, "calls.csv"), index=False)
        summary = summarize(calls, replay.per_agent, len(replay.slots))
        summary.update(
            workload=os.path.abspath(args.workload),
            wall_s=time.time() - start,
            policy=args.label,
            think_scale=args.think_scale,
        )
        with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
