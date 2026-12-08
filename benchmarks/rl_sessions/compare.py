# SPDX-License-Identifier: Apache-2.0
"""
Tabulate real-vLLM runs (run_eval.sh output) per workload and policy, and
their change vs FCFS on the same seeds; optionally next to Frontier's
simulated numbers for the same seeds and policies:

    python benchmarks/rl_sessions/compare.py runs/ \\
        --frontier-requests ../Frontier/rl_runs/chameleon/final_eval18/requests.csv.gz

Frontier's requests file has one row per scored call (workload, seed,
policy, arrived, ttft, e2e, ...); its checkpoint policies are matched by
their run directory and file name (ckpt:.../<run>/<file>.pt).
"""

import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd

METRICS = (
    "p50_e2e",
    "p99_e2e",
    "mean_e2e",
    "p50_ttft",
    "p99_ttft",
    "p100_ttft",
    "agent_span_p50",
    "prefix_hit_rate",
)


def real_runs(root: pathlib.Path) -> pd.DataFrame:
    rows = []
    for path in root.glob("*/*/summary.json"):
        summary = json.loads(path.read_text())
        workload_seed = path.parent.parent.name
        match = re.match(r"(.+)_seed(\d+)$", workload_seed)
        calls = pd.read_csv(path.parent / "calls.csv")
        scored = calls[
            calls.scored & (calls.error.isna() | (calls.error.astype(str) == ""))
        ]
        spans = scored.groupby("slot").apply(
            lambda g: g.completed.max() - g.arrived.min(), include_groups=False
        )
        rows.append(
            {
                "workload": match[1],
                "seed": int(match[2]),
                "policy": path.parent.name,
                **{m: summary.get(m, np.nan) for m in METRICS},
                "agent_span_p50": float(spans.median()),
                "num_scored": summary["num_scored"],
                "errors": summary["num_errors"],
                "token_mismatches": summary["num_token_mismatches"],
            }
        )
    return pd.DataFrame(rows)


def _label(policy: str) -> str:
    if policy.startswith("ckpt:"):
        path = pathlib.PurePath(policy[5:])
        return f"ckpt_{path.parent.name}_{path.stem}"
    return policy


def frontier_runs(path: str, keys: pd.DataFrame) -> pd.DataFrame:
    requests = pd.read_csv(path)
    requests["policy"] = requests.policy.map(_label)
    requests = requests.merge(keys, on=["workload", "seed", "policy"])
    rows = []
    for (workload, seed, policy), g in requests.groupby(["workload", "seed", "policy"]):
        done = g.arrived + g.e2e
        spans = done.groupby(g.session).max() - g.arrived.groupby(g.session).min()
        rows.append(
            {
                "workload": workload,
                "seed": seed,
                "policy": policy,
                "p50_e2e": g.e2e.median(),
                "p99_e2e": g.e2e.quantile(0.99),
                "mean_e2e": g.e2e.mean(),
                "p50_ttft": g.ttft.median(),
                "p99_ttft": g.ttft.quantile(0.99),
                "p100_ttft": g.ttft.max(),
                "agent_span_p50": spans.median(),
                "prefix_hit_rate": g.cached.sum() / g.prompt.sum(),
            }
        )
    return pd.DataFrame(rows)


def vs_fcfs(table: pd.DataFrame) -> pd.DataFrame:
    """Per-seed change vs FCFS on the same seed, averaged over seeds."""
    fcfs = table[table.policy == "fcfs"].set_index(["workload", "seed"])
    fcfs = fcfs[list(METRICS)].add_suffix("_fcfs").reset_index()
    joined = table.merge(fcfs, on=["workload", "seed"])
    for m in METRICS[:-1]:
        joined[m] = 100 * (joined[m] / joined[f"{m}_fcfs"] - 1)
    joined["prefix_hit_rate"] = 100 * (
        joined["prefix_hit_rate"] - joined["prefix_hit_rate_fcfs"]
    )
    out = joined.groupby(["workload", "policy"])[list(METRICS)].mean()
    out["seeds"] = joined.groupby(["workload", "policy"]).size()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=pathlib.Path)
    parser.add_argument("--frontier-requests", default=None)
    args = parser.parse_args()
    real = real_runs(args.runs)
    if real.empty:
        raise SystemExit(f"no summary.json under {args.runs}/*/*/")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.2f}".format)
    print("real vLLM, absolute (seed means; seconds, hit rate fraction)")
    print(
        real.groupby(["workload", "policy"])[
            [*METRICS, "num_scored", "errors", "token_mismatches"]
        ].mean()
    )
    print("\nreal vLLM, % change vs FCFS (hit rate: points)")
    print(vs_fcfs(real))
    if args.frontier_requests:
        sim = frontier_runs(
            args.frontier_requests, real[["workload", "seed", "policy"]]
        )
        print("\nFrontier on the same seeds and policies, absolute")
        print(sim.groupby(["workload", "policy"])[list(METRICS)].mean())
        print("\nFrontier, % change vs FCFS")
        print(vs_fcfs(sim))


if __name__ == "__main__":
    main()
