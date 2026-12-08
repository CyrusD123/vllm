# SPDX-License-Identifier: Apache-2.0
"""
Copy the RL scheduling policy's pure modules (features, observation, model,
history) from a Frontier checkout into vllm/v1/core/sched/rl/frontier/, so
the policy vLLM runs computes exactly the observation it was trained on.

    python tools/sync_frontier_rl.py --frontier ../Frontier          # copy
    python tools/sync_frontier_rl.py --frontier ../Frontier --check  # diff only

Only import lines change. Frontier's Request type is replaced by Any (the
modules only use it in annotations).
"""

import argparse
import difflib
import pathlib
import sys

MODULES = ("history.py", "features.py", "observation.py", "model.py")
DEST = (
    pathlib.Path(__file__).resolve().parents[1]
    / "vllm/v1/core/sched/rl/frontier"
)
HEADER = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    "# Vendored from Frontier frontier/rl/{name} by tools/sync_frontier_rl.py.\n"
    "# Do not edit: change Frontier and re-sync.\n"
    "# ruff: noqa\n"
    "# mypy: ignore-errors\n"
)
REWRITES = (
    (
        "from frontier.entities import Request\n",
        "from typing import Any as Request\n",
    ),
    ("from frontier.rl.", "from vllm.v1.core.sched.rl.frontier."),
)


def vendored(frontier: pathlib.Path, name: str) -> str:
    text = (frontier / "frontier" / "rl" / name).read_text()
    for old, new in REWRITES:
        text = text.replace(old, new)
    return HEADER.format(name=name) + text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontier", required=True, type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    stale = 0
    for name in MODULES:
        new = vendored(args.frontier, name)
        path = DEST / name
        old = path.read_text() if path.exists() else ""
        if old == new:
            continue
        stale += 1
        if args.check:
            sys.stdout.writelines(
                difflib.unified_diff(
                    old.splitlines(True), new.splitlines(True), str(path), name
                )
            )
        else:
            path.write_text(new)
            print(f"updated {path}")
    init = DEST / "__init__.py"
    if not init.exists() and not args.check:
        init.write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            '"""Modules vendored from Frontier (tools/sync_frontier_rl.py)."""\n'
        )
    if args.check and stale:
        print(
            f"{stale} vendored module(s) differ from Frontier", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
