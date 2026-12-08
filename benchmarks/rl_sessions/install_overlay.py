# SPDX-License-Identifier: Apache-2.0
"""
Install this fork's RL scheduler into a pip-installed vLLM 0.10.2 by copying
the files it adds or changes over the installed package. Every change is pure
Python, so the release wheel's compiled kernels are used unchanged and nothing
is built:

    pip install vllm==0.10.2 flashinfer-python==0.3.1
    python benchmarks/rl_sessions/install_overlay.py

Re-run after pulling changes. --check only reports which files differ.
"""

import argparse
import filecmp
import importlib.metadata
import pathlib
import shutil
import sys

FORK = pathlib.Path(__file__).resolve().parents[2]
# files and directories (relative to the fork root) the overlay installs
OVERLAY = (
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/core/sched/rl",
    "vllm/v1/sample/logits_processor/forced_tokens.py",
)
BASE_VERSION = "0.10.2"


def overlay_files():
    for entry in OVERLAY:
        path = FORK / entry
        if path.is_dir():
            yield from (p for p in sorted(path.rglob("*.py")))
        else:
            yield path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    version = importlib.metadata.version("vllm")
    if version != BASE_VERSION:
        print(
            f"installed vllm is {version}; the overlay is for {BASE_VERSION}",
            file=sys.stderr,
        )
        return 1
    # the installed package, found without importing it (import is slow)
    dist = importlib.metadata.distribution("vllm")
    installed = pathlib.Path(dist.locate_file("vllm"))
    assert (installed / "__init__.py").exists(), installed
    assert installed.resolve() != (FORK / "vllm").resolve(), (
        "vllm is installed from this checkout already"
    )
    changed = 0
    for source in overlay_files():
        target = installed / source.relative_to(FORK / "vllm")
        if target.exists() and filecmp.cmp(source, target, shallow=False):
            continue
        changed += 1
        print(f"{'differs' if args.check else 'install'} {source.relative_to(FORK)}")
        if not args.check:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    print(f"{changed} file(s) {'differ' if args.check else 'installed'} in {installed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
