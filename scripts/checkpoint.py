"""Fetch or upload results/ to the private Hugging Face checkpoint dataset.

    python scripts/checkpoint.py pull            # at the start of a run
    python scripts/checkpoint.py push -m "..."   # after a step

Does nothing without HF_WRITE_TOKEN; see pramaan/checkpoint.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramaan.checkpoint import Checkpoint  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pull", "push"])
    parser.add_argument("-m", "--message", default="checkpoint")
    parser.add_argument("--folder", type=Path, default=Path("results"))
    args = parser.parse_args()
    cp = Checkpoint(args.folder)
    if not cp.enabled:
        print("checkpoint: HF_WRITE_TOKEN not set, nothing saved or fetched")
        return 0
    if args.action == "pull":
        cp.pull()
    else:
        cp.push(args.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
