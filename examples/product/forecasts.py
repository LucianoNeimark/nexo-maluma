"""Replay local Play history in completion order and print only aggregate errors."""
import argparse
import json
from pathlib import Path

from nexo.product.dynamics import backtest
from nexo.product.planner import RoundMemory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    memory = RoundMemory(args.runs)
    if not memory.writable:
        parser.error("Invalid or unreadable local forecast history.")
    if not memory.path.exists():
        parser.error("No history yet. Complete comparable local data-parallel runs through Play.")
    print(json.dumps(backtest(memory.rows.values()), indent=2))


if __name__ == "__main__":
    main()
