"""Rank candidate plans locally. Run with python -m examples.product.wan [profile.json]."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from nexo.product.wan import Link, Node, plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    try:
        data = json.loads(args.profile.read_text(encoding="utf-8"))
        options = plans([Node(**n) for n in data["nodes"]], [Link(**e) for e in data["links"]], args.steps)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if not options:
        parser.error("No placement fits these capacities and authorized routes")
    best = {}
    for p in options:
        best.setdefault(len(p.stages), p)
    print(json.dumps(dict(
        scope="Estimate only. Training and checkpoint tensors. No startup, evaluation or disk time.",
        profile=args.profile.name, steps=args.steps, feasible=len(options),
        best_by_size=[dict(asdict(p), ms=round(p.ms, 2), coordinator=p.coordinator)
                      for p in best.values()]), indent=2))


if __name__ == "__main__":
    main()
