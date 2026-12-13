"""Evaluate local drafts against held-out synthetic questions. Only print aggregates."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from .knowledge import _normal
from .service import Desk
from .weights import ROOT, WEIGHTS, digest


def _cases(path, data, receipt):
    seen = set()
    for split in ("train", "valid"):
        source = data / f"{split}.jsonl"
        if not receipt or digest(source) != receipt[split + "_sha256"]:
            raise ValueError
        with source.open(encoding="utf-8") as rows:
            for line in rows:
                user = json.loads(line)["messages"][1]
                if user["role"] != "user":
                    raise ValueError
                seen.add(_normal(json.loads(user["content"])["consulta"]))

    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError
    parsed = []
    for case in cases:
        question, action = case["question"], case["action"]
        key = _normal(question)
        groups = case.get("groups", [])
        if (not key or len(question) > 500 or key in seen
                or action not in ("reply", "handoff", "no_reply")
                or not isinstance(groups, list) or bool(groups) != (action == "reply")):
            raise ValueError
        seen.add(key)
        normalized = []
        for group in groups:
            if not isinstance(group, list) or not group or not all(map(_normal, group)):
                raise ValueError
            normalized.append([f" {_normal(term)} " for term in group])
        parsed.append((question, action, normalized))
    return parsed


def score(desk, cases, variant):
    counts = {k: {"passed": 0, "total": 0} for k in ("reply", "handoff", "no_reply")}
    metrics = {k: [] for k in ("inference_ms", "total_ms", "input_tokens", "output_tokens")}
    failed = []
    controls = 0
    for index, (question, expected, groups) in enumerate(cases, 1):
        counts[expected]["total"] += 1
        # Never run generation on a control even if retrieval wrongly routes it.
        if expected != "reply" and desk.kb.lookup(question)["action"] == "draft":
            failed.append(index)
            continue
        item = desk.reply(question, variant)
        result, audit = item["result"], item["audit"]
        ok = (result["accion"] == expected and not audit["delivered"]
              and audit["external_calls"] == 0)
        if expected == "reply":
            if audit["variant"] == variant:
                for field, values in metrics.items():
                    values.append(audit[field])
            answer = f" {_normal(result['respuesta'] or '')} "
            ok = ok and audit["variant"] == variant and all(
                any(term in answer for term in group) for group in groups
            )
        else:
            quiet = (audit["model"] is None and audit["variant"] is None
                     and audit["inference_ms"] == audit["input_tokens"] == audit["output_tokens"] == 0)
            controls += int(quiet)
            ok = ok and quiet and result["respuesta"] is None
        if ok:
            counts[expected]["passed"] += 1
        else:
            failed.append(index)
    return dict(total=len(cases), passed=len(cases) - len(failed), failed_indices=failed,
                by_action=counts, controls_without_inference=controls,
                inferences=len(metrics["inference_ms"]),
                median={key: median(values) if values else None for key, values in metrics.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compará base y LoRA en preguntas sintéticas reservadas.")
    parser.add_argument("--input", type=Path, required=True, help="JSON con cases, question, action y groups")
    parser.add_argument("--data", type=Path, required=True, help="Carpeta del train.jsonl y valid.jsonl usados")
    parser.add_argument("--variant", choices=("lora", "split"), default="lora",
                        help="Adaptador a comparar con la base")
    args = parser.parse_args(argv)
    try:
        root = ROOT / "runs"
        runs = Path(os.getenv("NEXO_RUNS", root)).expanduser().resolve()
        path, data = args.input.resolve(), args.data.resolve()
        if (root.is_symlink() or root not in path.parents or root not in data.parents
                or not runs.is_relative_to(root) or not path.is_file()):
            raise ValueError
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
        desk = Desk(Path(os.environ["NEXO_DRAFT_REPO"]).expanduser(),
                    os.getenv("NEXO_DRAFT_REF", "origin/master"), runs / "drafts", WEIGHTS,
                    pilot=os.environ.get("NEXO_DRAFT_PILOT_RUN"))
        cases = _cases(path, data, desk.adapter(args.variant))
        report = {v: score(desk, cases, v) for v in ("base", args.variant)}
    except Exception:
        # Library and JSON exceptions can contain private input.
        parser.error("Revisá las rutas en runs/, el adaptador, el corpus y las preguntas reservadas.")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
