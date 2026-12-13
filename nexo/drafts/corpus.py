"""Join locally reviewed synthetic examples to a fixed FAQ revision."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from .generator import messages
from .knowledge import Knowledge, _evidence, _normal, _PRIVATE
from .weights import ROOT, REVISION, digest


def prepare(kb, curated, output):
    if output.exists() or curated["sha"] != kb.sha:
        raise ValueError("Se requiere un destino nuevo y la revisión exacta de los ejemplos.")
    articles = {a["slug"]: a for a in kb.articles}
    seen = set()
    info = {"source": kb.sha, "revision": REVISION}
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for split in ("train", "valid"):
            rows = curated[split]
            if not isinstance(rows, list) or not rows:
                raise ValueError("Falta una partición de ejemplos.")
            with (folder / (split + ".jsonl")).open("x", encoding="utf-8") as out:
                for slug, question, answer in rows:
                    key = _normal(question)
                    if (not key or key in seen or not answer.strip() or len(answer) > 1200
                            or _PRIVATE.search(question) or _PRIVATE.search(answer)):
                        raise ValueError("Pregunta duplicada o ejemplo no apto para el ajuste.")
                    seen.add(key)
                    article = _evidence(articles[slug])
                    if not article:
                        raise ValueError("El artículo seleccionado no se puede usar.")
                    dialogue = messages(question, article) + [{"role": "assistant", "content": answer}]
                    print(json.dumps(dict(messages=dialogue), ensure_ascii=False), file=out)
            info[split] = len(rows)
            info[split + "_sha256"] = digest(folder / (split + ".jsonl"))
        (folder / "source.json").write_text(json.dumps(info))
        folder.rename(output)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if any(ROOT / "runs" not in p.resolve().parents for p in [args.input, args.output]):
            raise ValueError
        kb = Knowledge(Path(os.environ["NEXO_DRAFT_REPO"]), os.getenv("NEXO_DRAFT_REF", "origin/master"))
        data = json.loads(args.input.read_text())
        info = prepare(kb, data, args.output)
    except (KeyError, OSError, TypeError, ValueError, AttributeError):
        parser.error("Revisá el origen, los ejemplos y el destino bajo runs/.")
    print("Ejemplos preparados", info["train"], "· validación", info["valid"])


if __name__ == "__main__":
    main()
