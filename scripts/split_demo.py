"""Generá una bandeja ficticia para analizar el código y evaluar la misma consulta."""
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from nexo.drafts.generator import messages
from nexo.drafts.service import Desk
from nexo.drafts.weights import WEIGHTS
from scripts.split_scan import analyze, render

# Fictional creator support inbox. The question illustrates the code path.
# The owner of the private inbox evaluates quality on their own machine.
GUIDE = dict(slug="revision", audience="CREATOR", title="Revisión de videos",
             content="Abrí la sección Contenido de Kora. Elegí el video y tocá Solicitar revisión.")
QUESTION = "¿Cómo solicito la revisión de un video?"
CONCEPTS = ("Contenido", "Solicitar revisión")
CONTROLS = [("Quiero hablar con un asesor", "handoff"), ("Muchas gracias", "no_reply")]
MODEL = "claude-opus-4-1-20250805"

# Stand-alone example of the provider side. The analyzer never imports this file.
PROVIDER = '''"""Borradores de soporte para creadores. Un humano siempre decide si enviar."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anthropic import Anthropic


def propose(client: Anthropic, decision: dict, prompt: list[dict]) -> dict:
    if decision["action"] != "draft" or not decision.get("article"):
        action = "no_reply" if decision["action"] == "no_reply" else "handoff"
        return {"accion": action, "respuesta": None, "retenidoPor": ["staff_review"]}
    answer = client.messages.create(
        model="__MODEL__",
        system=prompt[0]["content"],
        messages=prompt[1:],
        max_tokens=155,
        temperature=0,
    )
    text = answer.content[0].text.strip() if answer.stop_reason == "end_turn" else ""
    if not text or text == "SIN_RESPALDO":
        return {"accion": "handoff", "respuesta": None, "retenidoPor": ["staff_review"]}
    return {"accion": "reply", "respuesta": text, "retenidoPor": ["staff_review"]}
'''


def pretty(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def create_repo(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="",
               GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Demo",
             "-c", "user.email=demo@example.invalid", *args],
            cwd=root, env=env, capture_output=True, check=True, timeout=10,
        ).stdout.decode().strip()

    git("init", "--quiet", "--template=", "--initial-branch=main")
    cases = [dict(question=QUESTION, action="reply", groups=[[term] for term in CONCEPTS])]
    cases.extend(dict(question=q, action=a) for q, a in CONTROLS)
    files = {
        "kapso/knowledge/creator-faq.json": pretty([GUIDE]),
        "kapso/drafts.py": PROVIDER.replace("__MODEL__", MODEL),
        "src/lib/env.ts": ('import { z } from "zod";\nexport const config = z.object({\n'
                           f'  ANTHROPIC_MODEL: z.string().default("{MODEL}"),\n}});\n'),
        "eval.json": pretty({"cases": cases}),
        "README.md": ("# Kora · Soporte a creadores\n\nEjemplo ficticio de la bandeja. "
                      "El modelo en el código ilustra la integración con el proveedor. "
                      "Se evalúa el borrador antes de contactar a una persona.\n\n"
                      f"**Consulta**  {QUESTION}\n\n**Fuente**  {GUIDE['content']}\n\n"
                      "El único destino de un borrador es la cola de revisión humana. "
                      "La demo no necesita credenciales ni llama al proveedor.\n"),
    }
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    git("add", "--", *files)
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Caso ficticio de soporte a creadores")
    return git("rev-parse", "HEAD")


def verify(desk, sha, infer):
    hit = desk.kb.lookup(QUESTION)
    if (desk.kb.sha != sha or desk.kb.model_default != MODEL or hit["action"] != "draft"
            or hit["article"]["slug"] != GUIDE["slug"] or hit["article"]["content"] != GUIDE["content"]):
        raise ValueError("Falló la verificación de la guía o del modelo.")
    prompt = messages(QUESTION, hit["article"])
    report = dict(question=QUESTION, guide=GUIDE, controls=[], draft=None, model=None,
                  input_sha256=hashlib.sha256(pretty(prompt).encode()).hexdigest(),
                  external_calls=0, delivered=False, opus_comparison=None, monthly_volume=None)
    for question, action in CONTROLS:
        if desk.kb.lookup(question)["action"] != action:
            raise ValueError("Un control tomó otra ruta.")
        row = desk.reply(question)
        result, audit = row["result"], row["audit"]
        if (result["accion"] != action or result["respuesta"] is not None or audit["model"]
                or audit["external_calls"] or audit["delivered"]):
            raise ValueError("Falló un control sin inferencia.")
        report["controls"].append(dict(question=question, action=action))
    if infer:
        started = time.perf_counter()
        row = desk.reply(QUESTION)
        result, audit = row["result"], row["audit"]
        if (result["accion"] != "reply" or "staff_review" not in result["retenidoPor"]
                or audit["source"] != sha or audit["slug"] != GUIDE["slug"]
                or audit["external_calls"] or audit["delivered"]):
            raise ValueError("La respuesta no quedó como borrador revisable de la fuente indicada.")
        report.update(draft=result["respuesta"], model=audit["model"], inference_ms=audit["inference_ms"],
                      cold_ms=round(1000*(time.perf_counter()-started)),
                      concepts={t: t.casefold() in result["respuesta"].casefold() for t in CONCEPTS})
    return report


def run(output, infer=False):
    repo = output / "repo"
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    sha = create_repo(repo)
    started = time.perf_counter()
    scan = asyncio.run(analyze(dict(kind="local", repo=str(repo.resolve()), ref=sha)))
    elapsed = round(1000 * (time.perf_counter() - started))
    if scan["sha"] != sha or scan["warnings"] or len(scan["candidates"]) != 1:
        raise ValueError("Revisión incompleta o cantidad inesperada de llamadas.")
    site = scan["candidates"][0]
    if (site["model"] != MODEL or site["provider"] != "anthropic" or site["action"] != "review"
            or site["path"] != "kapso/drafts.py"):
        raise ValueError("La llamada de la bandeja no coincide con la encontrada.")
    with tempfile.TemporaryDirectory() as temp:
        desk = Desk(repo, sha, Path(temp), WEIGHTS)
        evidence = verify(desk, sha, infer)
    report = dict(synthetic=True, scan=scan, scan_ms=elapsed, evidence=evidence)
    (output / "result.json").write_text(pretty(report), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directorio nuevo fuera del código")
    parser.add_argument("--infer", action="store_true", help="generar también con Qwen3 4B local en MLX")
    args = parser.parse_args(argv)
    try:
        report = run(args.output, args.infer)
    except FileExistsError:
        parser.error("El directorio ya existe. Elegí otro para conservar el ensayo anterior.")
    render(report["scan"])
    e = report["evidence"]
    print(f"\nKora  ·  Borradores para creadores  ·  Ejemplo sintético  ·  Escaneo {report['scan_ms']} ms")
    print("Consulta   ", e["question"])
    print("Guía       ", e["guide"]["content"])
    if e["draft"]:
        print("Borrador   ", e["draft"])
        print("Motor      ", e["model"], " · ", e["inference_ms"], "ms de inferencia")
        print("Conceptos  ", sum(e["concepts"].values()), "/", len(e["concepts"]))
    for row in e["controls"]:
        print(f"{row['action']:11s} {row['question']}")
    print("Solo revisión humana. Sin llamadas externas, envíos ni comparación con Opus.")
    return int(bool(e.get("concepts")) and not all(e["concepts"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
