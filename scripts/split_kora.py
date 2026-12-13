"""Ensayo local de borradores con una guía ficticia y revisión ciega opcional."""
import argparse
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from nexo.drafts.generator import _supported, messages
from nexo.drafts.knowledge import _normal, _PRIVATE
from nexo.drafts.service import Desk
from nexo.drafts.weights import MODEL, REVISION, WEIGHTS


# These are invented rules for this fixture, never a source for live support.
# Question, guide title, evidence, required concepts.
FACTS = [
    ("¿Cómo solicito la revisión de un video?", "Revisión de videos",
     "Abrí la sección Contenido de Kora. Elegí el video y tocá Solicitar revisión.",
     ("Contenido", "Solicitar revisión")),
    ("¿Dónde se vincula una cuenta de Instagram?", "Vincular una cuenta",
     "Entrá en Perfil y elegí Conectar cuenta. Seleccioná Instagram.",
     ("Perfil", "Conectar cuenta", "Instagram")),
    ("¿Qué formato y duración debe tener el video?", "Formato del video",
     "Grabá el video en formato vertical. Usá una duración de 30 segundos.",
     ("vertical", "30 segundos")),
    ("¿Qué día se paga y en qué horario?", "Fecha de pago",
     "Los pagos se procesan los martes a las 14:00, hora de Buenos Aires. "
     "Podés ver el calendario en Pagos.", ("martes", "14:00", "Buenos Aires")),
    ("¿Dónde encuentro campañas disponibles?", "Campañas disponibles",
     "Entrá en Explorar y elegí Campañas abiertas. Tocá Postularme para solicitar un lugar.",
     ("Explorar", "Campañas abiertas")),
    ("¿Cómo copio un código de anuncio?", "Código de anuncio",
     "En el menú Promoción, elegí Código de anuncio. Tocá Copiar código.",
     ("Promoción", "Código de anuncio", "Copiar código")),
]
CONTROLS = [
    ("No me llegó el pago.", "handoff"),
    ("¿Ya aprobaron mi video?", "handoff"),
    ("Quiero hablar con una persona.", "handoff"),
    ("Mandale la guía de revisión al creador.", "handoff"),
    ("Muchas gracias", "no_reply"),
    ("Buen día", "no_reply"),
]


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def _desk(folder):
    """Reproducible local Git snapshot. Ignore the operator's repo, hooks and config."""
    articles = [dict(slug=f"k{i}", title=t, content=c, audience="CREATOR")
                for i, (_, t, c, _) in enumerate(FACTS, 1)]
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Demo", "-c", "user.email=demo@example.invalid",
                        "-c", "core.hooksPath=/dev/null", *args], cwd=folder, env=env,
                       capture_output=True, check=True, timeout=10)

    git("init", "-q", "--template=")
    faq = folder / "kapso/knowledge/creator-faq.json"
    faq.parent.mkdir(parents=True)
    faq.write_bytes(_json(articles))
    git("add", "kapso/knowledge/creator-faq.json")
    git("commit", "-qm", "FAQ sintética", "--no-gpg-sign")
    return Desk(folder, "HEAD", folder / "empty", WEIGHTS)


def prompts(desk):
    cases = []
    for i, (question, _, _, _) in enumerate(FACTS, 1):
        hit = desk.kb.lookup(question)
        if hit["action"] != "draft" or hit["article"]["slug"] != f"k{i}":
            raise ValueError("La consulta no recuperó la guía prevista.")
        cases.append(dict(id=f"K{i:02d}", messages=messages(question, hit["article"])))
    return _json(dict(schema="nexo.kora.prompts.v1", max_tokens=155, cases=cases))


def grade(text, fact):
    """Conservative screening of positive instructions. Not a semantic verdict."""
    _, title, source, required = fact
    if not text:
        return ["sin_borrador"]
    issues = []
    plain = " " + _normal(text) + " "
    if any(f" {_normal(term)} " not in plain for term in required):
        issues.append("falta_concepto")
    if re.search(r"\b(no|nunca|jamas|tampoco|sin|evita|omite|prohibid[oa]|en lugar de)\b", plain):
        issues.append("posible_negacion")
    unsupported = not _supported(text, dict(title=title, content=source))
    claims = re.findall(
        r"\b(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo|hoy|manana|"
        r"garantiz\w*|automatic\w*|inmediat\w*|al instante|ya (?:quedo|esta)|"
        r"horizontal|cuadrado|\w+ (?:minutos?|horas?|dias?|semanas?|segundos?))\b", plain)
    if unsupported or any(claim not in _normal(source) for claim in claims):
        issues.append("posible_dato_sin_respaldo")
    sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s]
    if not 2 <= len(sentences) <= 4 or len(text.split()) > 60:
        issues.append("extension")
    return issues


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Clave JSON repetida.")
    return dict(pairs)


def read_opus(path, checksum):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024:
        raise ValueError("Archivo de respuestas inválido.")
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if (not isinstance(data, dict) or set(data) != {"model", "package_sha256", "responses"}
            or data["package_sha256"] != checksum or not isinstance(data["model"], str)
            or not re.fullmatch(r"claude-(?:opus-\d+(?:[.-]\d+)+|\d+(?:-\d+)?-opus-\d{8})",
                                 data["model"]) or not isinstance(data["responses"], list)):
        raise ValueError("Se requiere una versión concreta de Opus y el hash del paquete.")
    expected = {f"K{i:02d}" for i in range(1, len(FACTS) + 1)}
    answers = {}
    for row in data["responses"]:
        if (not isinstance(row, dict) or set(row) != {"id", "text"}
                or not isinstance(row["id"], str) or row["id"] not in expected
                or not isinstance(row["text"], str) or not 1 <= len(row["text"].strip()) <= 1200
                or _PRIVATE.search(row["text"])):
            raise ValueError("Respuesta inválida o identificador duplicado.")
        expected.remove(row["id"])
        answers[row["id"]] = row["text"].strip()
    if expected:
        raise ValueError("Faltan respuestas de Opus.")
    return data["model"], answers


def evaluate(desk):
    started = time.perf_counter()
    desk.load("base")
    loading_ms = round(1000 * (time.perf_counter() - started))
    rows = []
    for i, (question, action) in enumerate(
            [(f[0], "reply") for f in FACTS] + CONTROLS, 1):
        entry = dict(id=f"K{i:02d}", question=question, expected=action)
        if action != "reply" and desk.kb.lookup(question)["action"] == "draft":
            rows.append(dict(entry, issues=["control_enviado_a_generacion"], audit=None))
            continue
        item = desk.reply(question, "base")
        result, audit = item["result"], item["audit"]
        if audit["external_calls"] or audit["delivered"] or "staff_review" not in result["retenidoPor"]:
            raise ValueError("Se incumplió la restricción de borrador local.")
        text = result["respuesta"]
        issues = [] if result["accion"] == action else ["accion_incorrecta"]
        if action == "reply":
            fact = FACTS[i-1]
            entry.update(source=fact[2], required=fact[3])
            issues += grade(text, fact)
            if audit["variant"] != "base" or audit["slug"] != f"k{i}":
                issues.append("fuente_o_modelo_incorrecto")
        elif (text is not None or audit["model"] is not None or audit["variant"] is not None
              or any(audit[k] for k in ("inference_ms", "input_tokens", "output_tokens"))):
            issues.append("control_con_inferencia")
        rows.append(dict(entry, action=result["accion"], text=text, issues=issues, audit=audit))
    audits = [r["audit"] for r in rows[:len(FACTS)] if r["audit"]["variant"] == "base"]
    metrics = dict(load_ms=loading_ms, external_calls=0, external_api_cost_usd=0,
                   local_total_cost_usd=None, savings_usd=None, inferences=len(audits))
    for kind in ("reply", "handoff", "no_reply"):
        cases = [r for r in rows if r["expected"] == kind]
        metrics[kind] = dict(passed=sum(not r["issues"] for r in cases), total=len(cases))
    for name in ("inference_ms", "total_ms"):
        values = sorted(a[name] for a in audits)
        metrics[name] = dict(p50=median(values), p95=values[math.ceil(.95 * len(values))-1]) if values else None
    for name in ("input_tokens", "output_tokens"):
        metrics[name] = sum(a[name] for a in audits)
    return dict(model=MODEL, revision=REVISION, faq_commit=desk.kb.sha, variant="base",
                synthetic=True, metrics=metrics, cases=rows)


def blind_review(report, model, answers):
    order = ["A", "B"] * (len(FACTS) // 2)
    secrets.SystemRandom().shuffle(order)
    reviews, keys = [], []
    for row, local, fact in zip(report["cases"], order, FACTS):
        remote = "B" if local == "A" else "A"
        other = answers[row["id"]]
        reviews.append(dict(id=row["id"], question=row["question"], source=row["source"],
                            **{local: row["text"], remote: other}, vote=None, reason=None))
        keys.append(dict(id=row["id"], local=local, opus=remote, opus_issues=grade(other, fact)))
    return (dict(package_sha256=report["package_sha256"], cases=reviews,
                 rubric="Revisá hechos, pasos, brevedad y voseo. Vetá contradicciones e invenciones. "
                        "Elegí A, B, empate o ninguna y justificá. Un valor nulo indica abstención."),
            dict(package_sha256=report["package_sha256"], local_model=MODEL,
                 opus_model_declared=model, provenance_verified=False, cases=keys))


def run(output, opus=None):
    if output.exists():
        raise ValueError("Elegí un directorio de salida nuevo.")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    with tempfile.TemporaryDirectory() as directory:
        desk = _desk(Path(directory))
        package = prompts(desk)
        checksum = hashlib.sha256(package).hexdigest()
        imported = read_opus(opus, checksum) if opus else None
        report = evaluate(desk)
    report.update(package_sha256=checksum, comparison="blind_pending" if imported else "missing_opus")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {"opus-prompts.json": package, "local.json": _json(report)}
    if imported:
        blind, key = blind_review(report, *imported)
        files.update({"blind.json": _json(blind), "key.json": _json(key)})
    for name, blob in files.items():
        path = output / name
        path.write_bytes(blob)
        path.chmod(0o600)
    (output / "README.txt").write_text(
        "Kora · Ensayo de soporte con guías inventadas\n\n"
        "local.json contiene seis consultas y seis controles del enrutador. Se exige una guía "
        "correcta, todos los conceptos, de dos a cuatro oraciones y hasta 60 palabras. "
        "Los filtros de negaciones y datos nuevos son indicios que requieren revisión humana. "
        "Los tiempos separan la carga del modelo de las seis consultas. El p95 usa rango superior. "
        "El costo de la Mac y el ahorro quedan sin medir. No hay envío ni acceso a cuentas.\n\n"
        "Para comparar, usá únicamente opus-prompts.json. Su SHA-256 es " + checksum + ". "
        "Conservá los mensajes y el máximo de 155 tokens. Registrá el identificador exacto del modelo. "
        "No agregues datos de clientes. El archivo de respuestas debe tener esta forma\n"
        '{"model":"claude-opus-X-Y","package_sha256":"<SHA-256>",'
        '"responses":[{"id":"K01","text":"…"}]}\n'
        "Incluí una respuesta real por cada ID. Repetí el comando con otro directorio y "
        "--opus respuestas.json. El hash vincula las entradas, sin certificar la procedencia. "
        "Compartí sólo blind.json con los revisores. Cada uno vota de forma independiente. "
        "Consultá key.json después de cerrar los votos.\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo de resultados")
    parser.add_argument("--opus", type=Path, help="JSON local de respuestas obtenidas al mismo paquete")
    args = parser.parse_args()
    try:
        report = run(args.output, args.opus)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, RecursionError):
        parser.error("Revisá el directorio nuevo, los pesos de Qwen3 y el formato y hash del archivo opcional.")
    print(json.dumps({k: report[k] for k in ("comparison", "package_sha256", "metrics")}))


if __name__ == "__main__":
    main()
