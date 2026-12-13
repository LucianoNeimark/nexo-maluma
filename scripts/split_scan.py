"""Encontrá llamadas a OpenAI y Anthropic desde la terminal, sin ejecutar el proyecto."""
import argparse
import asyncio
import hashlib
import json
import re
import secrets
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ScanError(Exception):
    pass


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ScanError("Hay claves repetidas en la telemetría.")
    return obj


def _usage(path, report):
    if not path.is_file():
        raise ScanError("Se requiere un archivo JSON de telemetría.")
    with path.open("rb") as source:
        raw = source.read(2**20 + 1)
    if len(raw) > 2**20:
        raise ScanError("La telemetría supera 1 MiB.")
    data = json.loads(raw, object_pairs_hook=_unique)
    if (not isinstance(data, dict) or data.keys() != {"month", "sha", "sites"}
            or not isinstance(data["month"], str)
            or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", data["month"])
            or not isinstance(data["sites"], list) or not data["sites"]):
        raise ScanError("Se esperan month (AAAA-MM), sha y una lista sites.")
    if data["sha"] != report["sha"]:
        raise ScanError("La telemetría corresponde a otra revisión.")
    available = {row["id"] for row in report["candidates"]}
    for item in data["sites"]:
        if not isinstance(item, dict) or item.get("authorized") is not True:
            raise ScanError("Se requiere telemetría autorizada para cada llamada.")
        site = item.get("call_id")
        if not isinstance(site, str) or site not in available:
            raise ScanError("Hay un call_id desconocido o repetido para esta revisión.")
        available.remove(site)
    return data


async def _post(client, endpoint, payload):
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    if len(body) > 8192:
        raise ScanError("El pedido individual supera 8192 bytes.")
    response = await client.post("/api/product/" + endpoint, content=body)
    if response.status_code == 404:
        raise ScanError("Este checkout no incluye la API de producto.")
    if response.status_code != 200:
        if endpoint == "scan":
            raise ScanError("Revisá la raíz Git, la revisión y los permisos de lectura.")
        raise ScanError("Revisá fuente, cantidades y costos de la telemetría.")
    return response.json()


async def _scan(client, source, paths):
    if not paths:
        return await _post(client, "scan", source)
    if source["kind"] != "local":
        raise ScanError("--file requiere la raíz de un clon Git local.")
    from nexo.pipeline.scan_scope import select_files

    with select_files(Path(source["repo"]), source["ref"], paths) as (root, sha):
        report = await _post(client, "scan", dict(kind="local", repo=str(root), ref="HEAD"))
    # The panel sorts rows by priority after assigning IDs. Find the original
    # ordinal, including when several calls occupy one line. Bind telemetry to
    # the actual commit, not the disposable snapshot used to select the files.
    old = report["sha"]
    lines = Counter((c["path"], c["line"]) for c in report["candidates"])
    ids = {}
    for (path, line), count in lines.items():
        for i in range(count):
            suffix = f":{path}:{line}:{i}".encode()
            key = hashlib.sha256(old.encode() + suffix).hexdigest()[:16]
            ids[key] = hashlib.sha256(sha.encode() + suffix).hexdigest()[:16]
    for candidate in report["candidates"]:
        if candidate["id"] not in ids:
            raise ScanError("No se pudo asociar la llamada a la revisión solicitada.")
        candidate["id"] = ids.pop(candidate["id"])
    report.update(sha=sha, selected=sorted(paths))
    return report


async def analyze(source, usage=None, paths=None):
    # Use the same HTTP contracts as the dashboard, in-process. No listener,
    # weights, deployed server, imports from the scanned tree or active runs.
    from nexo.coordinator import create_app

    origin = "http://127.0.0.1"
    headers = {"Origin": origin, "X-Nexo": "1", "Content-Type": "application/json"}
    with TemporaryDirectory(prefix="nexo-scan-") as scratch:
        admin = create_app(None, [], secrets.token_hex(32), Path(scratch))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin),
                                     base_url=origin, headers=headers, trust_env=False) as client:
            report = await _scan(client, source, paths)
            report["month"] = None
            estimates = {}
            if usage:
                data = _usage(usage, report)
                report["month"] = data["month"]
                for item in data["sites"]:
                    estimate = await _post(client, "estimate", item)
                    # The free-text provenance field is local to the input file.
                    estimate["measured"].pop("source", None)
                    estimates[item["call_id"]] = estimate
    for row in report["candidates"]:
        pilot = (row["task"] == "support_classification" and not row["dynamic"]
                 and row["confidence"] == "high")
        row["action"] = "pilot" if pilot else "review"
        row["estimate"] = estimates.get(row["id"])

    # Within each readiness group, rank only projections with explicit inputs.
    def order(row):
        savings = (row["estimate"]["projection"]["net_savings_usd"]
                   if row["estimate"] else None)
        return row["action"] != "pilot", savings is None, -(savings or 0)

    report["candidates"].sort(key=order)
    return report


def usage_template(report):
    """Do not invent permission, traffic, provider prices or operating costs."""
    return {
        "sha": report["sha"], "month": "AAAA-MM",
        "sites": [dict(call_id=row["id"], authorized=False, source="", calls=None,
                       billed_usd=None, latency_p95_ms=None, errors=None, projected_errors=None,
                       local_share=None, inference_usd=None, operations_usd=None,
                       training_usd=None, amortization_months=None, corrections_usd=None)
                  for row in report["candidates"]],
    }


def render(report):
    rows = report["candidates"]
    pilots = sum(r["action"] == "pilot" for r in rows)
    print(f"NEXO   {report['sha'][:12]}   ·   Archivos analizados {report['files']}")
    print(f"Llamadas en código {len(rows)}   ·   {pilots} para probar   ·   {len(rows) - pilots} para revisar")
    if report["kind"] != "sample":
        print("Solo el commit indicado. Los cambios sin confirmar quedan afuera.")
    if report.get("selected"):
        print("Alcance limitado a los archivos elegidos. Incluí también sus módulos auxiliares.")
    for warning in dict.fromkeys(report["warnings"]):
        if match := re.fullmatch(r"Skipped ([0-9,]+) files? due to read limits or unsupported formats\.", warning):
            warning = f"Archivos omitidos por límites de lectura o de formato · {match[1]}"
        print(f"  Aviso · {warning}")
    if not rows:
        print("Sin coincidencias en los archivos analizados. Revisá también llamadas HTTP directas.")
        return
    for i, row in enumerate(rows, 1):
        pilot = row["action"] == "pilot"
        action = "PROBAR EN SOMBRA" if pilot else "REVISAR"
        model = row["model"] or "modelo por confirmar"
        confidence = {"high": "alta", "medium": "media", "low": "baja"}[row["confidence"]]
        print(f"\n{i:2d}  {action}   {row['path']}:{row['line']}")
        print(f"    {row['evidence'].split(' · ')[0]}   ·   {model}   ·   certeza {confidence}")
        if row["wrappers"]:
            print("    Funciones  " + ", ".join(dict.fromkeys(row["wrappers"])))
        if pilot:
            print("    Validar contra ejemplos reservados de " + row["contract"])
        elif row["dynamic"]:
            print("    Confirmar el modelo y el contrato en ejecución.")
        elif row["task"] == "classification":
            print("    Confirmar las etiquetas y medir calidad por clase.")
        else:
            print("    Verificar el contrato de salida y las acciones antes de ensayar.")
        print(f"    ID  {row['id']}")
        if estimate := row["estimate"]:
            measured, projected = estimate["measured"], estimate["projection"]
            print(f"    {report['month']}   ·   {measured['calls'] or 'N/D'} consultas informadas")
            if measured["billed_usd"] is not None:
                print(f"    Facturación informada   USD {measured['billed_usd']:,.2f}")
            if projected["net_savings_usd"] is not None:
                print(f"    Ahorro neto proyectado   USD {projected['net_savings_usd']:,.2f}/mes")
            if estimate["missing"]:
                print("    Falta medir   " + ", ".join(estimate["missing"]))
    if any(not r["estimate"] for r in rows):
        print("\nSin telemetría de una llamada, su volumen y ahorro quedan sin estimar. Usá --usage.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("repo", nargs="?", help="raíz de un clon Git, por defecto la carpeta actual")
    inputs.add_argument("--sample", action="store_true", help="analizar el ejemplo incluido")
    inputs.add_argument("--github", metavar="ORG/REPO", help="consultar GitHub con gh autenticado")
    parser.add_argument("--ref", default="HEAD", help="commit, rama o etiqueta")
    parser.add_argument("--file", dest="paths", action="append", metavar="RUTA",
                        help="analizar solo este archivo relativo del clon local. Repetible")
    usage = parser.add_mutually_exclusive_group()
    usage.add_argument("--usage", type=Path, help="telemetría mensual autorizada en JSON")
    usage.add_argument("--usage-template", action="store_true", help="plantilla JSON por ID y revisión")
    parser.add_argument("--json", action="store_true", help="emitir datos para automatización")
    args = parser.parse_args(argv)
    try:
        if args.sample:
            if args.ref != "HEAD":
                raise ScanError("El ejemplo incluido no admite --ref.")
            source = {"kind": "sample"}
        elif args.github is not None:
            source = {"kind": "github", "repo": args.github, "ref": args.ref}
        else:
            root = Path(args.repo or ".").expanduser().resolve()
            source = {"kind": "local", "repo": str(root), "ref": args.ref}
        report = asyncio.run(analyze(source, args.usage, args.paths))
        if args.usage_template:
            print(json.dumps(usage_template(report), indent=2))
        elif args.json:
            print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))
        else:
            render(report)
        return 0
    except ScanError as exc:
        print(f"Nexo · {exc}", file=sys.stderr)
    except (OSError, RuntimeError, ValueError, ImportError, RecursionError, httpx.HTTPError):
        print("Nexo · No se pudo analizar. Revisá la instalación y los archivos de entrada.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
