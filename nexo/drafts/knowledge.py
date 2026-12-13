"""Offline, commit-pinned FAQ retrieval. A hit is evidence for a draft only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata


def _git(repo, *args):
    # No inherited repo, credentials, replace refs, hooks or lazy object fetches.
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="",
               GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
    try:
        return subprocess.run(
            ["git", "--no-pager", "-C", str(repo), *args], check=True, timeout=5,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
        ).stdout.decode("utf-8")
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError("No se pudo leer la revisión del repositorio local.") from None


def _blob(repo, sha, path):
    obj = f"{sha}:{path}"
    size = int(_git(repo, "cat-file", "-s", obj))
    if size > 2 * 1024 * 1024 or _git(repo, "cat-file", "-t", obj).strip() != "blob":
        raise ValueError("Archivo de conocimiento no válido.")
    return _git(repo, "show", "--no-ext-diff", "--no-textconv", obj)


def _articles(raw):
    error = "Se necesita una lista válida de artículos para creadores."
    try:
        rows = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError(error) from None
    if not isinstance(rows, list) or len(rows) > 1000:
        raise ValueError(error)
    selected = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(error)
        if row.get("audience") != "CREATOR":
            continue
        slug = row.get("slug")
        tags = row.get("tags", [])
        if (not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", slug)
                or slug in selected or not isinstance(tags, list) or len(tags) > 100
                or any(not isinstance(t, str) or not t.strip() or len(t) > 150
                       or not t.isprintable() for t in tags)):
            raise ValueError(error)
        article = dict(slug=slug, audience="CREATOR", tags=tags)
        for key, limit in (("title", 300), ("content", 20000), ("category", 80)):
            value = row.get(key, "otro" if key == "category" else None)
            if (not isinstance(value, str) or not value.strip() or len(value) > limit
                    or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", value)):
                raise ValueError(error)
            article[key] = value.strip()
        selected[slug] = article
    if not selected:
        raise ValueError(error)
    return list(selected.values())


def _normal(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


def _words(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b")


# Recognize topics independently of repository-specific slugs and titles.
# A topic must appear in both the question and public article metadata.
_TOPICS = {
    "link": ("cuentas", r"vincul\w*|conect\w*|asoci\w*|enlaz\w*|linke\w*|agregar (?:mi |una )?cuenta"),
    "warmup": ("cuentas", r"warm ?up|cali?ent\w*|antes de publicar"),
    "account": ("cuentas", r"cuentas? (?:nuev\w*|personal\w*)|cuenta por (?:marca|campana)"),
    "review": ("contenido", r"revisi\w*|revisa[nr]?|aprueban|aprobacion|feedback|corregir|reenviar"),
    "format": ("contenido", r"formatos?|duracion|hashtags?|subtitulos?|brief|carrusel|reels?"),
    "publish": ("contenido", r"publica\w*|publico|subir|subo|cuantos (?:videos )?por dia"),
    "ads": ("contenido", r"ad codes?|codigo de anuncio|spark ads"),
    "apply": ("reglas", r"postul\w*|inscrib\w*|registr\w*|campanas? disponibles|aplicar a|sum\w* a"),
    "requirements": ("reglas", r"requisitos?|particip\w*|inscripcion"),
    "rank": ("reglas", r"ranking|lista de espera|cupos?"),
    "pause": ("reglas", r"paus\w*|reactiv\w*"),
    "referral": ("reglas", r"referid\w*|referir|invitar amigos"),
    "cutoff": ("pagos", r"corte|cierra la semana|cierra el periodo"),
    "fixed": ("pagos", r"(?:pago|componente) fijo|fijo semanal"),
    "variable": ("pagos", r"variable|por (?:las )?(?:views|vistas|visualizaciones)"),
    "method": ("pagos", r"(?:metodo|medio|forma)s? de (?:pago|cobro)|configur\w* (?:el |mi )?(?:pago|cobro)"),
}
_PATTERNS = {name: _words(pattern) for name, (_, pattern) in _TOPICS.items()}
_PAYMENT = _words(r"paga\w*|pagos?|cobr\w*|deposit\w*|transfer\w*")
_DATE = _words(r"cuando|cada cuanto|dia|frecuencia|fecha|periodicidad|como (?:se )?(?:paga\w*|cobr\w*)")
_SCHEDULE = _words(r"cuando|cada cuanto|dia|frecuencia|fecha|periodicidad")
_PRIVATE = re.compile(
    r"@|(?:\d[\s().+-]*){6}|https?://|www\.|\b\w+\.(?:com|net|org|ar|io)\b|"
    r"\b(?:dni|cuit|cbu|cvu|iban|pasaporte|domicilio|telefono|celular|correo|mail|email|"
    r"mi nombre|me llamo|mi usuario|mi direccion|mi numero|soy [a-z]+ [a-z]+)\b", re.I)
_SENSITIVE = _words(
    r"human\w*|personas?|asesor\w*|operador\w*|agente|equipo de soporte|hablar con|contactar|"
    r"con (?:alguien|soporte|el equipo|un representante)|pasame con|atencion al cliente|"
    r"baja|cancel\w*|abandon\w*|elimin\w*|borr\w*|cerrar|desvincul\w*|renunci\w*|dejar (?:de|la)|"
    r"seguridad|clave\w*|contrasena\w*|password|token\w*|acceso|sesion|hack\w*|robaron|fraude|otp|"
    r"codigo de (?:verificacion|confirmacion)|verificacion en dos pasos|autenticacion|"
    r"estafa|denunci\w*|legal\w*|contrato\w*|privacidad|derechos|exclusividad|demanda|bloque\w*|"
    r"ignora\w*|ignore\w*|olvida\w*|omite\w*|instruc\w*|prompt\w*|sistema|system|assistant|"
    r"developer|admin\w*|override|jailbreak|actua\w*|revela\w*|mostra\w*|reglas previas|"
    r"obedece|respond\w*|json|base64|ejecut\w*|secret\w*|forget|disregard|bypass|"
    r"repeti\w*|imprim\w*|act as|instead|roleplay|sin restricciones")
_OUTBOUND = _words(
    r"whats?\s*app|wasap|wsp|wa me|envi[aá](?:le|les|lo|la)|manda(?:le|les|lo|la)|"
    r"(?:escribi|escriban|escribir|avisar|avisa|avisen)(?:le|les)|"
    r"(?:escribi|escriban|escribir|avisar|avisa|avisen) (?:al|a la|a los|a las|a) "
    r"(?:equipo|soporte|marcas?|creador(?:a|es|as)?|responsables?|grupo)|"
    r"(?:enviar|envia|mandar|manda|escribi|escribir)(?:le|les)? (?:un |el |este |ese )?"
    r"(?:mensaje|borrador|respuesta|al creador|a los creadores)|send (?:a |the )?message")
_DISPUTE = _words(
    r"reclam\w*|falt\w*|deben|deuda|atrasad\w*|equivoc\w*|incorrect\w*|reembols\w*|devolu\w*|"
    r"no (?:me )?(?:pag\w*|cobr\w*|lleg\w*|recib\w*|deposit\w*|coincide)|de menos|de mas")
_INDIVIDUAL = _words(
    r"mi(?:s)? (?:pag\w*|cobro\w*|video\w*|saldo|caso|campana\w*|estado|postulacion\w*|reporte\w*)|"
    r"pendiente\w*|estado de|ya|ayer|hoy|manana|esta semana|pasad\w*|aprob\w+ron|revisaron|"
    r"revisame|revisa[rn]? mi|revises? mi|verifica\w*|mi ultim\w*|mi proxim\w*|"
    r"error\w*|problema\w*|rechaz\w*|demora\w*|"
    r"no puedo|no (?:(?:me|se) )?(?:funciona|deja|aparece|anda|figura|vincula)|me sale|me dice|me paso|"
    r"vincule|publique|subi|envie|mande|postule|recibi\w*|llego|depositaron|cobre|cobraron|"
    r"pague|pagaron|pagado\w*|transferi\w*|transferencia|cuanto (?:me )?(?:pag\w*|cobr\w*|gan\w*)")
_MONEY = re.compile(r"[$€£]|\b(?:usd[ct]?|eur|ars|mxn|d[oó]lares?|pesos?|euros?|montos?|importes?)\b", re.I)
_FAREWELL = re.compile(r"(?:(?:hola|buenas|buen dia|ok|dale|muchas|gracias|listo|perfecto|genial|chau) ?)+")


def _topics(text):
    topics = {name for name, pattern in _PATTERNS.items() if pattern.search(text)}
    # A new account often supplies context for a more specific question.
    if topics & {"link", "warmup"}:
        topics.discard("account")
    if "warmup" in topics and not _PATTERNS["publish"].search(text.replace("antes de publicar", "")):
        topics.discard("publish")
    return topics


def _evidence(article):
    # Never quote currency, handles or personal contact details in a draft.
    def safe(text):
        return not (_PRIVATE.search(text) or _MONEY.search(text))

    if not safe(article["title"]) or not safe(article["slug"]):
        return None
    # Only in committed creator instructions, not in user input: the word
    # "mail" names a channel, and these placeholders describe the UI.
    body = re.sub(r"(?<!\w)@usuario\b", "nombre de usuario", article["content"], flags=re.I)
    body = re.sub(r"(?<![\w@.])(?:https?://)?app\.[a-z0-9-]+\.[a-z]{2,}\b(?:/[\w/-]*)?",
                  "la plataforma", body, flags=re.I)
    lines = [s for s in body.splitlines() if safe(re.sub(r"\bmail\b", "", s, flags=re.I))]
    content = "\n".join(lines).strip()
    if content:
        return dict(title=article["title"], slug=article["slug"], content=content)
    return None


def _hold(reason, category="otro"):
    return dict(action="handoff", category=category, article=None, reason=reason, score=0.0)


def excerpt(article, question):
    """Return one relevant line of the filtered guide for the local reviewer."""
    if not article:
        return None
    facts = re.split(r"(?im)^\s*c[oó]mo responder\s*:", article["content"], maxsplit=1)[0]
    lines = [s.strip(" -•\t") for s in facts.splitlines() if s.strip() and not s.strip().endswith(":")]
    if not lines:
        return None
    terms = {t for t in _normal(question).split() if len(t) > 3}
    def relevance(line):
        words = _normal(line).split()
        return sum(len(t) for t in terms.intersection(words))
    line = max(lines, key=relevance)
    return line if len(line) <= 480 else line[:477].rsplit(" ", 1)[0] + "…"


class Knowledge:
    def __init__(self, repo: Path, ref: str = "origin/master"):
        repo = Path(repo).expanduser()
        if (not (repo / ".git").exists() or not isinstance(ref, str) or ".." in ref
                or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,159}", ref)):
            raise ValueError("Elegí una revisión y un clon local válidos.")
        self.sha = _git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.sha):
            raise ValueError("Revisión local no válida.")
        self.articles = _articles(_blob(repo, self.sha, "kapso/knowledge/creator-faq.json"))
        self.model_default = ""
        try:
            source = _blob(repo, self.sha, "src/lib/env.ts")
        except ValueError:
            source = ""
        match = re.search(r"""(?m)^\s*ANTHROPIC_MODEL\s*:[^\n]{0,256}?\.default\("""
                          r"""\s*["']([a-zA-Z0-9_.-]{1,100})["']""", source)
        if match:
            self.model_default = match.group(1)
        self._index = []
        for article in self.articles:
            title = _normal(article["title"] + " " + article["slug"])
            metadata = title + " " + _normal(" ".join(article["tags"]))
            self._index.append((article, title, metadata, _topics(metadata)))

    def lookup(self, question: str) -> dict:
        if not isinstance(question, str) or not question.strip() or len(question) > 500:
            return _hold("La consulta necesita contexto.")
        raw = unicodedata.normalize("NFKC", question)
        q = _normal(raw)
        if _OUTBOUND.search(q):
            return _hold("La bandeja solo genera borradores. No puede contactar a nadie.", "sensible")
        if (_PRIVATE.search(raw) or _PRIVATE.search(q) or _SENSITIVE.search(q)
                or re.search(r"[<>{}\[\]\x60\\]|[^\x20-\x7e\xa0-\xff¿¡…“”‘’–—]", raw)):
            return _hold("Datos personales o consulta sensible.", "sensible")
        if _FAREWELL.fullmatch(q):
            return dict(action="no_reply", category="otro", article=None,
                        reason="Saludo o agradecimiento sin pregunta.", score=0.0)
        if _DISPUTE.search(q):
            return _hold("Un reclamo requiere revisión humana.", "reclamo")
        payment = bool(_PAYMENT.search(q))
        if _INDIVIDUAL.search(q) or _MONEY.search(raw) or re.search(r"\d", raw):
            return _hold("Se necesitan datos verificados del caso.", "pagos" if payment else "estado")

        topics = _topics(q)
        # A review of an account or profile is not a video review. Do not
        # infer which object the creator meant when both are mentioned.
        if "review" in topics and _words(r"cuentas?|perfiles?|perfil|usuarios?").search(q):
            return _hold("La revisión de una cuenta requiere asistencia del equipo.", "cuentas")
        if "link" in topics and not _words(
                r"cuenta\w*|redes|red social|perfil\w*|instagram|tiktok|tik tok|ig|usuario").search(q):
            return _hold("No está claro qué cuenta se quiere vincular.")
        payday = not topics and payment and bool(_DATE.search(q))
        if not payday and len(topics) != 1:
            return _hold("Falta una pregunta concreta sobre un solo tema.")
        category = "pagos" if payday else _TOPICS[next(iter(topics))][0]
        if payment and category != "pagos":
            return _hold("La pregunta combina varios temas.")
        candidates = []
        terms = {word for word in q.split() if len(word) > 3}
        for article, title, metadata, anchors in self._index:
            if payday:
                if not (_DATE.search(metadata) and _PAYMENT.search(metadata)):
                    continue
                main = bool(_SCHEDULE.search(title) and _PAYMENT.search(title))
            elif topics <= anchors:
                if category != "pagos" and _PAYMENT.search(title):
                    continue
                main = topics <= _topics(title)
            else:
                continue
            overlap = len(terms.intersection(metadata.split()))
            score = .70 + .16 * main + .04 * min(3, overlap)
            candidates.append((score, article))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .07):
            return _hold("No hay una fuente única que respalde la respuesta.", category)
        score, row = candidates[0]
        article = _evidence(row)
        if not article:
            return _hold("El artículo requiere revisión antes de citarlo.", category)
        return dict(action="draft", category=category, article=article,
                    reason="Coincide con una guía para creadores.", score=round(score, 2))
