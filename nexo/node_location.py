"""Map IANA time zones to their reference cities, never to a device's exact position."""
import os
import re
from functools import cache
from pathlib import Path

_ROOTS = tuple(map(Path, (
    "/usr/share/zoneinfo", "/var/db/timezone/zoneinfo", "/usr/share/zoneinfo.default",
    "/usr/share/lib/zoneinfo", "/usr/lib/zoneinfo", "/etc/zoneinfo",
)))
_LOCALTIME = Path("/etc/localtime")
_TIMEZONE = Path("/etc/timezone")
_COORDS = re.compile(r"([+-]\d{4}(?:\d{2})?)([+-]\d{5}(?:\d{2})?)")


def _degrees(value: str, width: int) -> float:
    degrees, minutes = int(value[1:width + 1]), int(value[width + 1:width + 3])
    seconds = int(value[width + 3:] or 0)
    if minutes >= 60 or seconds >= 60:
        raise ValueError
    sign = -1 if value[0] == "-" else 1
    return round(sign * (degrees + minutes / 60 + seconds / 3600), 2)


@cache
def _zones() -> dict[str, tuple[str, str, float, float]]:
    # Only fixed system files are read. The worker's zone is always a lookup key.
    zones = {}
    for root in _ROOTS:
        try:
            rows = (root / "zone.tab").read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for row in rows:
            fields = row.split()
            if len(fields) < 3 or not re.fullmatch("[A-Z]{2}", fields[0]):
                continue
            country, coords, zone = fields[:3]
            match = _COORDS.fullmatch(coords)
            if not match:
                continue
            try:
                lat, lon = _degrees(match[1], 2), _degrees(match[2], 3)
            except ValueError:
                continue
            if abs(lat) <= 90 and abs(lon) <= 180:
                zones[zone] = (zone, country, lat, lon)
        if not zones:
            continue
        # Some macOS installations ship zone.tab without the compressed link list.
        aliases = {"America/Buenos_Aires": "America/Argentina/Buenos_Aires"}
        try:
            with (root / "tzdata.zi").open(encoding="utf-8") as links:
                for line in links:
                    if line.startswith(("L ", "Link ", "Link\t")):
                        fields = line.split()
                        if len(fields) >= 3:
                            aliases[fields[2]] = fields[1]
        except (OSError, UnicodeError):
            pass
        for alias, target in aliases.items():
            if target in zones:
                zones.setdefault(alias, zones[target])
        break
    return zones


def _lookup(zone: str | None) -> tuple[str, str, float, float] | None:
    # Ignore abbreviations like EST even if tzdata links them to a city.
    if not isinstance(zone, str) or len(zone) > 128 or "/" not in zone or zone.startswith("Etc/"):
        return None
    return _zones().get(zone)


def zone_location(zone: str | None) -> dict | None:
    """Return a fresh reference location, or None for unknown or generic zones."""
    row = _lookup(zone)
    if not row:
        return None
    key, country, lat, lon = row
    return dict(name=key.rsplit("/", 1)[-1].replace("_", " "), country=country,
                lat=lat, lon=lon, source="timezone")


def detect_zone() -> str | None:
    """Respect an explicit TZ, including a choice of UTC, before system defaults."""
    value = os.environ.get("TZ")
    if value is None:
        try:
            value = os.readlink(_LOCALTIME)
        except OSError:
            try:
                value = _TIMEZONE.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                return None
    value = value.removeprefix(":")
    for root in _ROOTS:
        prefix = f"{root}/"
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    else:
        # Linux may use a relative symlink, macOS a versioned zoneinfo directory.
        if "TZ" not in os.environ:
            value = value.rpartition("/zoneinfo/")[-1]
    row = _lookup(value.removeprefix("posix/").removeprefix("right/"))
    return row[0] if row else None
