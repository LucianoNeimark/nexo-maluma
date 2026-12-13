"""Decode the optional coarse area from a consenting worker."""
import re

_AREA = re.compile(r"(-?[0-9]{1,2}\.[0-9]),(-?[0-9]{1,3}\.[0-9])")


def device_area(value: str | None) -> dict | None:
    """Reject finer precision at the protocol boundary. Bad hints never block a poll."""
    match = _AREA.fullmatch(value) if isinstance(value, str) else None
    if not match:
        return None
    lat, lon = map(float, match.groups())
    if abs(lat) > 90 or abs(lon) > 180:
        return None
    return dict(name="Device area", country="", lat=lat, lon=lon, source="device")
