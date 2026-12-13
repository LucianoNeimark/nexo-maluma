"""Rebuild the local illustration from the bundled Natural Earth samples."""

import json
import math
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


def build():
    # Slightly narrow high latitudes. The same projection places the three
    # illustrative buttons in distil-map.js. Leave Antarctica out of the crop.
    rows = json.loads((WEB / "earth-dots.json").read_text(encoding="utf-8"))
    paths = []
    for index, count, *columns in rows:
        lat = index * 180 / 138
        if lat < -58:
            continue
        scale = 2.33 * (0.84 + 0.16 * math.cos(math.radians(lat)))
        y = round(228 - lat * 2.67)
        dots = []
        for column in columns:
            lon = (-37 + column * 360 / count + 180) % 360 - 180
            x = round(430 + lon * scale)
            dots.append(f"M{x} {y}h.05")
        if dots:
            paths.append('    <path d="' + "".join(dots) + '"/>')
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 400">
  <title>Mapamundi de las regiones simuladas</title>
  <desc>Made with Natural Earth. Public domain. Data from earth-dots.json, see earth-LICENSE.txt.</desc>
  <g fill="none" stroke="#518387" stroke-linecap="round" stroke-width="2.13">
""" + "\n".join(paths) + """
  </g>
</svg>
"""


if __name__ == "__main__":
    (WEB / "distil-world.svg").write_text(build(), encoding="utf-8")
