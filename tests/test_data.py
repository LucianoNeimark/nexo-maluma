import json
import re
import unicodedata
from collections import Counter

from nexo.weights import ROOT


def test_balanced_and_no_duplicate_messages_across_partitions():
    seen = set()
    for name, count in [("train", 40), ("eval", 10)]:
        rows = [json.loads(line) for line in (ROOT/"data"/f"{name}.jsonl").read_text().splitlines()]
        assert Counter(r["label"] for r in rows) == dict.fromkeys(
            ("envios", "cuenta", "devoluciones", "pagos"), count)
        for row in rows:
            text = unicodedata.normalize("NFKD", row["text"].lower())
            key = re.sub("[^a-z0-9]", "", text)
            assert key and key not in seen
            seen.add(key)
