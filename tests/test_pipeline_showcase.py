import base64
import hashlib
import json
from copy import deepcopy

import pytest

from scripts import split_showcase as show


def test_offline_replay_contains_the_measured_synthetic_case(tmp_path):
    static = tmp_path / "recorded.html"
    fresh = tmp_path / "fresh.html"
    assert show.main(["--recorded", "--output", str(static)]) == 0
    result = tmp_path / "result.json"
    result.write_text(json.dumps(show.RECORDED), encoding="utf-8")
    assert show.main([str(result), "--output", str(fresh)]) == 0
    assert static.read_bytes() == fresh.read_bytes()
    report = static.read_text(encoding="utf-8")
    assert "Opus" in report and "Qwen3-4B" in report and "TikTok" not in report
    assert "kapso/drafts.py" in report and "client.messages.create" in report
    assert "182 ms" in report and "1,567 s" in report
    assert "default-src 'none'" in report and "https://" not in report and "http://" not in report
    assert report.count("<section") == 3
    code = report.split("<script>")[1].split("</script>")[0]
    assert base64.b64encode(hashlib.sha256(code.encode()).digest()).decode() in report
    with pytest.raises(SystemExit):
        show.main(["--recorded", "--output", str(static)])


def test_replay_cannot_be_relabeled_as_a_live_call():
    data = deepcopy(show.RECORDED)
    data["evidence"]["draft"] = "</script><b>A</b>"
    assert "&lt;/script&gt;&lt;b&gt;A&lt;/b&gt;" in show.render(data)
    data["synthetic"] = False
    with pytest.raises(ValueError):
        show.render(data)
    data["synthetic"] = True
    data["evidence"]["delivered"] = True
    with pytest.raises(ValueError):
        show.render(data)
