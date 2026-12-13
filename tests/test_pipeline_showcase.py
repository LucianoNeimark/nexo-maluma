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


def test_physical_14b_is_a_separate_capacity_trial(tmp_path):
    out = tmp_path / "Kora.html"
    assert show.main(["--recorded", "--three-macs", "--output", str(out)]) == 0
    extended = out.read_text(encoding="utf-8")
    assert "Qwen2.5 14B BF16" not in show.render(show.RECORDED)
    assert extended.count("<section hidden") == 5
    assert extended.count("<section") == extended.split("<nav")[1].split("</nav>")[0].count("<button>")
    assert "Qwen3-4B" in extended and "Qwen2.5 14B BF16" in extended
    assert "24 / 24" in extended and "27,51 GiB" in extended and "4 min 34 s" in extended
    assert "1,567 s" not in show.PHYSICAL and "Opus" not in show.PHYSICAL
    assert "Checkpoint verificado" in show.PHYSICAL and "A · 0–26" in show.PHYSICAL
    assert "7 min 31,7 s" in show.PHYSICAL and "16 tensores LoRA" in show.PHYSICAL
    assert "generación con 14B quedó incompleta" in show.PHYSICAL
    assert "16 / 16" in extended and "Falta probar la inferencia en PEFT" in extended
    assert "01 / 06" in extended and "01 / 03" in show.render(show.RECORDED)
    summary = show._comparison()
    assert "no evalúa respuestas libres ni compara con Opus" in summary
    for key in ("base", "tuned"):
        values = show.EVALUATION
        pct = f"{100 * values[key] / values['tokens']:.1f}".replace(".", ",")
        assert f"{pct} %" in summary and f"{values[key]} / {values['tokens']}" in summary
    assert ("Parcial ·" in summary) == (show.EVALUATION["cases"] < 16)
    assert "pages.length" in show.JS
