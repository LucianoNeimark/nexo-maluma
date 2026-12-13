import asyncio

import numpy as np
import pytest

from scripts import split_parity as parity


def trace():
    return {name: np.array([0., 1., -1.], np.float32) for name in parity.ATOL}


@pytest.mark.parametrize("name", list(parity.ATOL))
def test_strict_elementwise_comparison(name):
    expected = trace()
    candidate = trace()
    candidate[name][1] += parity.EPS
    assert parity.compare(expected, candidate)[name] == {
        "max_abs": parity.EPS, "max_rel": parity.EPS,
    }
    candidate[name][0] = parity.ATOL[name] * 2
    with pytest.raises(ValueError, match=name):
        parity.compare(expected, candidate)
    for value in (np.nan, np.inf, -np.inf):
        candidate[name][0] = value
        with pytest.raises(ValueError, match=name):
            parity.compare(expected, candidate)
        with pytest.raises(ValueError, match=name):
            parity.compare(candidate, expected)


def test_comparison_rejects_missing_misshaped_or_promoted_arrays():
    ref = trace()
    with pytest.raises(ValueError):
        parity.compare(ref, {})
    for bad in (ref["loss"][:1], ref["loss"].astype(np.float64)):
        with pytest.raises(ValueError):
            parity.compare(ref, ref | {"loss": bad})


@pytest.mark.parametrize("key", ["grad", "adapter"])
def test_later_changes_cannot_mask_a_frozen_first_stage(key):
    data = trace()
    data[key] = np.zeros(8192 * 24, np.float32)
    data[key][-1] = 1
    with pytest.raises(ValueError):
        parity.check_first_stage(data, 8)


def test_compare_multiple_steps_and_abort_on_late_divergence(monkeypatch):
    class FakePipeline:
        def __init__(self, cuts):
            self.size = len(cuts) - 1
            self.step = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def train_step(self, rows, trace):
            assert trace and len(rows) == 4
            self.step += 1
            result = {name: np.ones(1, np.float32) for name in parity.ATOL}
            if self.size == 3:
                result["loss"] += self.step * parity.EPS
                if self.step == 3:
                    result["grad"] += 1
            return result

    monkeypatch.setattr(parity, "Pipeline", FakePipeline)
    report = asyncio.run(parity.run(2))
    assert report["parity_passed"]
    assert report["comparisons"][1]["first"]["loss"]["max_abs"] == parity.EPS
    assert report["comparisons"][1]["overall"]["loss"]["max_abs"] == 2 * parity.EPS
    with pytest.raises(ValueError, match="3 etapas, paso 3, Divergencia en grad"):
        asyncio.run(parity.run(3))
