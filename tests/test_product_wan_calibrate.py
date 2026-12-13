"""Calibration logic with CPU stubs. No MLX, model weights or tokenizers required."""
from unittest.mock import Mock

import numpy as np
import pytest

from nexo.product import wan_calibrate as probe


@pytest.mark.parametrize("name,depth", [("A", 1), ("C", 8), ("B", 24)])
def test_calibrate_prefix(monkeypatch, name, depth):
    arrays = (np.ones((2, 4), np.int32), np.ones(2, np.int32), np.zeros(2, np.int32))
    stage = Mock(final=depth == 24)
    stage.forward.return_value = np.zeros((2, 4) if stage.final else (2, 4, 896), np.float32)
    load = Mock(return_value=(stage, arrays))
    monkeypatch.setattr(probe, "_stage_and_batch", load)
    monkeypatch.setattr(probe, "_peak_mib", lambda: 510.)
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **kw: b"17179869184\n")
    # Median 8 ms forward, 16 ms backward. Exclude the first cold pass.
    ticks = iter([0, 8, 24, 25, 29, 44, 45, 95, 195])
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: next(ticks) * 1_000_000)

    result = probe.calibrate(name, depth)
    load.assert_called_once_with([0, 24] if stage.final else [0, depth, 24])
    assert result == dict(name=name, coordinator=name == "B", capacity=depth, first_capacity=depth,
                          forward_ms=8 / depth, backward_ms=16 / depth,
                          peak_mib=510., ram_mib=16384., protocol="nexo-wan-v1")
    assert stage.forward.call_count == stage.backward.call_count == 4
    stage.update.assert_not_called()
    for call in stage.backward.call_args_list:
        dy = call.args[-1]
        if stage.final:
            assert dy is None
        else:
            assert dy.shape == (2, 4, 896) and dy.dtype == np.float32
            assert np.isfinite(dy).all() and np.any(dy)


@pytest.mark.parametrize("name,depth", [("D", 8), ("A", 0), ("A", 25), ("B", 8.0), ("C", True)])
def test_bad_request_before_hardware(name, depth, monkeypatch):
    ram = Mock()
    monkeypatch.setattr(probe, "_ram_mib", ram)
    with pytest.raises(ValueError):
        probe.calibrate(name, depth)
    ram.assert_not_called()


def test_missing_ram_fails_before_model_load(monkeypatch):
    monkeypatch.setattr(probe.subprocess, "check_output", Mock(side_effect=OSError))
    load = Mock()
    monkeypatch.setattr(probe, "_stage_and_batch", load)
    with pytest.raises(RuntimeError, match="memory"):
        probe.calibrate("B")
    load.assert_not_called()
