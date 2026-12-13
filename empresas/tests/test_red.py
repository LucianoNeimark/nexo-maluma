import numpy as np
import pytest
import red


def test_validate_history_keeps_identity_and_final_round_checks():
    run = dict(id="abc", status="completed", rounds=2, mode="community",
               nodes=[dict(round=2) for _ in red.SHARDS])
    red.validate_history([run, run, {**run, "id":"def", "status":"stopped"}])
    with pytest.raises(ValueError):
        red.validate_history([run, {**run, "status":"stopped"}])
    for change in ({"id":""}, {"rounds":0}, {"rounds":13}, {"rounds":True},
                   {"nodes":run["nodes"][:2]}, {"nodes":[{}, {}, {"round":1}]},
                   {"nodes":[{}, {}, None]}):
        with pytest.raises(ValueError):
            red.validate_history([{**run, **change}])


def test_only_explicit_fields():
    run = dict(id="abc", mode="federated", round=1, repo="not shared")
    task = red.job(run, 0, np.zeros(red.SIZE))
    assert set(task) == {"id", "round", "slot", "mode", "adapter"}
    public = red.job({**run, "mode":"community"}, 1, np.zeros(red.SIZE))
    assert set(public) == set(task) | {"digest"}
    assert public["digest"] == red.DIGESTS[1]


def test_reject_replaced_file(tmp_path):
    p = tmp_path / "bad"
    p.write_text("{}")
    with pytest.raises(ValueError):
        red.read_data(p, red.DIGESTS[0], 54)


def test_aggregation():
    assert np.allclose(red.aggregate({i:np.array([i]) for i in range(3)}), [159/160])
    with pytest.raises(ValueError):
        red.aggregate({1:np.zeros(1)})
    a = np.ones(red.SIZE, dtype="float32")
    assert np.array_equal(red.decode(red.encode(a)), a)
    for val in ("X", red.encode(a*2), red.encode(a*np.nan), red.encode(a[:-1])):
        with pytest.raises(ValueError):
            red.decode(val)
