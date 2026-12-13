import numpy as np
import pytest
import red


def test_quote():
    for mode in ("private", "federated"):
        assert red.quote(mode, 8, 0, 0) == 0
    assert red.quote("community", 8, 24, 24) == 24
    for args in [("community", 8, 23, 24), ("community", 8, 24, 23),
                 ("public", 1, 99, 99), ("private", 13, 0, 0)]:
        with pytest.raises(ValueError):
            red.quote(*args)


def test_settle_once():
    r = dict(id="abc", status="completed", credits=6, rounds=2, mode="community",
             nodes=[dict(credits=2) for _ in range(3)])
    assert red.ledger([r, r, {**r, "id":"def", "status":"stopped"}]) == 114
    with pytest.raises(ValueError):
        red.ledger([{**r, "credits":7}])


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
