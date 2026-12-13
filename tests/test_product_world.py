import unittest

from nexo.product.world import observation, plan


def snapshot(n=3):
    return dict(status="idle", mode="local", revision="1", bytes=262144,
                capabilities=dict(resume=True, pipeline=True),
                workers=[dict(id=str(i), name=str(i), device_id="same", chip="M1", status="ready")
                         for i in range(n)])


def layers():
    return dict(snapshot(), stages=[dict(node="A", status="ready")],
                metrics=dict(parity_passed=True))


def completed(state, run, elapsed):
    return dict(state, run=run, samples=160, status="completed", rounds=8, round=8, elapsed=elapsed)


class TestWorld(unittest.TestCase):
    def test_cold_start_and_dropout(self):
        result = plan(snapshot(), layers(), 160, 8, [])
        self.assertEqual(result["engine"], "fedavg")
        self.assertIsNone(result["options"][0]["seconds"])
        self.assertEqual(result["identified_devices"], 1)
        a, b = result["scenarios"]
        self.assertEqual((a["partitions"], a["waves"], a["payload_bytes"]), (3, 1, 349528*48))
        self.assertEqual((b["partitions"], b["waves"], b["action"]), (3, 2, "redistribute"))
        self.assertEqual(plan(snapshot(1), None, 160, 8, [])["scenarios"][1]["action"], "wait")

    def test_remote_queue_and_single_shared_gpu(self):
        main = dict(snapshot(2), mode="vpn")
        for i, worker in enumerate(main["workers"]):
            worker.update(device_id=str(i), samples=80, seconds=i+1)
        a, b = plan(main, layers(), 160, 8, [])["scenarios"]
        self.assertEqual((a["compute_seconds"], b["compute_seconds"]), (2, 4))
        main["workers"][1]["device_id"] = "0"
        for _ in range(2):
            self.assertEqual(plan(main, layers(), 160, 8, [])["scenarios"][0]["compute_seconds"], 3)
            main["workers"].reverse()
        main["mode"] = "local"
        self.assertIsNone(plan(main, layers(), 160, 8, [])["scenarios"][0]["compute_seconds"])
        self.assertIsNone(plan(main, None, 160, 8, [])["engine"])

    def test_avoid_stale_timings(self):
        old = completed(snapshot(2), "old", 14)
        old["history"] = [{"contributions": [{"worker": "0"}, {"worker": "1"}]}]
        row = observation("fedavg", old)
        group = snapshot(2)
        group["workers"][0]["device_id"] = "other"
        self.assertIsNone(plan(group, layers(), 160, 8, [row])["options"][0]["seconds"])
        old["workers"].pop()
        self.assertIsNone(observation("fedavg", old))

    def test_constraints(self):
        v1 = dict(snapshot(1), capabilities={})
        self.assertIsNone(plan(v1, layers(), 161, 8, [])["engine"])
        self.assertFalse(plan(v1, layers(), 161, 8, [])["scenarios"])
        self.assertEqual(plan(v1, None, 160, 8, [])["scenarios"][1]["action"], "wait")
        for invalid in (None, snapshot(), dict(layers(), stages=[]), dict(layers(), memory_ok=False),
                        dict(layers(), metrics=dict(parity_passed=False))):
            self.assertIsNone(plan(snapshot(0), invalid, 160, 8, [])["engine"])
        main = snapshot(2)
        main["workers"][0]["enabled"] = False
        main["workers"][1]["status"] = "offline"
        self.assertEqual(plan(main, layers(), 160, 8, [])["engine"], "pipeline")
        self.assertIsNone(plan(snapshot(), dict(layers(), status="training"), 160, 8, [])["engine"])

    def test_steady_state_and_changed_topology(self):
        records = [observation(engine, completed(state, i, elapsed))
                   for engine, state, durations in [("fedavg", snapshot(), (21, 23)),
                                                    ("pipeline", layers(), (10, 12))]
                   for i, elapsed in enumerate(durations, 1)]
        self.assertIsNone(observation("fedavg", completed(snapshot(), "3", float("inf"))))
        self.assertIsNone(observation("fedavg", dict(completed(snapshot(), "4", 10), status="failed")))
        partial = plan(snapshot(), layers(), 160, 8, records[:3] * 2)
        self.assertEqual(partial["engine"], "fedavg")
        self.assertEqual(partial["options"][1]["seen"], 1)
        full = plan(snapshot(), layers(), 160, 8, records)
        self.assertEqual(full["engine"], "pipeline")
        self.assertEqual(full["options"][1]["seconds"], 11)
        changed = plan(snapshot(2), layers(), 160, 8, records)
        self.assertIsNone(changed["options"][0]["seconds"])
        self.assertEqual(plan(snapshot(), layers(), 160, 4, records)["engine"], "fedavg")
