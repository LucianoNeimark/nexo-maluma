import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nexo import lab


class LabTests(unittest.TestCase):
    def test_weight_budgets(self):
        with TemporaryDirectory() as d, patch.object(lab, "WEIGHTS", Path(d)):
            header = json.dumps({
                "model.embed_tokens.weight": {"data_offsets": [0, 3]},
                "model.layers.15.weight": {"data_offsets": [3, 11]},
                "model.layers.16.weight": {"data_offsets": [11, 17]},
                "model.norm.weight": {"data_offsets": [17, 18]},
            }).encode()
            (Path(d) / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
            self.assertEqual(lab.inventory(), [11, 7])

    @patch.object(lab, "child")
    @patch.object(lab, "inventory", return_value=[11, 7])
    @patch.object(lab, "experiment", return_value="experiment")
    @patch.object(lab, "ready", return_value=True)
    def test_missing_or_wrong_features_abort_before_loading_model(self, *mocks):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "Traé"):
                lab.run(root, 1, stage="tail")
            (root / 'features.safetensors').write_bytes(b'corrupt')
            for experiment in ('experiment', 'another'):
                lab.atomic_json(root / 'prefix.json', dict(experiment=experiment, sha256='bad'))
                with self.assertRaisesRegex(ValueError, "alterada"):
                    lab.run(root, 1, stage="tail")
            mocks[-1].assert_not_called()

    @unittest.skipUnless(os.environ.get("NEXO_LAB_E2E") == "1", "Prueba opcional con MLX y Qwen")
    def test_mlx_resume_after_worker_failure(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            a, b = root / "sender", root / "receiver"
            lab.run(a, 2, stage='prefix')
            b.mkdir()
            for file in ('features.safetensors', 'prefix.json'):
                (b / file).write_bytes((a / file).read_bytes())
            report = lab.run(b, 2, drop=2, compare=True, stage='tail')
            self.assertTrue(report['restarted'])
            self.assertTrue(report['cached'])
            self.assertEqual(report['tail']['resumed_from'], 1)
            self.assertNotEqual(report['tail']['pid'], report['prefix']['pid'])
            self.assertEqual(report['reference']['parameters'], 65536)
            self.assertEqual(report['prefix']['tensors'] + report['tail']['tensors'], 628)
            self.assertEqual(lab.latest(b / "versions", lab.experiment())[0], 2)
            # Continuing the same lab reuses the two versions, without retraining from zero.
            further = lab.run(b, 3, stage='tail')
            self.assertEqual(further['tail']['resumed_from'], 2)
            self.assertEqual(len(further['tail']['seconds_per_round']), 1)
