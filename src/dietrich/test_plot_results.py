"""Check plotting semantics and portable saved-result rendering."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from .data import CLASSES
from .model import TerrainCNN
from .plot_results import confusion_data, generate, parse_args, trial_data
from .train import summarize


class PlotResultsTests(unittest.TestCase):
    def test_missing_input_creates_no_partial_charts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history = root / "history.json"
            history.write_text("[]", encoding="utf-8")
            args = parse_args(["--history", str(history), "--study-summary", str(root / "missing.json"),
                               "--output-dir", str(root / "charts")])
            with self.assertRaisesRegex(FileNotFoundError, "study-summary"):
                generate(args)
            self.assertFalse(args.output_dir.exists())

    def test_normalization_preserves_ignored_class_predictions_and_absent_rows(self):
        matrix = np.zeros((12, 12), dtype=int)
        matrix[1, 0], matrix[1, 1], matrix[1, 2] = 1, 2, 1
        values, names = confusion_data({"confusion_matrix": matrix.tolist()}, normalized=True)
        self.assertEqual(names[0], "BorderPixels")
        np.testing.assert_allclose(values[0, :3], [.25, .5, .25])
        self.assertTrue(np.isnan(values[1]).all())
        matrix[1, 0] = 0
        values, names = confusion_data({"confusion_matrix": matrix.tolist()}, normalized=True)
        self.assertEqual(len(names), 11)
        self.assertAlmostEqual(values[0].sum(), 1)

    def test_rejects_invalid_confusion_counts(self):
        for matrix in (np.zeros((11, 11)), np.full((12, 12), -1), np.full((12, 12), .5)):
            with self.assertRaises(ValueError):
                confusion_data({"confusion_matrix": matrix.tolist()})

    def test_trial_order_is_numeric_and_duplicates_are_rejected(self):
        self.assertEqual([trial["number"] for trial in trial_data({"trials": [{"number": 10}, {"number": 2}]})], [2, 10])
        with self.assertRaises(ValueError):
            trial_data({"trials": [{"number": 2}, {"number": 2}]})

    def test_render_saved_json_and_checkpoint_examples_without_reevaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matrix = torch.zeros((12, 12), dtype=torch.int64)
            matrix[1, 1], matrix[1, 2], matrix[2, 2] = 32, 8, 24
            metrics = summarize(matrix)
            metrics.update(split="test", limited=False)
            history = [{"epoch": epoch, "train": {**metrics, "loss": loss + .1},
                        "val": {**metrics, "loss": loss}} for epoch, loss in ((1, .8), (2, .6))]
            summary = {"contract": {}, "trials": [
                {"number": 0, "state": "PRUNED", "value": 1., "params": {"width": 4}},
                {"number": 1, "state": "COMPLETE", "value": .6,
                 "params": {"learning_rate": .001, "width": 4}},
                {"number": 2, "state": "FAIL", "value": None, "params": {}},
            ]}
            for name, contents in (("history", history), ("metrics", metrics), ("summary", summary)):
                (root / f"{name}.json").write_text(json.dumps(contents), encoding="utf-8")
            Image.fromarray(np.full((16, 16, 3), 127, dtype=np.uint8)).save(root / "image.png")
            Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(root / "mask.png")
            manifest = {"version": 1, "classes": list(CLASSES), "records": [
                {"image": "image.png", "mask": "mask.png", "group": "test", "split": "test"}]}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            checkpoint_path = root / "best.pt"
            torch.save({"model_state": TerrainCNN(width=4).state_dict(),
                        "config": {"width": 4, "classes": list(CLASSES), "image_size": 16,
                                   "active_classes": [1, 2], "smoke_test": False,
                                   "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}}, checkpoint_path)
            args = parse_args(["--history", str(root / "history.json"), "--metrics", str(root / "metrics.json"),
                               "--study-summary", str(root / "summary.json"), "--output-dir", str(root / "charts"),
                               "--checkpoint", str(checkpoint_path), "--manifest", str(manifest_path),
                               "--data-root", str(root), "--examples", "1"])
            with patch("src.dietrich.train.run_epoch", side_effect=AssertionError("Evaluation must not run")):
                report = generate(args)
            self.assertFalse(report["evaluation_rerun"])
            self.assertEqual(report["example_images"], ["image.png"])
            self.assertEqual(len(report["files"]), 20)
            for filename in report["files"]:
                path = args.output_dir / filename
                self.assertGreater(path.stat().st_size, 100)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        image.verify()
            with self.assertRaisesRegex(ValueError, "empty chart output"):
                generate(args)


if __name__ == "__main__":
    unittest.main()
