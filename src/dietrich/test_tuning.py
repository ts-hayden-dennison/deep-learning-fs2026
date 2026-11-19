"""Exercise real tiny trials, study resumption, export, and pruning."""

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import torch
from PIL import Image

from .data import CLASSES
from .train import load_checkpoint, parse_args as parse_training_args, train
from .tune import export_best, parse_args, run_study


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        records = []
        pixels = [0, 128, 128] + [0] * 9
        for split in ("train", "val"):
            for i in range(2):
                image = np.zeros((16, 16, 3), dtype=np.uint8)
                image[:, :8, 0], image[:, 8:, 1] = 255, 255
                mask = np.full((16, 16), 2, dtype=np.uint8)
                mask[:, :8] = 1
                image_name, mask_name = f"{split}{i}.png", f"{split}{i}_mask.png"
                Image.fromarray(image).save(self.root / image_name)
                Image.fromarray(mask).save(self.root / mask_name)
                records.append({"image": image_name, "mask": mask_name, "split": split,
                                "group": f"{split}{i}", "pixels": pixels})
        # Intentionally nonexistent: any attempt to load test imagery will fail.
        records.append({"image": "missing-test.png", "mask": "missing-test-mask.png",
                        "split": "test", "group": "test", "pixels": pixels})
        manifest = {"version": 1, "classes": list(CLASSES), "records": records,
                    "splits": {"train": {"pixels": [2 * n for n in pixels]}},
                    "grouping": "synthetic disjoint test fixture"}
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    def args(self, *extra):
        return parse_args(["--data-root", str(self.root), "--manifest", str(self.manifest),
                           "--study-dir", str(self.root / "study"),
                           "--export-dir", str(self.root / "export"),
                           "--n-trials", "1", "--epochs", "1", "--image-size", "16",
                           "--widths", "4", "--batch-sizes", "2", "--threads", "1", *extra])

    def test_resume_and_export_compatible_checkpoint_without_test_access(self):
        first = run_study(self.args("--n-trials", "2"))
        self.assertEqual(len(first.trials), 2)
        resumed = run_study(self.args())
        self.assertEqual(len(resumed.trials), 3)
        exported = self.root / "export"
        selection = json.loads((exported / "selection.json").read_text())
        self.assertEqual(selection["trial"], resumed.best_trial.number)
        self.assertAlmostEqual(selection["validation_loss"], resumed.best_value)
        model, checkpoint = load_checkpoint(exported / "best.pt", torch.device("cpu"))
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(hashlib.sha256((exported / "manifest.json").read_bytes()).hexdigest(),
                         checkpoint["config"]["manifest_sha256"])
        self.assertEqual(tuple(model(torch.rand(1, 3, 16, 16)).shape), (1, 12, 16, 16))
        self.assertFalse(selection["test_evaluated"])
        other_export = self.root / "existing-model"
        other_export.mkdir()
        (other_export / "best.pt").write_bytes(b"existing model")
        with self.assertRaisesRegex(ValueError, "existing model"):
            export_best(resumed, self.root / "study", other_export)
        self.assertEqual((other_export / "best.pt").read_bytes(), b"existing model")

    def test_incompatible_resume_rejected_before_new_trial(self):
        run_study(self.args("--max-batches", "1"))
        with self.assertRaisesRegex(ValueError, "settings or manifest changed"):
            run_study(self.args("--max-batches", "1", "--image-size", "20"))

    def test_smoke_study_does_not_publish_winner(self):
        study = run_study(self.args("--max-batches", "1"))
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.COMPLETE)
        self.assertFalse((self.root / "export").exists())

    def test_pruned_trial_is_not_exported(self):
        with patch("src.dietrich.tune.optuna.pruners.MedianPruner",
                   return_value=optuna.pruners.ThresholdPruner(upper=0)):
            study = run_study(self.args())
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.PRUNED)
        self.assertFalse((self.root / "export").exists())

    def test_fifty_epoch_defaults(self):
        for args in (parse_training_args(["train"]), parse_args([])):
            self.assertEqual(args.epochs, 50)
            self.assertEqual(args.patience, 5)
            self.assertEqual(args.min_delta, 1e-4)

    def check_stopping(self, losses, expected_epochs, expected_best_epoch):
        args = parse_training_args(["train", "--data-root", str(self.root),
                                    "--manifest", str(self.manifest),
                                    "--run-dir", str(self.root / "stopping"),
                                    "--width", "4", "--image-size", "16", "--patience", "3"])
        values = iter(losses)
        reports = []

        def epoch(model, loader, device, weights, active, optimizer=None, max_batches=None):
            return {"loss": 1.0 if optimizer is not None else next(values), "mean_iou": .1}

        with patch("src.dietrich.train.run_epoch", side_effect=epoch):
            result = train(args, epoch_callback=lambda epoch, metrics: reports.append(epoch))
        self.assertEqual(len(reports), expected_epochs)
        self.assertEqual(result["best_epoch"], expected_best_epoch)
        _, checkpoint = load_checkpoint(result["checkpoint"], torch.device("cpu"))
        self.assertEqual(checkpoint["epoch"], expected_best_epoch)

    def test_plateau_stops_despite_tiny_improvements_and_keeps_lowest_loss(self):
        self.check_stopping([1., .99996, .99992, .99991], 4, 4)

    def test_meaningful_improvement_resets_patience(self):
        self.check_stopping([1., .99996, .9998, .99979, .99978, .99977], 6, 6)

    def test_worsening_loss_keeps_earlier_best_checkpoint(self):
        self.check_stopping([1., 1.1, 1.2, 1.3], 4, 1)


if __name__ == "__main__":
    unittest.main()
