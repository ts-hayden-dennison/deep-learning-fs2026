"""Focused checks for label semantics, leakage protection, and model execution."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import TerrainDataset, build_manifest, improve_class_coverage, mask_group, read_mask
from .model import TerrainCNN
from .predict import predict_image
from .train import summarize, supported_logits


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_augmented_masks_have_same_group(self):
        mask = np.array([[1, 2, 3], [6, 2, 1], [1, 1, 0]], dtype=np.uint8)
        for k in range(4):
            self.assertEqual(mask_group(mask), mask_group(np.rot90(np.fliplr(mask), k)))
        changed = mask.copy()
        changed[1, 1] = 4
        self.assertNotEqual(mask_group(mask), mask_group(changed))

    def test_grouped_split_and_pairing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images, labels = root / "ImageData/6cm/Vis", root / "LabelData/6cm/Vis"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for i in range(1, 13):
                # Four distinct source masks with three geometric variants each.
                source = (i - 1) // 3
                mask = np.full((12, 12), 2, dtype=np.uint8)
                mask[:source + 2, :3] = 1
                mask = np.rot90(mask, (i - 1) % 3)
                Image.fromarray(np.full((12, 12, 3), i, dtype=np.uint8)).save(images / f"6p9cmVis{i}.png")
                Image.fromarray(mask).save(labels / f"6p9cmVisLabel{i}.png")
            manifest = build_manifest(root)
            self.assertEqual(manifest, build_manifest(root))
            self.assertEqual(manifest["groups"], 4)
            groups = {}
            for record in manifest["records"]:
                self.assertEqual(groups.setdefault(record["group"], record["split"]), record["split"])
                self.assertEqual(Path(record["image"]).stem.replace("Vis", "VisLabel"), Path(record["mask"]).stem)
            self.assertEqual({r["split"] for r in manifest["records"]}, {"train", "val", "test"})
            dataset = TerrainDataset(root, manifest["records"], size=17, augment=True)
            image, mask = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 17, 17))
            self.assertEqual(set(mask.unique().tolist()), {1, 2})

    def test_reject_unknown_or_color_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mask.png"
            for array in (np.full((4, 4), 255, dtype=np.uint8), np.ones((4, 4, 3), dtype=np.uint8)):
                Image.fromarray(array).save(path)
                with self.assertRaises(ValueError):
                    read_mask(path)

    def test_missing_class_repaired_without_breaking_groups(self):
        groups = {}
        for i, split in enumerate(("train", "train", "test", "val")):
            pixels = [0] * 12
            pixels[1] = 10
            pixels[2] = 5 if i < 3 else 0
            groups[str(i)] = [{"pixels": pixels, "split": split} for _ in range(2)]
        improve_class_coverage(groups, list(groups))
        for split in ("train", "val", "test"):
            records = [r for group in groups.values() for r in group if r["split"] == split]
            self.assertTrue(any(r["pixels"][2] for r in records))
        self.assertEqual(len({r["split"] for r in groups["0"]}), 1)

    def test_confusion_metrics_include_false_positives(self):
        matrix = torch.zeros((12, 12), dtype=torch.int64)
        matrix[1, 1], matrix[1, 2], matrix[2, 2], matrix[2, 3] = 3, 1, 2, 2
        metrics = summarize(matrix)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 5 / 8)
        self.assertAlmostEqual(metrics["mean_iou"], (.75 + .4 + 0) / 3)
        self.assertEqual(metrics["per_class"]["MottledGround"]["iou"], 0)
        self.assertIsNone(metrics["per_class"]["Road"]["iou"])

    def test_model_backward_and_odd_dimensions(self):
        torch.manual_seed(42)
        model = TerrainCNN(width=4)
        inputs = torch.rand(2, 3, 31, 35)
        target = torch.ones(2, 31, 35, dtype=torch.long)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        before = model.head.weight.detach().clone()
        logits = supported_logits(model(inputs), [1, 2, 6])
        self.assertEqual(tuple(logits.shape), (2, 12, 31, 35))
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.head.weight))

    def test_tiled_inference_preserves_size_and_class_support(self):
        model = TerrainCNN(width=4).eval()
        for shape in ((9, 11), (35, 39)):
            image = Image.fromarray(np.full((*shape, 3), 127, dtype=np.uint8))
            mask, confidence = predict_image(model, image, torch.device("cpu"), 16, [1, 2])
            self.assertEqual(mask.shape, shape)
            self.assertTrue(set(np.unique(mask)).issubset({1, 2}))
            self.assertTrue(np.isfinite(confidence).all())
            self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())


if __name__ == "__main__":
    unittest.main()
