"""Unit tests for Person 2 semantic segmentation modules (no dataset or Person 1 files needed).

Run from `D:\\Downloads\\vision milestone 2\\Abdallah`:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from seg_eval import validate_checkpoint_dict
from seg_metrics import (
    CLASS_NAMES,
    SegmentationMetricAccumulator,
    check_batch_alignment,
    compute_batch_metrics,
    compute_confusion_matrix,
    compute_image_pet_iou,
    format_metrics_summary,
    logits_to_preds,
)
from seg_viz import (
    colorize_mask,
    make_table_2_2_row,
    plot_predictions_grid,
    plot_training_curves,
    plot_tuning_comparison,
    save_table_2_2_markdown,
    write_results_csv,
)


class TestSegMetrics(unittest.TestCase):
    def test_perfect_prediction_from_logits(self):
        rng = np.random.default_rng(0)
        targets = rng.integers(0, 3, size=(2, 256, 256), dtype=np.int64)
        logits = np.full((2, 3, 256, 256), -5.0, dtype=np.float32)
        for b in range(2):
            for c in range(3):
                logits[b, c][targets[b] == c] = 5.0

        preds = logits_to_preds(logits)
        self.assertEqual(preds.shape, (2, 256, 256))

        metrics = compute_batch_metrics(logits, targets)
        self.assertAlmostEqual(metrics["mean_iou"], 1.0, places=6)
        self.assertAlmostEqual(metrics["iou_pet"], 1.0, places=6)
        self.assertAlmostEqual(metrics["iou_background"], 1.0, places=6)
        self.assertAlmostEqual(metrics["iou_border"], 1.0, places=6)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 1.0, places=6)
        self.assertEqual(metrics["total_pixels"], 2 * 256 * 256)

    def test_hand_computed_iou(self):
        # 2x2 toy target and prediction:
        # target: [[0, 0], [1, 2]]
        # pred:   [[0, 1], [1, 2]]
        # class 0 (pet): tp=1, fp=0, fn=1 -> IoU = 1/2 = 0.5
        # class 1 (bg):  tp=1, fp=1, fn=0 -> IoU = 1/2 = 0.5
        # class 2 (bdr): tp=1, fp=0, fn=0 -> IoU = 1/1 = 1.0
        # mean IoU = (0.5 + 0.5 + 1.0) / 3 = 2/3
        # pixel acc = 3/4 = 0.75
        target = np.array([[[0, 0], [1, 2]]], dtype=np.int64)
        pred = np.array([[[0, 1], [1, 2]]], dtype=np.int64)
        m = compute_batch_metrics(pred, target)
        self.assertAlmostEqual(m["iou_pet"], 0.5, places=6)
        self.assertAlmostEqual(m["iou_background"], 0.5, places=6)
        self.assertAlmostEqual(m["iou_border"], 1.0, places=6)
        self.assertAlmostEqual(m["mean_iou"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(m["pixel_accuracy"], 0.75, places=6)
        self.assertAlmostEqual(compute_image_pet_iou(pred[0], target[0]), 0.5, places=6)

    def test_accumulator_matches_full_batch(self):
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(4, 3, 256, 256)).astype(np.float32)
        targets = rng.integers(0, 3, size=(4, 256, 256), dtype=np.int64)

        full = compute_batch_metrics(logits, targets)
        acc = SegmentationMetricAccumulator(num_classes=3, class_names=CLASS_NAMES)
        acc.update(logits[:2], targets[:2])
        acc.update(logits[2:], targets[2:])
        accum = acc.compute()

        self.assertEqual(accum["num_batches"], 2)
        self.assertAlmostEqual(full["mean_iou"], accum["mean_iou"], places=6)
        self.assertAlmostEqual(full["pixel_accuracy"], accum["pixel_accuracy"], places=6)
        for cls in CLASS_NAMES:
            self.assertAlmostEqual(
                full["per_class_iou"][cls], accum["per_class_iou"][cls], places=6
            )
        summary = format_metrics_summary(accum, prefix="VAL")
        self.assertIn("mIoU=", summary)
        self.assertIn("pixAcc=", summary)

    def test_missing_class_excluded_from_miou(self):
        # Only classes 0 and 1 present -> border (2) has union=0 -> NaN
        target = np.zeros((1, 4, 4), dtype=np.int64)
        pred = np.zeros((1, 4, 4), dtype=np.int64)
        target[0, 2:, :] = 1
        pred[0, 2:, :] = 1
        m = compute_batch_metrics(pred, target)
        self.assertTrue(np.isnan(m["iou_border"]))
        self.assertAlmostEqual(m["mean_iou"], 1.0, places=6)

    def test_rejects_unshifted_trimap_labels(self):
        preds = np.zeros((1, 256, 256), dtype=np.int64)
        bad_raw_trimap = np.ones((1, 256, 256), dtype=np.int64) * 3  # raw {1,2,3}
        with self.assertRaises(ValueError):
            compute_confusion_matrix(preds, bad_raw_trimap)

        bad_negative = np.full((1, 256, 256), -1, dtype=np.int64)
        with self.assertRaises(ValueError):
            compute_confusion_matrix(preds, bad_negative)

    def test_batch_alignment_checker(self):
        images = np.zeros((2, 3, 256, 256), dtype=np.float32)
        targets = np.random.default_rng(1).integers(0, 3, size=(2, 256, 256), dtype=np.int64)
        report = check_batch_alignment(images, targets)
        self.assertTrue(report["ok"])
        self.assertEqual(report["unique_target_values"], [0, 1, 2])

        with self.assertRaises(ValueError):
            check_batch_alignment(np.zeros((2, 3, 128, 128), dtype=np.float32), targets)


class TestCheckpointContract(unittest.TestCase):
    def test_valid_real_checkpoint_dict(self):
        ckpt = {
            "model_state_dict": {"w": [1, 2, 3]},
            "epoch": 11,
            "val_loss": 0.1927,
            "config": {"lr": 3e-4, "epochs": 30},
            "encoder": "resnet34",
            "classes": ["pet", "background", "border"],
        }
        parsed = validate_checkpoint_dict(ckpt)
        self.assertEqual(parsed["epoch"], 11)
        self.assertAlmostEqual(parsed["val_loss"], 0.1927, places=4)
        self.assertEqual(parsed["config"]["lr"], 3e-4)

    def test_valid_legacy_checkpoint_dict(self):
        ckpt = {"model": {"w": [1, 2, 3]}, "epoch": 12, "args": {"lr": 1e-4, "epochs": 20}}
        parsed = validate_checkpoint_dict(ckpt)
        self.assertEqual(parsed["epoch"], 12)
        self.assertEqual(parsed["config"]["lr"], 1e-4)

    def test_missing_keys_raises(self):
        with self.assertRaises(KeyError):
            validate_checkpoint_dict({"model": {}, "epoch": 1})


class TestSegVizAndLogging(unittest.TestCase):
    def test_plots_and_csv_generation(self):
        rng = np.random.default_rng(7)
        images = rng.uniform(0, 1, size=(4, 3, 256, 256)).astype(np.float32)
        targets = rng.integers(0, 3, size=(4, 256, 256), dtype=np.int64)
        preds = targets.copy()
        preds[:, :40, :40] = (preds[:, :40, :40] + 1) % 3

        rgb = colorize_mask(targets[0])
        self.assertEqual(rgb.shape, (256, 256, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            grid = plot_predictions_grid(
                images,
                targets,
                preds,
                save_path=tmp_dir / "grid.png",
                image_ids=[f"pet_{i}" for i in range(4)],
                unnormalize=False,
                show_overlay=True,
            )
            self.assertTrue(grid.exists() and grid.stat().st_size > 0)

            history = pd.DataFrame(
                {
                    "epoch": [1, 2, 3, 4],
                    "train_loss": [0.9, 0.6, 0.4, 0.3],
                    "val_loss": [0.85, 0.58, 0.45, 0.42],
                    "val_miou": [0.45, 0.62, 0.71, 0.74],
                    "val_pixel_acc": [0.70, 0.81, 0.86, 0.88],
                }
            )
            curves = plot_training_curves(history, tmp_dir / "curves.png")
            self.assertTrue(curves.exists() and curves.stat().st_size > 0)

            metrics = compute_batch_metrics(preds, targets)
            rows = [
                make_table_2_2_row(
                    run_name="seg_lr1e-4_ep15",
                    model_name="unet_resnet34",
                    split="val",
                    metrics=metrics,
                    lr=1e-4,
                    epochs_max=15,
                    best_epoch=12,
                    patience=5,
                    seed=42,
                    train_time_sec=120.5,
                    inference_time_sec=1.2,
                    num_images=736,
                    is_best_val=True,
                    checkpoint_path="results/segmentation/seg_lr1e-4_ep15/best_model.pt",
                ),
                make_table_2_2_row(
                    run_name="seg_lr1e-3_ep15",
                    model_name="unet_resnet34",
                    split="val",
                    metrics={
                        "mean_iou": metrics["mean_iou"] - 0.08,
                        "iou_pet": metrics["iou_pet"] - 0.06,
                        "iou_background": metrics["iou_background"] - 0.05,
                        "iou_border": metrics["iou_border"] - 0.13,
                        "pixel_accuracy": metrics["pixel_accuracy"] - 0.04,
                    },
                    lr=1e-3,
                    epochs_max=15,
                    best_epoch=9,
                    patience=5,
                    seed=42,
                    train_time_sec=110.2,
                    inference_time_sec=1.2,
                    num_images=736,
                    is_best_val=False,
                    checkpoint_path="results/segmentation/seg_lr1e-3_ep15/best_model.pt",
                ),
            ]
            csv_path = write_results_csv(rows, tmp_dir / "table_2_2.csv")
            self.assertTrue(csv_path.exists())
            md_path = save_table_2_2_markdown(csv_path, tmp_dir / "table_2_2.md")
            self.assertTrue(md_path.exists())
            comp_png = plot_tuning_comparison(pd.read_csv(csv_path), tmp_dir / "tuning.png")
            self.assertTrue(comp_png.exists() and comp_png.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
