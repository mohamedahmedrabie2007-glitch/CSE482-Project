import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import pytest
import torch
from inst_metrics import ap_summary, binary_iou, make_ap_metric, top1_mask
from inst_model import build_maskrcnn, describe_maskrcnn


def _square(y0, y1, x0, x1, size=64):
    m = torch.zeros(1, size, size, dtype=torch.bool)
    m[0, y0:y1, x0:x1] = True
    return m


def _ap(pred_mask, pred_box, gt_mask, gt_box):
    metric = make_ap_metric()
    metric.update([{"boxes": torch.tensor([pred_box], dtype=torch.float32), "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([1]), "masks": pred_mask}],
                  [{"boxes": torch.tensor([gt_box], dtype=torch.float32), "labels": torch.tensor([1]), "masks": gt_mask}])
    return ap_summary(metric.compute())


def test_ap_perfect_and_poor_predictions():
    gt = _square(10, 40, 10, 40)
    perfect = _ap(gt, [10, 10, 40, 40], gt, [10, 10, 40, 40])
    assert all(v == pytest.approx(1.0) for v in perfect.values())
    # half overlap (IoU 1/3) is below 0.5, so AP50 and AP are both 0
    shifted = _ap(_square(10, 40, 25, 55), [25, 10, 55, 40], gt, [10, 10, 40, 40])
    assert shifted["mask_AP50"] == pytest.approx(0.0) and shifted["box_AP"] == pytest.approx(0.0)


def test_top1_mask_and_binary_iou():
    masks = torch.stack([_square(0, 10, 0, 10)[0], _square(20, 30, 20, 30)[0]])
    pred = {"scores": torch.tensor([0.3, 0.8]), "masks": masks}
    assert top1_mask(pred, (64, 64)).sum() == 100 and top1_mask(pred, (64, 64))[25, 25]
    empty = {"scores": torch.zeros(0), "masks": torch.zeros(0, 64, 64, dtype=torch.bool)}
    assert top1_mask(empty, (64, 64)).sum() == 0
    a = np.array([1, 1, 0, 0], dtype=bool)
    b = np.array([1, 0, 1, 0], dtype=bool)
    assert binary_iou(a, b) == pytest.approx(1 / 3)
    assert np.isnan(binary_iou(np.zeros(3, bool), np.zeros(3, bool)))


def test_maskrcnn_heads_and_forward():
    torch.manual_seed(0)
    model = build_maskrcnn(pretrained=False, num_classes=2, image_size=128)
    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.roi_heads.box_predictor.bbox_pred.out_features == 8
    assert model.roi_heads.mask_predictor.mask_fcn_logits.out_channels == 2
    images = [torch.rand(3, 128, 128) for _ in range(2)]
    masks = _square(30, 90, 20, 100, size=128).to(torch.uint8)
    targets = [{"boxes": torch.tensor([[20.0, 30.0, 100.0, 90.0]]), "labels": torch.tensor([1]), "masks": masks}
               for _ in range(2)]
    model.train()
    losses = model(images, targets)
    assert set(losses) == {"loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"}
    assert all(torch.isfinite(v) for v in losses.values())
    model.eval()
    with torch.no_grad():
        out = model(images)
    assert len(out) == 2 and out[0]["masks"].shape[1:] == (1, 128, 128)
    info = describe_maskrcnn(model, pretrained=False)
    assert info["params_M"] > 40 and "roi_heads.mask_predictor" in info["parts"]
    assert info["frozen_backbone_parts"] == [] and info["trainable_params_M"] == info["params_M"]


def test_describe_matches_torchvision_freezing():
    # torchvision's own rule, applied by hand to a randomly initialised model, must match what describe reports
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor  # noqa: F401 (rule source)
    model = build_maskrcnn(pretrained=False, num_classes=2, image_size=128)
    for n, p in model.backbone.body.named_parameters():
        if n.startswith(("conv1.", "bn1.", "layer1.")):
            p.requires_grad_(False)
    expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = describe_maskrcnn(model, pretrained=True, trainable_backbone_layers=3)
    assert info["frozen_backbone_parts"] == ["conv1", "bn1", "layer1"]
    assert info["trainable_params_M"] == round(expected / 1e6, 3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
