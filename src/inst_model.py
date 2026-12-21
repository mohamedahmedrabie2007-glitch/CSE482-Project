"""COCO-pretrained Mask R-CNN (torchvision), adapted to one class ("pet") plus background.

torchvision's maskrcnn_resnet50_fpn_v2 (COCO val2017: box AP 47.4, mask AP 41.8) is built with its 91-class COCO
weights, then the two class-specific layers are replaced by new ones for 2 classes:
    roi_heads.box_predictor   FastRCNNPredictor: 1024 features -> 2 class scores + 2 x 4 box offsets  (new)
    roi_heads.mask_predictor  MaskRCNNPredictor: 256 channels -> 2 mask logit maps of 28 x 28          (new)
Everything else (ResNet-50 + FPN backbone, region proposal network, box head, mask head) keeps its COCO weights.
With COCO weights torchvision trains the last 3 ResNet stages (layer2-4) and freezes the stem (conv1) and layer1;
the ResNet BatchNorm layers are frozen (FrozenBatchNorm2d).

Images are resized internally to min_size / max_size; we feed 256 x 256 images and set both to 256 so the
network sees exactly the 256 x 256 grid used for evaluation.
"""
import torch.nn as nn
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

WEIGHTS = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1


def build_maskrcnn(pretrained: bool = True, num_classes: int = 2, image_size: int = 256,
                   detections_per_img: int = 10, trainable_backbone_layers: int = 3) -> nn.Module:
    model = maskrcnn_resnet50_fpn_v2(
        weights=WEIGHTS if pretrained else None,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers if pretrained else None,
        min_size=image_size,
        max_size=image_size,
        box_detections_per_img=detections_per_img,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_channels, 256, num_classes)
    return model


def count_parameters(module: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(module: nn.Module) -> float:
    n_bytes = sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))
    return n_bytes / 1024 ** 2


def describe_maskrcnn(model: nn.Module, pretrained: bool) -> dict:
    """Parameter counts per part, what is pretrained / new / frozen, for the architecture section."""
    parts = {
        "backbone.body (ResNet-50)": model.backbone.body,
        "backbone.fpn (feature pyramid)": model.backbone.fpn,
        "rpn (region proposal network)": model.rpn,
        "roi_heads.box_head": model.roi_heads.box_head,
        "roi_heads.box_predictor": model.roi_heads.box_predictor,
        "roi_heads.mask_head": model.roi_heads.mask_head,
        "roi_heads.mask_predictor": model.roi_heads.mask_predictor,
    }
    out = {}
    for name, module in parts.items():
        total, trainable = count_parameters(module)
        new = "predictor" in name
        out[name] = {"params": total, "trainable_params": trainable,
                     "init": "random (new)" if new else ("COCO-pretrained" if pretrained else "random")}
    frozen = sorted({n.split(".")[2] for n, p in model.named_parameters()
                     if not p.requires_grad and n.startswith("backbone.body.")})
    total, trainable = count_parameters(model)
    return {
        "architecture": "Mask R-CNN, ResNet-50-FPN v2 (torchvision)",
        "weights": f"{WEIGHTS} (COCO val2017 box AP 47.4, mask AP 41.8)" if pretrained else None,
        "params_M": round(total / 1e6, 3),
        "trainable_params_M": round(trainable / 1e6, 3),
        "size_MB": round(model_size_mb(model), 1),
        "frozen_backbone_parts": frozen,
        "input": "list of 3 x 256 x 256 images in [0, 1] (normalised inside the model)",
        "output": "per image: boxes (N, 4), labels (N,), scores (N,), masks (N, 1, 256, 256) probabilities",
        "parts": out,
    }
