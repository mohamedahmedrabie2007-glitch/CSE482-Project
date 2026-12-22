"""COCO-pretrained Mask R-CNN (torchvision), adapted to one class ("pet") plus background.

torchvision's maskrcnn_resnet50_fpn_v2 (COCO val2017: box AP 47.4, mask AP 41.8) is built with its 91-class COCO
weights, then the two class-specific layers are replaced by new ones for 2 classes:
    roi_heads.box_predictor   FastRCNNPredictor: 1024 features -> 2 class scores + 2 x 4 box offsets  (new)
    roi_heads.mask_predictor  MaskRCNNPredictor: 256 channels -> 2 mask logit maps of 28 x 28          (new)
Everything else (ResNet-50 + FPN backbone, region proposal network, box head, mask head) keeps its COCO weights.
With COCO weights torchvision trains the last 3 ResNet stages (layer2-4) and freezes the stem (conv1, bn1) and layer1
(trainable_backbone_layers=3). The v2 model uses ordinary BatchNorm2d layers, which are not frozen.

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


def frozen_backbone_prefixes(pretrained: bool, trainable_backbone_layers: int = 3) -> list[str]:
    """ResNet parts whose weights torchvision freezes, by the same rule as torchvision's _resnet_fpn_extractor.
    Without pretrained weights torchvision trains every layer."""
    if not pretrained:
        return []
    trained = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_backbone_layers]
    if trainable_backbone_layers == 5:
        trained.append("bn1")
    return [p for p in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4") if p not in trained]


def describe_maskrcnn(model: nn.Module, pretrained: bool, trainable_backbone_layers: int = 3) -> dict:
    """Parameter counts per part, what is pretrained / new / frozen, for the architecture section.

    Frozen layers are derived from the training configuration (pretrained, trainable_backbone_layers), not from
    the model's requires_grad flags, so a model rebuilt for evaluation (without COCO weights) is described as trained."""
    frozen = frozen_backbone_prefixes(pretrained, trainable_backbone_layers)

    def is_frozen(full_name):
        return any(full_name.startswith(f"backbone.body.{p}.") for p in frozen)

    names = {id(p): n for n, p in model.named_parameters()}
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
        params = list(module.parameters())
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if not is_frozen(names[id(p)]))
        new = "predictor" in name
        out[name] = {"params": total, "trainable_params": trainable,
                     "init": "random (new)" if new else ("COCO-pretrained" if pretrained else "random")}
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for n, p in model.named_parameters() if not is_frozen(n))
    return {
        "architecture": "Mask R-CNN, ResNet-50-FPN v2 (torchvision)",
        "weights": f"{WEIGHTS} (COCO val2017 box AP 47.4, mask AP 41.8)" if pretrained else None,
        "params_M": round(total / 1e6, 3),
        "trainable_params_M": round(trainable / 1e6, 3),
        "size_MB": round(model_size_mb(model), 1),
        "frozen_backbone_parts": frozen,
        "batchnorm": "ordinary BatchNorm2d (not frozen); statistics updated during training",
        "input": "list of 3 x 256 x 256 images in [0, 1] (normalised inside the model)",
        "output": "per image: boxes (N, 4), labels (N,), scores (N,), masks (N, 1, 256, 256) probabilities",
        "parts": out,
    }
