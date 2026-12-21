# Milestone 2 — Classifier architectures

Material for the **Network architectures** section of the Milestone 2 report: the three fine-tuned classifiers from
`M2_Classifiers.ipynb`. All three come from `timm` with `num_classes=37`, take a 3 × 224 × 224 image normalised with the
ImageNet mean/std, and output 37 breed logits. Sizes below are for a 224 × 224 input and were checked with `timm` 1.0.32.
The exact pretrained weight tags are written to `results/m2_model_info.json` by `M2_Classifiers_Extras.ipynb`, so check them there before the report is final.

## What is pretrained, frozen, fine-tuned and new (all three models)

| | ResNet-50 | Swin-Tiny | ConvNeXt-Tiny |
|---|---|---|---|
| timm name | `resnet50` | `swin_tiny_patch4_window7_224` | `convnext_tiny` |
| Pretrained weights (timm default) | `resnet50.a1_in1k` (ImageNet-1k) | `swin_tiny_patch4_window7_224.ms_in1k` (ImageNet-1k) | `convnext_tiny.in12k_ft_in1k` (ImageNet-12k, then fine-tuned on ImageNet-1k) |
| Parameters | 23.58 M | 27.55 M | 27.85 M |
| Pretrained part | everything except `fc` (23.51 M) | everything except `head.fc` (27.52 M) | everything except `head.fc` (27.82 M) |
| Frozen layers | none | none | none |
| Fine-tuned | all layers | all layers | all layers |
| New (random init) | `fc`: Linear 2048 → 37 (75,813 params) | `head.fc`: Linear 768 → 37 (28,453 params) | `head.fc`: Linear 768 → 37 (28,453 params) |
| Head attached | global average pool → Linear | final LayerNorm → global average pool → Linear | global average pool → LayerNorm (pretrained) → Linear |

No layer was frozen: the training code never sets `requires_grad=False`, and the optimiser gets `model.parameters()`.
Freezing nothing is allowed by the brief, but the report has to say so and give a reason, for example that one rule
(fine-tune everything at lr 1e-4) keeps the three models comparable. Note that TRAIN macro-F1 reaches 1.0 while VAL stays
around 0.94, so the report should not claim there was no overfitting; early stopping on VAL is what limits it.

The Milestone 1 frozen backbone was also `swin_tiny_patch4_window7_224.ms_in1k`. So the Swin-Tiny row of Table 2.1 is the same
network as the best K-NN, fine-tuned instead of frozen. That makes a direct comparison of fine-tuning against frozen features + K-NN.

## ResNet-50 (convolutional)

Bottleneck residual blocks (1×1 reduce → 3×3 → 1×1 expand, plus an identity or projection shortcut), BatchNorm + ReLU.

```mermaid
flowchart LR
    A["Input<br/>3×224×224"] --> B["Stem<br/>7×7 conv s2 + BN + ReLU<br/>3×3 max-pool s2<br/>64×56×56"]
    B --> C["Layer 1<br/>3 bottlenecks<br/>256×56×56"]
    C --> D["Layer 2<br/>4 bottlenecks, s2<br/>512×28×28"]
    D --> E["Layer 3<br/>6 bottlenecks, s2<br/>1024×14×14"]
    E --> F["Layer 4<br/>3 bottlenecks, s2<br/>2048×7×7"]
    F --> G["Global avg pool<br/>2048"]
    G --> H["NEW fc<br/>Linear 2048→37"]
    H --> I["37 logits"]
    style H fill:#ffe0b2,stroke:#e65100
```

## Swin-Tiny (transformer)

Self-attention inside non-overlapping 7 × 7 windows, with alternate blocks shifting the windows so information crosses
window borders. Patch merging halves the resolution and doubles the channels between stages, giving a CNN-like pyramid.

```mermaid
flowchart LR
    A["Input<br/>3×224×224"] --> B["Patch embed<br/>4×4 patches → 96<br/>56×56×96"]
    B --> C["Stage 1<br/>2 Swin blocks<br/>56×56×96"]
    C --> D["Patch merge + Stage 2<br/>2 blocks<br/>28×28×192"]
    D --> E["Patch merge + Stage 3<br/>6 blocks<br/>14×14×384"]
    E --> F["Patch merge + Stage 4<br/>2 blocks<br/>7×7×768"]
    F --> G["LayerNorm<br/>Global avg pool<br/>768"]
    G --> H["NEW head.fc<br/>Linear 768→37"]
    H --> I["37 logits"]
    style H fill:#ffe0b2,stroke:#e65100
```

Swin block: LayerNorm → (shifted-)window multi-head self-attention (3, 6, 12, 24 heads per stage) → residual → LayerNorm → MLP (4× expansion, GELU) → residual.
The tuned model adds stochastic depth (`drop_path_rate` from the search) on these residual branches.

## ConvNeXt-Tiny (convolutional, transformer-style design)

A ResNet redesigned with transformer choices: patchify stem, large 7 × 7 depthwise kernels, LayerNorm, GELU, inverted bottleneck and fewer activations.
It has the same stage widths and resolutions as Swin-Tiny, which makes it a fair convolution-vs-attention comparison.

```mermaid
flowchart LR
    A["Input<br/>3×224×224"] --> B["Stem<br/>4×4 conv s4 + LN<br/>96×56×56"]
    B --> C["Stage 1<br/>3 blocks<br/>96×56×56"]
    C --> D["Downsample + Stage 2<br/>3 blocks<br/>192×28×28"]
    D --> E["Downsample + Stage 3<br/>9 blocks<br/>384×14×14"]
    E --> F["Downsample + Stage 4<br/>3 blocks<br/>768×7×7"]
    F --> G["Global avg pool<br/>LayerNorm<br/>768"]
    G --> H["NEW head.fc<br/>Linear 768→37"]
    H --> I["37 logits"]
    style H fill:#ffe0b2,stroke:#e65100
```

ConvNeXt block: 7×7 depthwise conv → LayerNorm → 1×1 conv (expand 4×) → GELU → 1×1 conv (project back) → layer scale → residual.
Downsample: LayerNorm + 2×2 conv, stride 2.

## Shared training recipe (from `M2_Classifiers.ipynb`)

Same for all three, as the brief requires: TRAIN augmentation `RandomResizedCrop(224, scale 0.8–1.0)` + horizontal flip; VAL/TEST resize 256 → center crop 224;
cross-entropy; AdamW (lr 1e-4, weight decay 1e-4); cosine schedule over 15 epochs; batch 32; early stopping on VAL macro-F1, patience 5,
keeping the best-VAL checkpoint; one trial per model (the limit is 8).
