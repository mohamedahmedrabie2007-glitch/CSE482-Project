# Milestone 2 — Semantic Segmentation (Person 2: Abdallah)

Metrics, evaluation, visualization, hyperparameter tuning, and Table 2.2 results for the **Oxford-IIIT Pet** semantic segmentation task (`CSE480 / CSE482` Milestone 2), using **U-Net (ResNet34, ImageNet)** trained with pixel-wise Cross-Entropy Loss on the unchanged Milestone 1 splits (**2,944** train / **736** val / **3,669** test).

## Where the files are

```text
src/seg_data.py, seg_model.py, seg_train.py   # dataset, U-Net, training loop (Person 1)
src/seg_metrics.py                            # mIoU, per-class IoU, pixel accuracy, contract checks
src/seg_viz.py                                # colormap, prediction grids, curves, Table 2.2 writers
src/seg_eval.py                               # checkpoint eval, timing, single-TEST guard, .npz export
src/seg_tune.py                               # LR tuning loop on VAL + optional single TEST eval
src/make_semantic_pet_iou.py                  # test_predictions.npz -> results/seg_test_per_image_pet_iou.csv
Tests/test_seg_metrics.py                     # 10 synthetic unit tests
M2_Semantic_Segmentation_Person2.ipynb        # Colab notebook
results/segmentation/                         # Table 2.2, curves, prediction grids, one folder per run
    seg_lr1e-04_ep15/                         # winning run (VAL + single TEST + test_predictions.npz)
```

## Table 2.2 — Results Summary (Tesla T4, `seed=42`, `batch_size=16`, `patience=4`)

### Hyperparameter Tuning on `VAL` (736 images)

| Run | LR | Best Epoch | mIoU | Pet IoU | Bg IoU | Border IoU | Pixel Acc | Train Time | Infer Time | Best VAL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `seg_lr1e-04_ep15` | `1e-4` | 7 | **0.8005** | **0.8872** | **0.9407** | **0.5737** | **0.9346** | 597.0 s | 2.90 s (3.94 ms/img) | **Yes** |
| `seg_lr3e-04_ep15` | `3e-4` | 5 | 0.7794 | 0.8638 | 0.9267 | 0.5478 | 0.9231 | 492.8 s | 2.88 s (3.91 ms/img) | No |
| `seg_lr1e-03_ep15` | `1e-3` | 8 | 0.7598 | 0.8481 | 0.9173 | 0.5141 | 0.9164 | 657.3 s | 3.50 s (4.76 ms/img) | No |

### Final Single `TEST` Evaluation (3,669 images — Winner: `seg_lr1e-04_ep15`)

| Split | mIoU | Pet IoU | Bg IoU | Border IoU | Pixel Acc | Inference Time |
| --- | --- | --- | --- | --- | --- | --- |
| **TEST** | **0.8027** | **0.8821** | **0.9383** | **0.5878** | **0.9327** | **14.62 s (3.98 ms/img)** |

## Instance Segmentation Handoff

`results/segmentation/seg_lr1e-04_ep15/test_predictions.npz` contains `preds` `(3669, 256, 256)`, `targets` `(3669, 256, 256)`, `per_image_pet_iou` `(3669,)` (mean `0.8670`), and `image_ids` `(3669,)` for comparing pet-class IoU against Mask R-CNN on the exact same `TEST` images.

## Quick Verification (no GPU needed)

```powershell
python -m pytest Tests/test_seg_metrics.py -q
```
