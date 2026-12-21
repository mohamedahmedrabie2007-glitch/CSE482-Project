# Handover: Milestone 2 instance segmentation (Mask R-CNN)

From Seif. The code is written and tested, but the full training run hasn't been done yet. Please run it on Colab and push the results back.
This covers Milestone 2, section 3 of the brief, and Table 2.3.

## What you need to do

1. `git pull`. You should get the files listed under "What's in the repo".
2. Open `M2_Instance_Segmentation.ipynb` in Colab:
   https://colab.research.google.com/github/mohamedahmedrabie2007-glitch/CSE482-Project/blob/main/M2_Instance_Segmentation.ipynb
3. **Runtime → Change runtime type → GPU** (L4 or A100). Then **Runtime → Run all**.
4. Approve the Google Drive prompt. Checkpoints are saved to `MyDrive/CSE482_checkpoints/instseg/`.
5. When it finishes, the last cell downloads `instance_segmentation_results.zip`. Unzip it into the repo's `results/` folder, then commit and push.
6. Message me the Table 2.3 numbers (printed in section 4), or anything that looked wrong.

On first run, cell 0 clones the repo into the Colab session, installs `torchmetrics` and `pycocotools`, and downloads the dataset.
The COCO Mask R-CNN weights (about 180 MB) download when training starts.

> The notebook clones the **default branch** (`main`). If these files were pushed to another branch, run
> `!git -C /content/CSE482-Project checkout <branch>` after cell 0. If the session already has an older clone,
> run `!git -C /content/CSE482-Project pull`.

Optional sanity check before the long run (takes under a minute, after cell 0):
```
!python -m pytest Tests/test_inst_dataset.py Tests/test_inst_metrics_and_model.py -q
```
Expected: `7 passed`.

## What the notebook does

| Section | What happens | Time |
|---|---|---|
| 1 | Loads the Milestone 1 splits (2944 / 736 / 3669) and draws example targets | short |
| 2 | Trains one Mask R-CNN per learning rate (0.005, 0.01, 0.02), up to 15 epochs each, with early stopping on VAL mask AP | almost all of the run |
| 3 | Training and validation curves, VAL AP against learning rate | short |
| 4 | Picks the learning rate and epoch on VAL, evaluates TEST **once**, writes Table 2.3 and per-image TEST IoU | a few minutes |
| 5 | Prediction figure: best, median and worst TEST images | short |
| 6 | Pet IoU comparison with the semantic model (only if its per-image file exists; see below) | short |
| 7 | Zips the outputs and downloads them | short |

Every epoch prints a line with its duration, so after epoch 1 you can estimate the total (at most 3 × 15 epochs, usually fewer because of early stopping).

**If Colab disconnects:** run all again. Finished learning-rate runs are reloaded from Drive, not retrained. Only the run that was in progress starts over.

## What comes out (in `results/`)

| File | Content |
|---|---|
| `table_2_3_instance_segmentation.csv` | Table 2.3: every learning rate tried on VAL, then the chosen model on VAL and TEST; box AP and mask AP at 0.5 and 0.5:0.95; inference time |
| `inst_trials.csv` | One row per learning rate: best epoch, epochs run, VAL APs, training time |
| `inst_test_per_image_pet_iou.csv` | Pet IoU of the top detection for every TEST image (used for the semantic comparison) |
| `inst_model_info.json` | Architecture facts for the report: parameters per part, frozen layers, weights, chosen settings, hardware |
| `fig_inst_examples.png`, `fig_inst_curves.png`, `fig_inst_val_vs_lr.png`, `fig_inst_predictions.png` | Required figures |
| `table_inst_vs_semantic_pet_iou.csv`, `inst_vs_semantic_per_image.csv`, `fig_inst_vs_semantic*.png` | Only if the semantic results exist (section 6) |

## Please don't change these without telling me

They are decisions already made for the report, and the comparison with the semantic model depends on them.

- `MERGE_BORDER = True`: the trimap's border pixels are part of the pet mask. The brief requires us to state this.
- `IMAGE_SIZE = 256`: the same grid as the semantic model, so pet IoU is compared pixel for pixel.
- `LRS`, `MAX_EPOCHS`, `PATIENCE`, `SEED`, and the split files.

You can safely change:
- `BATCH_SIZE`: only if you run out of memory. Then set it to 4 **and** halve every value in `LRS`.
- `NUM_WORKERS`.

If a learning rate makes the loss go to NaN, the notebook records that run as "diverged" and carries on with the others. That is a valid result for the table.

## Comparison with the semantic model (section 6)

The brief asks us to compare Mask R-CNN's pet IoU with the semantic model on the same TEST images.
Section 6 reads `results/seg_test_per_image_pet_iou.csv`, which needs:

- one row per TEST image, with an `image_id` column matching `splits/test.csv`;
- a column `pet_plus_border_iou`: the semantic model's pet IoU at 256 × 256, where predicted pet = pixels predicted as pet **or** border, and true pet = trimap pet **or** border.

If the file isn't there when you run, section 6 prints a message and the rest is unaffected.
To add the comparison later without retraining, run sections 0, 1 and 2 (finished runs are reloaded), then 4 and 6.

## What's in the repo

| File | Role |
|---|---|
| `M2_Instance_Segmentation.ipynb` | The notebook to run |
| `src/inst_dataset.py` | Trimap → one "pet" instance per image (mask + tight box), 256 × 256, flip augmentation |
| `src/inst_model.py` | torchvision `maskrcnn_resnet50_fpn_v2`, COCO weights, new 2-class box and mask predictors |
| `src/inst_train.py` | Hand-written training and evaluation loops (SGD + warm-up + cosine, early stopping on VAL mask AP) |
| `src/inst_metrics.py` | Box and mask AP (torchmetrics with the pycocotools backend), per-image pet IoU |
| `Tests/test_inst_dataset.py`, `Tests/test_inst_metrics_and_model.py` | 7 unit tests |

## Already tested

- Unit tests pass. They cover target building, box from mask, flip alignment, AP on known cases, and a Mask R-CNN forward pass.
- The loader reads the real Oxford images and trimaps correctly.
- The whole notebook ran end to end on a small synthetic dataset, including resuming, a diverging learning rate, and the semantic comparison.
- **Not tested:** a full run on the real data with GPU and COCO weights. That's this run.
