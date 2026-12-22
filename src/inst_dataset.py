"""Oxford-IIIT Pet targets for Mask R-CNN instance segmentation (Milestone 2, section 3).

Each image has one annotated pet, so each image gets exactly one instance of class 1 ("pet");
class 0 is the background class that torchvision's Mask R-CNN expects.

Targets are built from the trimap (1 = pet, 2 = background, 3 = border):
    instance mask = pet pixels, plus the border pixels when merge_border=True (the default)
    bounding box  = tightest box around the instance mask, [x_min, y_min, x_max + 1, y_max + 1] (xyxy, pixels)
Why merge the border: the border band is the uncertain strip along the pet's outline (fur, blur); the true
edge lies inside it, so pet + border covers the whole animal, while pet alone cuts off its outline.

Images and masks are resized to 256 x 256 (bilinear for the image, nearest-neighbour for the mask), the same
grid as the semantic model, so the TEST pet IoU of the two models is compared pixel for pixel.
Images are returned as float in [0, 1] and are NOT ImageNet-normalised: Mask R-CNN normalises internally
(GeneralizedRCNNTransform).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

IMAGE_SIZE = 256
NUM_CLASSES = 2          # background + pet
PET_LABEL = 1


def find_data_root(candidates=("data/oxford-iiit-pet", "data")) -> Path:
    """Return the first folder that holds both ``images/`` and ``annotations/trimaps/``.

    ``data`` is the layout of the manually extracted archives used in Milestone 1;
    ``data/oxford-iiit-pet`` is where torchvision's download puts the dataset (e.g. on Colab).
    """
    for c in candidates:
        root = Path(c)
        if (root / "images").is_dir() and (root / "annotations" / "trimaps").is_dir():
            return root
    raise FileNotFoundError(
        f"No Oxford-IIIT Pet folder with images/ and annotations/trimaps/ found in {list(candidates)}. "
        "Download it with torchvision.datasets.OxfordIIITPet(root='data', target_types='segmentation', download=True)."
    )


def trimap_to_instance_mask(trimap: np.ndarray, merge_border: bool = True) -> np.ndarray:
    """Boolean pet mask from a trimap with values {1, 2, 3}. Raises on any other value."""
    trimap = np.asarray(trimap)
    values = np.unique(trimap)
    if not np.isin(values, (1, 2, 3)).all():
        raise ValueError(f"Unexpected trimap values {values.tolist()}; expected only 1, 2, 3.")
    return (trimap == 1) | (trimap == 3) if merge_border else (trimap == 1)


def mask_to_box(mask: torch.Tensor) -> torch.Tensor:
    """Tight xyxy box (float32, shape (4,)) around the True pixels of a (H, W) mask."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if ys.numel() == 0:
        raise ValueError("Empty instance mask: cannot build a bounding box")
    return torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).to(torch.float32)


def build_transforms(train: bool, size: int = IMAGE_SIZE, flip_p: float = 0.5) -> v2.Compose:
    """Joint image + mask transform: resize (nearest for the mask), random horizontal flip on TRAIN,
    image scaled to float [0, 1]. The box is computed afterwards from the transformed mask."""
    ops = [v2.Resize((size, size), antialias=True)]
    if train and flip_p > 0:
        ops.append(v2.RandomHorizontalFlip(p=flip_p))
    ops.append(v2.ToDtype({tv_tensors.Image: torch.float32, tv_tensors.Mask: torch.uint8, "others": None}, scale=True))
    return v2.Compose(ops)


class PetInstanceDataset(Dataset):
    """Images and Mask R-CNN targets for the image ids in one split CSV (``image_id`` column).

    ``__getitem__`` returns ``(image, target)``: a float tensor (3, size, size) in [0, 1] and a dict with
    ``boxes`` (1, 4) float32 xyxy, ``labels`` (1,) int64 = 1, ``masks`` (1, size, size) uint8,
    ``image_id`` (int), ``area`` (1,) and ``iscrowd`` (1,). Items follow the CSV row order.
    """

    def __init__(self, split_csv, data_root, train: bool = False, size: int = IMAGE_SIZE,
                 merge_border: bool = True, transform=None):
        self.df = pd.read_csv(split_csv)
        self.ids = self.df["image_id"].astype(str).tolist()
        self.images_dir = Path(data_root) / "images"
        self.trimaps_dir = Path(data_root) / "annotations" / "trimaps"
        self.size = size
        self.merge_border = merge_border
        self.transform = transform if transform is not None else build_transforms(train, size)

    def __len__(self):
        return len(self.ids)

    def load_raw(self, idx):
        """Original-size image (H, W, 3 uint8) and boolean instance mask (H, W), no transform."""
        image_id = self.ids[idx]
        image = np.asarray(Image.open(self.images_dir / f"{image_id}.jpg").convert("RGB"))
        mask = trimap_to_instance_mask(np.asarray(Image.open(self.trimaps_dir / f"{image_id}.png")), self.merge_border)
        if mask.shape != image.shape[:2]:
            raise ValueError(f"{image_id}: image {image.shape[:2]} and trimap {mask.shape} sizes differ")
        return image, mask

    def __getitem__(self, idx):
        image, mask = self.load_raw(idx)
        img = tv_tensors.Image(torch.from_numpy(image.copy()).permute(2, 0, 1))
        msk = tv_tensors.Mask(torch.from_numpy(mask.astype(np.uint8))[None])     # (1, H, W)
        img, msk = self.transform(img, msk)
        msk = msk.as_subclass(torch.Tensor)
        if msk[0].any():
            box = mask_to_box(msk[0].bool())
            target = {
                "boxes": box[None],
                "labels": torch.tensor([PET_LABEL], dtype=torch.int64),
                "masks": msk,
                "image_id": idx,
                "area": msk.sum(dim=(1, 2)).to(torch.float32),
                "iscrowd": torch.zeros(1, dtype=torch.int64),
            }
        else:
            h, w = msk.shape[1], msk.shape[2]
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, h, w), dtype=torch.uint8),
                "image_id": idx,
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.int64),
            }
        return img.as_subclass(torch.Tensor), target


def collate_fn(batch):
    """Detection models take lists of images and targets, not stacked tensors."""
    return tuple(zip(*batch))
