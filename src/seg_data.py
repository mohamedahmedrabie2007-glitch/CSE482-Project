"""Oxford-IIIT Pet segmentation dataset.
Classes: 0=pet, 1=background, 2=border.
"""

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


REPO = Path(__file__).resolve().parents[1]

IMG_DIR = REPO / "data/images"
MASK_DIR = REPO / "data/annotations/trimaps"

SIZE = 256

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = ["pet", "background", "border"]


class PetSegDataset(torch.utils.data.Dataset):

    def __init__(self, split, augment=False):

        if split not in ["train", "val", "test"]:
            raise ValueError("split must be train, val, or test")

        df = pd.read_csv(REPO / "splits" / f"{split}.csv")

        self.split = split
        self.augment = augment

        self.names = [Path(str(i)).stem for i in df["image_id"]]

        missing = [
            n for n in self.names
            if not (IMG_DIR / f"{n}.jpg").exists()
            or not (MASK_DIR / f"{n}.png").exists()
        ]

        if missing:
            raise FileNotFoundError(
                f"{split}: {len(missing)} missing files. "
                f"Examples: {missing[:3]}"
            )

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):

        name = self.names[i]

        img_path = IMG_DIR / f"{name}.jpg"
        mask_path = MASK_DIR / f"{name}.png"

        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(
            img, (SIZE, SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask, (SIZE, SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # Original trimap values: 1, 2, 3
        # Training IDs: 0, 1, 2
        mask = mask.astype(np.int64) - 1

        if not np.isin(mask, [0, 1, 2]).all():
            raise ValueError(f"Invalid mask labels in {name}")

        # Apply identical horizontal flip to image and mask
        if self.augment and random.random() < 0.5:
            img = img[:, ::-1]
            mask = mask[:, ::-1]

        # ImageNet normalization
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD

        img = torch.from_numpy(img.transpose(2, 0, 1).copy())
        mask = torch.from_numpy(mask.copy())

        return img, mask


def denormalize(x):
    """Convert normalized image tensor back to uint8 RGB."""
    img = x.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
