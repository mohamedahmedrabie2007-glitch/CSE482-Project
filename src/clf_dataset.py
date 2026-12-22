"""Oxford-IIIT Pet breed-classification dataset for M2_Classifiers_Extras.ipynb.

It lives in a module, not in the notebook, because Windows starts DataLoader workers as new processes
that cannot import a class defined in a notebook cell.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


def find_image_dir(candidates=("data/oxford-iiit-pet/images", "data/images")):
    """First existing image folder: torchvision's download (Colab), then the Milestone 1 layout. None if neither exists."""
    return next((c for c in candidates if Path(c).is_dir()), None)


class PetDataset(Dataset):
    """(image, breed label) pairs for the rows of one split CSV."""

    def __init__(self, csv_path, img_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self.img_dir / f"{row['image_id']}.jpg").convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])
