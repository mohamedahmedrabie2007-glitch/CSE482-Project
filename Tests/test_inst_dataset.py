import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import tv_tensors
from inst_dataset import (
    PET_LABEL,
    PetInstanceDataset,
    build_transforms,
    collate_fn,
    find_data_root,
    mask_to_box,
    trimap_to_instance_mask,
)


def test_trimap_to_instance_mask():
    tri = np.array([[1, 2], [3, 2]], dtype=np.uint8)
    assert trimap_to_instance_mask(tri, merge_border=True).tolist() == [[True, False], [True, False]]
    assert trimap_to_instance_mask(tri, merge_border=False).tolist() == [[True, False], [False, False]]
    with pytest.raises(ValueError):
        trimap_to_instance_mask(np.array([[0, 1]]))


def test_mask_to_box_is_tight_xyxy():
    m = torch.zeros(10, 12, dtype=torch.bool)
    m[2:5, 3:9] = True                     # rows 2-4, columns 3-8
    assert mask_to_box(m).tolist() == [3.0, 2.0, 9.0, 5.0]
    with pytest.raises(ValueError):
        mask_to_box(torch.zeros(4, 4, dtype=torch.bool))


def test_flip_keeps_image_mask_and_box_aligned():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[100:150, 20:80] = 1               # pet on the left
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[mask == 1] = 255
    img, msk = build_transforms(train=True, flip_p=1.0)(
        tv_tensors.Image(torch.from_numpy(image).permute(2, 0, 1)), tv_tensors.Mask(torch.from_numpy(mask)[None]))
    assert img.dtype == torch.float32 and 0.0 <= img.min() and img.max() <= 1.0
    assert torch.equal(img.mean(dim=0) > 0.5, msk[0].bool())
    assert mask_to_box(msk[0].bool()).tolist() == [176.0, 100.0, 236.0, 150.0]   # 256-80, 256-20


def test_dataset_targets(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations" / "trimaps").mkdir(parents=True)
    tri = np.full((128, 192), 2, dtype=np.uint8)
    tri[32:96, 48:144] = 3
    tri[36:92, 52:140] = 1
    Image.fromarray(np.full((128, 192, 3), 90, dtype=np.uint8)).save(tmp_path / "images" / "dog_1.jpg")
    Image.fromarray(tri).save(tmp_path / "annotations" / "trimaps" / "dog_1.png")
    csv = tmp_path / "split.csv"
    pd.DataFrame({"image_id": ["dog_1", "dog_1"], "label": [0, 0], "breed": ["dog", "dog"]}).to_csv(csv, index=False)

    assert find_data_root([str(tmp_path / "missing"), str(tmp_path)]) == tmp_path
    merged = PetInstanceDataset(csv, tmp_path, merge_border=True)
    pet_only = PetInstanceDataset(csv, tmp_path, merge_border=False)
    img, t = merged[1]
    assert img.shape == (3, 256, 256)
    assert t["masks"].shape == (1, 256, 256) and t["masks"].dtype == torch.uint8
    assert set(torch.unique(t["masks"]).tolist()) == {0, 1}
    assert t["labels"].tolist() == [PET_LABEL] and t["boxes"].shape == (1, 4) and t["image_id"] == 1
    # the box covers exactly the mask, and the 2x / 1.33x resize keeps the box where it was scaled to
    assert torch.equal(t["boxes"][0], mask_to_box(t["masks"][0].bool()))
    assert t["boxes"][0].tolist() == [64.0, 64.0, 192.0, 192.0]
    assert pet_only[0][1]["masks"].sum() < t["masks"].sum()
    imgs, targets = collate_fn([merged[0], merged[1]])
    assert len(imgs) == 2 and len(targets) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
