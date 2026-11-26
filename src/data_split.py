import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
VAL_RATIO = 0.2

DATA_DIR = Path("data")
ANNOTATIONS_DIR = DATA_DIR / "annotations"
IMAGES_DIR = DATA_DIR / "images"
SPLITS_DIR = Path("splits")


def parse_annotation_file(filepath: Path):
    """Parse Oxford-IIIT Pet trainval.txt or test.txt."""
    records = []
    with filepath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            image_id = parts[0]
            class_id = int(parts[1])       # 1..37 in dataset
            label = class_id - 1           # 0..36 for ML/PyTorch
            breed = "_".join(image_id.split("_")[:-1])
            image_path = f"data/images/{image_id}.jpg"

            if not (IMAGES_DIR / f"{image_id}.jpg").exists():
                raise FileNotFoundError(f"Missing image: {image_path}")

            records.append({
                "image_id": image_id,
                "image_path": image_path,
                "label": label,
                "breed": breed,
            })
    return records


def stratified_split(records, val_ratio=0.2, seed=42):
    """Split records into train and val, stratified by label."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)

    train_records, val_records = [], []
    for label in sorted(by_label.keys()):
        group = by_label[label]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_ratio))
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    return train_records, val_records


def save_csv(records, filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "image_path", "label", "breed"])
        writer.writeheader()
        writer.writerows(records)


def main():
    trainval_records = parse_annotation_file(ANNOTATIONS_DIR / "trainval.txt")
    test_records = parse_annotation_file(ANNOTATIONS_DIR / "test.txt")

    train_records, val_records = stratified_split(
        trainval_records, val_ratio=VAL_RATIO, seed=SEED
    )

    save_csv(train_records, SPLITS_DIR / "train.csv")
    save_csv(val_records, SPLITS_DIR / "val.csv")
    save_csv(test_records, SPLITS_DIR / "test.csv")

    print(f"Saved splits to '{SPLITS_DIR}/' (seed={SEED}):")
    print(f"  TRAIN: {len(train_records)} images")
    print(f"  VAL:   {len(val_records)} images")
    print(f"  TEST:  {len(test_records)} images")
    print(f"  TOTAL: {len(train_records) + len(val_records) + len(test_records)} images")


if __name__ == "__main__":
    main()