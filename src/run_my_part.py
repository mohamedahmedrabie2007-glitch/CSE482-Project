import csv
import json
import os
import time
import cv2
import numpy as np
from color_texture import extract_colour, extract_lbp, extract_glcm, build_feature_dict
from preprocessing import gaussian_filter


def load_split_csv(csv_path):
    """Reads splits/train.csv, val.csv, or test.csv."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main(size=96, prep_fn=None, prep_desc="resize_96x96"):
    os.makedirs("features", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    total_sec = 0.0
    total_imgs = 0

    for split_name in ("train", "val", "test"):
        rows = load_split_csv(f"splits/{split_name}.csv")
        col_list, lbp_list, glcm_list, labels = [], [], [], []

        for row in rows:
            bgr = cv2.imread(row["image_path"])
            if bgr is None:
                raise FileNotFoundError(
                    f"Could not read {row['image_path']}. Make sure the dataset images are inside data/images/."
                )

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

            if prep_fn is not None:
                rgb = prep_fn(rgb)
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

            t0 = time.perf_counter()
            col_list.append(extract_colour(rgb))
            lbp_list.append(extract_lbp(gray))
            glcm_list.append(extract_glcm(gray))
            total_sec += time.perf_counter() - t0
            total_imgs += 1

            labels.append(int(row["label"]))

        np.save(f"features/{split_name}_colour.npy", np.vstack(col_list))
        np.save(f"features/{split_name}_lbp.npy", np.vstack(lbp_list))
        np.save(f"features/{split_name}_glcm.npy", np.vstack(glcm_list))
        np.save(f"features/{split_name}_labels.npy", np.array(labels, dtype=np.int64))
        print(f"Saved {split_name}: {len(labels)} images")

    with open("features/dict_color_texture.json", "w", encoding="utf-8") as f:
        json.dump(build_feature_dict(size=size, prep=prep_desc), f, indent=2)

    cost = {
        "part": "color_texture",
        "total_images": total_imgs,
        "total_sec": round(total_sec, 3),
        "ms_per_image": round((total_sec / max(1, total_imgs)) * 1000, 3),
        "dims": {"colour": 90, "lbp": 295, "glcm": 40},
        "resolution": f"{size}x{size}",
        "preprocessing": prep_desc,
    }
    with open("results/cost_color_texture.json", "w", encoding="utf-8") as f:
        json.dump(cost, f, indent=2)
    print("Done!", cost)


if __name__ == "__main__":
    main(
        size=96,
        prep_fn=lambda im: gaussian_filter(im, k=3, sigma=1.0),
        prep_desc="resize_96x96+gaussian_k3_sigma1.0",
    )  