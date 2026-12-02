import csv
import os
import cv2
import matplotlib.pyplot as plt
from color_texture import extract_colour, extract_lbp, extract_glcm, compute_lbp_image


def main(size=96):
    os.makedirs("results", exist_ok=True)

    # Pick 3 different breeds from splits/train.csv
    samples = {}
    with open("splits/train.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            breed = row["breed"]
            if breed not in samples and os.path.exists(row["image_path"]):
                samples[breed] = row["image_path"]
            if len(samples) == 3:
                break

    if not samples:
        raise FileNotFoundError("No images found in data/images/.")

    # Figure 1: Colour & LBP histograms + GLCM stats for 3 breeds
    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 9))
    glcm_names = ["Contrast", "Homog.", "Energy", "Corr.", "Entropy"]

    for row_idx, (breed, img_path) in enumerate(samples.items()):
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        c_vec = extract_colour(rgb)
        l_vec = extract_lbp(gray)
        g_vec = extract_glcm(gray)[:5]  # distance=1, angle=0 deg

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(breed)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].bar(range(18), c_vec[-18:], color="orange")
        axes[row_idx, 1].set_title("Hue Histogram (18 bins)")

        axes[row_idx, 2].bar(range(59), l_vec[:59], color="steelblue")
        axes[row_idx, 2].set_title("Global Uniform LBP (59 bins)")

        axes[row_idx, 3].bar(glcm_names, g_vec, color="seagreen")
        axes[row_idx, 3].set_title("GLCM Stats (d=1, 0 deg)")
        axes[row_idx, 3].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig("results/fig_color_lbp_glcm_breeds.png", dpi=200)
    plt.close()
    # Figure 2: Example images + their Uniform LBP maps
    fig, axes = plt.subplots(2, len(samples), figsize=(10, 6))
    for col_idx, (breed, img_path) in enumerate(samples.items()):
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        lbp_map = compute_lbp_image(rgb)

        axes[0, col_idx].imshow(rgb)
        axes[0, col_idx].set_title(breed)
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(lbp_map, cmap="gray")
        axes[1, col_idx].set_title("Uniform LBP Map")
        axes[1, col_idx].axis("off")

    plt.tight_layout()
    plt.savefig("results/fig_lbp_examples.png", dpi=200)
    plt.close()
    print("Saved plots to results/")


if __name__ == "__main__":
    main()