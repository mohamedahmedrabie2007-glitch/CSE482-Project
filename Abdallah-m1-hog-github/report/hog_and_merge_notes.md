# Milestone 1 — Family C (HOG & Pooled HOG) and Method 1 Final Merge

## 1. Implementation Overview
All gradient descriptors were implemented **from scratch** in [`src/hog_features.py`](../src/hog_features.py) using NumPy and allowed low-level primitives only (`cv2.cvtColor` for RGB-to-grayscale conversion, `cv2.filter2D` for 2D gradient convolution). Ready-made HOG functions such as `skimage.feature.hog` or `cv2.HOGDescriptor` are not used.

To guarantee row-for-row alignment with the Colour, LBP, and GLCM matrices (`m1-color-texture`), extraction uses the exact same split CSVs (`splits/train.csv`, `splits/val.csv`, `splits/test.csv`), resolution (`96x96`), and preprocessing (`resize_96x96` with `cv2.INTER_AREA`).

## 2. Parameter Justification
- **Cell size (`8 × 8` pixels):** On `96 × 96` pet images, `8 × 8` cells produce a `12 × 12` spatial grid (`144` cells). Smaller cells (`4 × 4`) yield `24 × 24` cells and inflate the descriptor to `19,044` dimensions (excessive memory and distance-concentration issues for k-NN), whereas larger cells (`16 × 16`) produce only `6 × 6` cells and blur fine breed-discriminative edge details such as ear shapes, muzzle contours, and whisker/fur textures.
- **Block size (`2 × 2` cells, stride 1 cell):** Overlapping `2 × 2` cell blocks (`11 × 11 = 121` blocks) provide local contrast normalisation across `16 × 16` pixel neighbourhoods while maintaining spatial continuity across cell boundaries via overlap. L2 normalisation with a small stabiliser ($\epsilon = 10^{-6}$) makes the descriptor invariant to uniform illumination changes and prevents division by zero on constant-intensity regions.
- **Orientation bins (`9` unsigned bins, `0°–180°`, `20°` per bin):** Unsigned orientations capture edge structure regardless of foreground/background polarity (e.g., dark fur on light background vs. light fur on dark background). Bilinear soft binning between adjacent bins reduces quantisation aliasing near bin boundaries.
- **Full HOG dimensionality:** `11 × 11 × (2 × 2 × 9) = 4,356` features (`Handcrafted_HOG`).
- **Pooling method (`Pooled HOG`, `180` features):** Because `4,356` dimensions can suffer from the curse of dimensionality in Euclidean/cosine k-NN, `extract_pooled_hog` applies **spatial pyramid mean pooling** over the L2-normalised `11 × 11 × 36` block grid across 5 regions: `global` + `2 × 2` quadrants (`top_left`, `top_right`, `bottom_left`, `bottom_right`), mirroring the 5-region spatial layout used in `extract_lbp`. Averaging within each region yields `5 × 36 = 180` features (`Handcrafted_Pooled_HOG`), achieving a **24.2× dimensionality reduction** while preserving both overall edge orientation statistics and coarse spatial layout.

## 3. Verification & Unit Tests
Unit tests in [`Tests/test_hog.py`](../Tests/test_hog.py) and [`Tests/test_merge_handcrafted.py`](../Tests/test_merge_handcrafted.py) verify:
1. **Constant-intensity safety:** Zero `NaN` or `Inf` values on constant `0`, `128`, and `255` RGB and grayscale images (all zeros output).
2. **Directional edge response:** Non-zero response on synthetic vertical and horizontal step edges, with dominant orientation bins peaking at bin `0` (`0°`) and bin `4` (`90°`), respectively.
3. **Dictionary alignment:** Exact length and schema match between `extract_hog` (`4,356`), `extract_pooled_hog` (`180`), and `features/dict_hog.json` (`4,536` entries).
4. **End-to-end merge:** Exact horizontal stacking order (`colour`, `lbp`, `glcm`, `hog`, `pooled_hog`), sequential re-indexing `0..4960`, and cost aggregation.

## 4. Visualisations & Extraction Cost (Table 1.5)
- [`results/fig_hog_examples.png`](../results/fig_hog_examples.png): Resized `96 × 96` sample pet images (`Abyssinian`, `american_bulldog`, `american_pit_bull_terrier`) alongside gradient magnitudes and rendered HOG cell orientation glyphs (`8 × 8` cells, `9` orientation bins).
- [`results/fig_hog_pooled_profiles.png`](../results/fig_hog_pooled_profiles.png): Regional (`Global`, `Top-Left`, `Top-Right`, `Bottom-Left`, `Bottom-Right`) orientation energy profiles produced by the `180`-d Pooled HOG descriptor across breeds.
- **Measured Extraction Cost & Memory (all 7,349 images at `96 × 96`, `float32`):**
  - **Colour + LBP + GLCM (teammate log, `results/cost_color_texture.json`):** `3.008 ms/image` (`22.106 s` total), `425` features (`90` colour + `295` LBP + `40` GLCM).
  - **HOG + Pooled HOG (`results/hog_cost.json`):** `0.927 ms/image` (`6.815 s` total), `4,536` features (`4,356` HOG + `180` Pooled HOG). Memory across all splits: `122.117 MB` (HOG) + `5.046 MB` (Pooled HOG) = `127.163 MB`.
  - **Combined Method 1 (`results/handcrafted_cost.json`):** `3.935 ms/image` (`28.921 s` total), `4,961` total features (`train`: `2944 × 4961` / `55.714 MB`, `val`: `736 × 4961` / `13.929 MB`, `test`: `3669 × 4961` / `69.435 MB`; total `139.078 MB`).
  - **Hardware:** `Windows AMD64 (Intel64 Family 6 Model 141 Stepping 1, GenuineIntel)`.
