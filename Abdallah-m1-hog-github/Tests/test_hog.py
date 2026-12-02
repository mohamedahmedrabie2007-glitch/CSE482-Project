import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
from hog_features import (
    build_hog_feature_dict,
    compute_hog_blocks,
    extract_hog,
    extract_hog_pair,
    extract_pooled_hog,
)


def test_constant_intensity_no_nan_inf():
    for val in (0, 128, 255):
        const_rgb = np.full((96, 96, 3), val, dtype=np.uint8)
        const_gray = np.full((96, 96), val, dtype=np.uint8)
        for img in (const_rgb, const_gray):
            hog = extract_hog(img)
            pooled = extract_pooled_hog(img)
            assert hog.ndim == 1 and hog.dtype == np.float32
            assert pooled.ndim == 1 and pooled.dtype == np.float32
            assert np.isfinite(hog).all(), f"Non-finite values in HOG for constant={val}"
            assert np.isfinite(pooled).all(), f"Non-finite values in Pooled HOG for constant={val}"
            assert np.allclose(hog, 0.0), "Constant image should produce zero gradients"
            assert np.allclose(pooled, 0.0), "Constant image should produce zero pooled HOG"


def test_synthetic_edge_response():
    # Vertical step edge: strong horizontal gradient gx -> orientation near 0 deg (bin 0)
    vert_edge = np.zeros((96, 96, 3), dtype=np.uint8)
    vert_edge[:, 48:] = 255

    # Horizontal step edge: strong vertical gradient gy -> orientation near 90 deg (bin 4)
    horiz_edge = np.zeros((96, 96, 3), dtype=np.uint8)
    horiz_edge[48:, :] = 255

    hog_v, pooled_v = extract_hog_pair(vert_edge)
    hog_h, pooled_h = extract_hog_pair(horiz_edge)

    assert np.isfinite(hog_v).all() and np.isfinite(pooled_v).all()
    assert np.isfinite(hog_h).all() and np.isfinite(pooled_h).all()
    assert np.linalg.norm(hog_v) > 0.0
    assert np.linalg.norm(pooled_v) > 0.0
    assert np.linalg.norm(hog_h) > 0.0
    assert np.linalg.norm(pooled_h) > 0.0
    assert not np.allclose(hog_v, hog_h), "Vertical and horizontal edges must differ"

    _, cell_hists_v = compute_hog_blocks(vert_edge)
    _, cell_hists_h = compute_hog_blocks(horiz_edge)
    # Sum across spatial cells to check dominant orientation bin
    dom_bin_v = int(np.argmax(cell_hists_v.sum(axis=(0, 1))))
    dom_bin_h = int(np.argmax(cell_hists_h.sum(axis=(0, 1))))
    assert dom_bin_v == 0, f"Expected vertical edge dominant bin 0 (0 deg), got {dom_bin_v}"
    assert dom_bin_h == 4, f"Expected horizontal edge dominant bin 4 (90 deg), got {dom_bin_h}"


def test_dimensions_and_dict_match():
    img = np.random.default_rng(42).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    hog = extract_hog(img)
    pooled = extract_pooled_hog(img)
    hog_pair, pooled_pair = extract_hog_pair(img)

    assert np.allclose(hog, hog_pair)
    assert np.allclose(pooled, pooled_pair)
    assert hog.shape == (4356,)
    assert pooled.shape == (180,)
    assert pooled.shape[0] < hog.shape[0]

    hog_dict = build_hog_feature_dict(size=96, prep="resize_96x96")
    assert len(hog_dict) == hog.shape[0] + pooled.shape[0]

    required_keys = {"index", "name", "method", "how_computed", "preprocessing", "resolution"}
    for idx, entry in enumerate(hog_dict):
        assert set(entry.keys()) == required_keys
        assert entry["index"] == idx
        assert entry["resolution"] == "96x96"
        assert entry["preprocessing"] == "resize_96x96"

    assert hog_dict[0]["name"] == "hog_0"
    assert hog_dict[0]["method"] == "Handcrafted_HOG"
    assert hog_dict[4355]["name"] == "hog_4355"
    assert hog_dict[4356]["name"] == "pooled_hog_0"
    assert hog_dict[4356]["method"] == "Handcrafted_Pooled_HOG"
    assert hog_dict[-1]["name"] == "pooled_hog_179"


if __name__ == "__main__":
    test_constant_intensity_no_nan_inf()
    test_synthetic_edge_response()
    test_dimensions_and_dict_match()
    print("All HOG tests passed!")
