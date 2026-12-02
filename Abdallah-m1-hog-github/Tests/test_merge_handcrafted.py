import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import merge_handcrafted as mh


def test_merge_handcrafted_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("features", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    rng = np.random.default_rng(7)
    split_counts = {"train": 5, "val": 3, "test": 4}
    dims = {"colour": 90, "lbp": 295, "glcm": 40, "hog": 4356, "pooled_hog": 180}

    for split, n in split_counts.items():
        for family, d in dims.items():
            mat = rng.random((n, d), dtype=np.float32)
            np.save(f"features/{split}_{family}.npy", mat)
        np.save(f"features/{split}_labels.npy", np.arange(n, dtype=np.int64))

    dict_ct = [
        {
            "index": i,
            "name": f"ct_{i}",
            "method": "Handcrafted_CT",
            "how_computed": "test",
            "preprocessing": "resize_96x96",
            "resolution": "96x96",
        }
        for i in range(425)
    ]
    dict_hog = [
        {
            "index": i,
            "name": f"hog_{i}" if i < 4356 else f"pooled_hog_{i - 4356}",
            "method": "Handcrafted_HOG" if i < 4356 else "Handcrafted_Pooled_HOG",
            "how_computed": "test",
            "preprocessing": "resize_96x96",
            "resolution": "96x96",
        }
        for i in range(4356 + 180)
    ]

    with open("features/dict_color_texture.json", "w", encoding="utf-8") as f:
        json.dump(dict_ct, f)
    with open("features/dict_hog.json", "w", encoding="utf-8") as f:
        json.dump(dict_hog, f)

    with open("results/cost_color_texture.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "part": "color_texture",
                "total_images": 12,
                "total_sec": 0.1,
                "ms_per_image": 3.0,
                "dims": {"colour": 90, "lbp": 295, "glcm": 40},
                "resolution": "96x96",
                "preprocessing": "resize_96x96",
            },
            f,
        )
    with open("results/hog_cost.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "part": "hog",
                "total_images": 12,
                "total_sec": 0.05,
                "ms_per_image": 1.2,
                "dims": {"hog": 4356, "pooled_hog": 180},
                "resolution": "96x96",
                "preprocessing": "resize_96x96",
                "hardware": "test-cpu",
            },
            f,
        )

    mh.main()

    expected_cols = sum(dims.values())
    for split, n in split_counts.items():
        merged = np.load(f"features/{split}_handcrafted.npy")
        assert merged.shape == (n, expected_cols)
        assert merged.dtype == np.float32
        assert np.isfinite(merged).all()
        # Verify exact horizontal concatenation order
        col_end = dims["colour"]
        assert np.allclose(merged[:, :col_end], np.load(f"features/{split}_colour.npy"))
        assert np.allclose(merged[:, -dims["pooled_hog"] :], np.load(f"features/{split}_pooled_hog.npy"))

    with open("features/handcrafted_feature_dictionary.json", "r", encoding="utf-8") as f:
        merged_dict = json.load(f)
    assert len(merged_dict) == expected_cols
    assert [d["index"] for d in merged_dict] == list(range(expected_cols))
    assert merged_dict[0]["name"] == "ct_0"
    assert merged_dict[425]["name"] == "hog_0"
    assert merged_dict[-1]["name"] == "pooled_hog_179"

    with open("results/handcrafted_cost.json", "r", encoding="utf-8") as f:
        merged_cost = json.load(f)
    assert merged_cost["total_ms_per_image"] == 4.2
    assert merged_cost["total_features"] == expected_cols
