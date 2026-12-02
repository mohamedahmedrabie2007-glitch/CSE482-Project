import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
from color_texture import extract_colour, extract_lbp, extract_glcm, build_feature_dict


def test_all():
    fake_img = np.full((96, 96, 3), 128, dtype=np.uint8)
    c = extract_colour(fake_img)
    l = extract_lbp(fake_img)
    g = extract_glcm(fake_img)

    assert c.shape == (90,)
    assert l.shape == (295,)
    assert g.shape == (40,)
    assert np.isfinite(c).all() and np.isfinite(l).all() and np.isfinite(g).all()
    assert len(build_feature_dict(96)) == 425
    print("Test passed! Everything works.")


if __name__ == "__main__":
    test_all()