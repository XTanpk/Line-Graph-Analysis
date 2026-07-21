import numpy as np


def test_mask_image_regions_whitens_only_inset_area():
    from plextract.local.lineformer import _mask_image_regions

    image = np.zeros((20, 30, 3), dtype=np.uint8)
    masked = _mask_image_regions(image, [[10, 5, 20, 15, 0.9]])

    assert np.all(masked[5:15, 10:20] == 255)
    assert np.all(masked[0:2, 0:2] == 0)
    assert np.all(image == 0)
