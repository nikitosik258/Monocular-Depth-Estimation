import cv2
import numpy as np
import pytest

from scripts.video_demo import color_depth, crop_four_three


def test_center_crop_preserves_center_and_four_three():
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    frame[:, 20:140] = 123
    result = crop_four_three(frame)
    assert result.shape == (90, 120, 3)
    assert (result == 123).all()


def test_depth_uses_fixed_scale_and_rejects_bad_predictions():
    depth = np.full((480, 640), 5, dtype=np.float32)
    result = color_depth(depth)
    expected = cv2.applyColorMap(np.array([[128]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0, 0]
    np.testing.assert_array_equal(result[100, 100], expected)
    depth[0, 0] = np.nan
    with pytest.raises(ValueError):
        color_depth(depth)
