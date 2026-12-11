import cv2
import numpy as np
import pytest
import torch

from src.transforms import DepthTransform, RGB_RESOLUTIONS, depth_valid_mask, resize_prediction, resize_rgb


def test_mask_and_threshold():
    values = np.array([np.nan, np.inf, -np.inf, -1, 0, 0.001, 10, 10.001], np.float32)
    assert depth_valid_mask(values).tolist() == [False, False, False, False, False, True, True, False]


@pytest.mark.parametrize('size', RGB_RESOLUTIONS)
def test_resolution_and_reference_unchanged(size):
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    depth = rng.random((480, 640), dtype=np.float32) * 10
    depth[0, 0] = np.nan
    mask = depth_valid_mask(depth)
    original_depth, original_mask = depth.copy(), mask.copy()
    out, actual_depth, actual_mask = DepthTransform(size, training=False)(rgb, depth, mask)
    assert out.shape == (3, size[1], size[0]) and out.dtype == torch.uint8
    expected = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size != (640, 480) else rgb
    assert np.array_equal(out.permute(1, 2, 0).numpy(), expected)
    np.testing.assert_array_equal(actual_depth[0].numpy(), original_depth)
    np.testing.assert_array_equal(actual_mask[0].numpy(), original_mask)
    np.testing.assert_array_equal(depth, original_depth)
    np.testing.assert_array_equal(mask, original_mask)


def test_flip_is_synchronous_and_not_applied_in_eval():
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[50, 20] = [5, 11, 23]
    depth = np.ones((480, 640), dtype=np.float32)
    depth[50, 20] = 4
    mask = np.ones((480, 640), dtype=np.bool_)
    mask[50, 20] = False
    image, gt, valid = DepthTransform(training=True, flip_probability=1)(rgb, depth, mask)
    assert image[:, 50, 619].tolist() == [5, 11, 23]
    assert gt[0, 50, 619] == 4 and not valid[0, 50, 619]
    image, gt, valid = DepthTransform(training=False, flip_probability=1)(rgb, depth, mask)
    assert image[:, 50, 20].tolist() == [5, 11, 23]
    assert gt[0, 50, 20] == 4 and not valid[0, 50, 20]


@pytest.mark.parametrize('shape', [(2, 2), (1, 2, 2), (2, 1, 2, 2)])
def test_prediction_bilinear_and_no_calibration(shape):
    p = torch.tensor([[1., 2.], [3., 4.]]).expand(shape).clone()
    ref = torch.full((1, 4, 4), 123.)
    actual = resize_prediction(p, ref)
    expected = torch.nn.functional.interpolate(p.reshape(-1, 1, 2, 2), (4, 4), mode='bilinear', align_corners=False).reshape(*shape[:-2], 4, 4)
    assert torch.allclose(actual, expected)
    assert torch.equal(actual, resize_prediction(p, ref * 2))


def test_bad_resolution_and_inputs():
    with pytest.raises(ValueError):
        DepthTransform(rgb_size=(100, 100))
    with pytest.raises(ValueError):
        resize_rgb(np.zeros((400, 400, 3), np.uint8), (320, 240))
    with pytest.raises(TypeError):
        resize_prediction(torch.ones(2, 2, dtype=torch.int64), torch.ones(4, 4))
