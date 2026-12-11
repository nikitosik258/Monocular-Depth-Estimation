"""Model-independent RGB degradation and aligned depth transformations.

RGB sizes are (width, height). RGB is uint8 CHW with no model normalization;
depth and mask retain the original spatial size and are shaped 1xHxW.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

RGB_RESOLUTIONS = ((640, 480), (480, 360), (320, 240), (160, 120), (80, 60))


def depth_valid_mask(depth):
    """Finite metric depths in the fixed interval (0, 10] metres."""
    return np.isfinite(depth) & (depth > 0) & (depth <= 10)


def resize_rgb(rgb, size):
    """Downsample an RGB HWC image with area interpolation without changing ratio."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('RGB must be a uint8 HWC array with three channels')
    size = tuple(size)
    if size not in RGB_RESOLUTIONS:
        raise ValueError(f'Unsupported RGB resolution {size}')
    height, width = rgb.shape[:2]
    target_width, target_height = size
    if target_width > width or target_height > height or width * target_height != height * target_width:
        raise ValueError('Resolution must preserve aspect ratio and not upsample')
    if (width, height) == size:
        return rgb.copy()
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def resize_prediction(prediction, reference):
    """Bilinearly resize 2D, CHW or NCHW prediction to reference's H,W."""
    if not isinstance(prediction, torch.Tensor) or not prediction.is_floating_point():
        raise TypeError('prediction must be a floating point torch tensor')
    if prediction.ndim not in (2, 3, 4):
        raise ValueError('prediction must have 2, 3 or 4 dimensions')
    if not hasattr(reference, 'shape') or len(reference.shape) < 2:
        raise ValueError('reference must have spatial dimensions')
    target = tuple(reference.shape[-2:])
    if min(target) <= 0:
        raise ValueError('reference spatial dimensions must be positive')
    if prediction.ndim == 2:
        batch = prediction[None, None]
    elif prediction.ndim == 3:
        batch = prediction[None]
    else:
        batch = prediction
    result = F.interpolate(batch, size=target, mode='bilinear', align_corners=False)
    return result[0, 0] if prediction.ndim == 2 else result[0] if prediction.ndim == 3 else result


class DepthTransform:
    """Area downsample RGB, optionally flip all three arrays, and create tensors."""
    def __init__(self, rgb_size=(640, 480), training=False, flip_probability=0.5):
        self.rgb_size = tuple(rgb_size)
        if self.rgb_size not in RGB_RESOLUTIONS:
            raise ValueError(f'Unsupported RGB resolution {self.rgb_size}')
        if not 0 <= flip_probability <= 1:
            raise ValueError('flip_probability must be in [0, 1]')
        self.training = bool(training)
        self.flip_probability = float(flip_probability)

    def __call__(self, rgb, depth, mask):
        if rgb.shape[:2] != depth.shape or depth.shape != mask.shape or depth.ndim != 2:
            raise ValueError('RGB, depth and mask must have aligned spatial shapes')
        if depth.dtype != np.float32 or mask.dtype != np.bool_:
            raise TypeError('depth must be float32 and mask must be bool')
        rgb = resize_rgb(rgb, self.rgb_size)
        if self.training and torch.rand(()).item() < self.flip_probability:
            rgb, depth, mask = rgb[:, ::-1], depth[:, ::-1], mask[:, ::-1]
        rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        depth = torch.from_numpy(np.ascontiguousarray(depth[None]))
        mask = torch.from_numpy(np.ascontiguousarray(mask[None]))
        return rgb, depth, mask
