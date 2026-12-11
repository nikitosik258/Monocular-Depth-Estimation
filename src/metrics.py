"""Per-image metric depth errors and image-weighted dataset aggregation."""
import math
import torch

METRIC_NAMES = ('mae', 'rmse', 'absrel', 'delta1')


def validate_depth_batch(prediction, target, mask):
    """Validate N×1×H×W tensors and extract valid values in float32.

    Mask is supplied by the dataset and must not mark invalid GT as valid.
    Prediction validity is checked only where mask is true. Every image must
    contain valid pixels. No resizing, clamping, broadcasting or calibration.
    """
    if not all(isinstance(x, torch.Tensor) for x in (prediction, target, mask)):
        raise TypeError('prediction, target and mask must be torch tensors')
    if prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError('prediction, target and mask must have exactly equal shapes')
    if prediction.ndim != 4 or prediction.shape[1] != 1 or any(n == 0 for n in prediction.shape):
        raise ValueError('expected nonempty N x 1 x H x W tensors')
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError('prediction and target must be floating point')
    if mask.dtype != torch.bool:
        raise TypeError('mask must have bool dtype')
    if prediction.device != target.device or target.device != mask.device:
        raise ValueError('prediction, target and mask must be on the same device')
    flat_mask = mask.flatten(1)
    counts = flat_mask.sum(dim=1)
    if (counts == 0).any().item():
        raise ValueError('each image must have at least one valid pixel')
    pred = prediction.float()
    gt = target.float()
    valid_gt = gt[mask]
    valid_pred = pred[mask]
    if not (torch.isfinite(valid_gt) & (valid_gt > 0) & (valid_gt <= 10)).all().item():
        raise ValueError('mask selects invalid target depth; expected finite 0 < target <= 10 m')
    if not (torch.isfinite(valid_pred) & (valid_pred > 0)).all().item():
        raise ValueError('invalid prediction on valid target pixels; expected finite positive depth')
    return pred, gt, counts


@torch.no_grad()
def depth_metrics(prediction, target, mask):
    """Return float32 N-vectors MAE, RMSE, AbsRel and strict delta1.

    Each sample is weighted equally only when the resulting vectors are
    aggregated. Inputs must already be on the target spatial grid.
    """
    pred, gt, counts = validate_depth_batch(prediction, target, mask)
    results = {name: [] for name in METRIC_NAMES}
    for i in range(pred.shape[0]):
        p, g = pred[i][mask[i]], gt[i][mask[i]]
        error = (p - g).abs()
        values = (error.mean(), error.square().mean().sqrt(), (error / g).mean(),
                  (torch.maximum(p / g, g / p) < 1.25).float().mean())
        if not all(torch.isfinite(value).item() for value in values):
            raise ValueError('metric overflow or non-finite result in float32')
        for name, value in zip(METRIC_NAMES, values):
            results[name].append(value)
    return {name: torch.stack(values) for name, values in results.items()}


class MetricAccumulator:
    """Accumulate individual images, independent of batch boundaries."""
    def __init__(self):
        self._values = {name: [] for name in METRIC_NAMES}

    def update(self, per_image):
        if set(per_image) != set(METRIC_NAMES):
            raise ValueError('expected exactly mae, rmse, absrel and delta1')
        vectors = {}
        for name in METRIC_NAMES:
            value = per_image[name]
            if not isinstance(value, torch.Tensor) or value.ndim != 1 or not value.is_floating_point():
                raise TypeError(f'{name} must be a one-dimensional floating tensor')
            vectors[name] = value.detach().to(device='cpu', dtype=torch.float32)
        lengths = {v.numel() for v in vectors.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError('all metric vectors must have equal, nonzero length')
        if any(not torch.isfinite(v).all().item() for v in vectors.values()):
            raise ValueError('cannot aggregate non-finite metrics')
        for name, values in vectors.items():
            self._values[name].extend(values.tolist())

    def compute(self):
        if not self._values['mae']:
            raise ValueError('cannot aggregate zero images')
        return {name: math.fsum(values) / len(values) for name, values in self._values.items()}

    @property
    def count(self):
        return len(self._values['mae'])
