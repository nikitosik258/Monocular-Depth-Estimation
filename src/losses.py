"""Differentiable valid-pixel L1 loss for metric depth."""
import torch
from torch import nn
from src.metrics import validate_depth_batch


def masked_l1_loss(prediction, target, mask):
    """Mean absolute error across valid pixels of the complete batch, float32."""
    pred, gt, _ = validate_depth_batch(prediction, target, mask)
    loss = (pred[mask] - gt[mask]).abs().mean()
    if not torch.isfinite(loss).item():
        raise ValueError('loss overflow or non-finite result in float32')
    return loss


class MaskedL1Loss(nn.Module):
    """nn.Module wrapper around :func:`masked_l1_loss`."""
    def forward(self, prediction, target, mask):
        return masked_l1_loss(prediction, target, mask)
