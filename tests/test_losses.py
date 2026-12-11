import pytest
import torch
from torch.utils.data import DataLoader
from src.dataset import NYUDepthDataset
from src.losses import MaskedL1Loss, masked_l1_loss


def tensors(values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1)


def test_loss_weighted_by_valid_pixels_and_backward():
    pred = torch.tensor([[[[2., 4.]]], [[[8., 1.]]]], requires_grad=True)
    gt = torch.tensor([[[[1., 2.]]], [[[2., float('nan')]]]])
    mask = torch.tensor([[[[True, True]]], [[[True, False]]]])
    loss = MaskedL1Loss()(pred, gt, mask)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(3.0)
    loss.backward()
    assert torch.allclose(pred.grad, torch.tensor([[[[1/3, 1/3]]], [[[1/3, 0.]]]]))


def test_identity_and_amp_float32():
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        pred = tensors([1, 2, 4]).to(device).requires_grad_()
        with torch.autocast(device_type=device, dtype=torch.float16 if device == 'cuda' else torch.bfloat16):
            loss = masked_l1_loss(pred, pred.detach().clone(), torch.ones_like(pred, dtype=torch.bool))
        assert loss.dtype == torch.float32 and loss.item() == 0
        loss.backward()
        assert torch.isfinite(pred.grad).all()
        half_pred = tensors([1, 2, 4]).to(device=device, dtype=torch.float16).requires_grad_()
        loss = masked_l1_loss(half_pred, half_pred.detach().clone(), torch.ones_like(half_pred, dtype=torch.bool))
        assert loss.dtype == torch.float32
        loss.backward()
        assert torch.isfinite(half_pred.grad).all()


@pytest.mark.parametrize('bad', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_predictions_fail_loss(bad):
    with pytest.raises(ValueError, match='invalid prediction'):
        masked_l1_loss(tensors([bad]), tensors([1]), torch.ones(1, 1, 1, 1, dtype=torch.bool))


def test_loss_real_validation_batch():
    dataset = NYUDepthDataset('val')
    try:
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        pred = batch['depth'].clone().requires_grad_()
        loss = masked_l1_loss(pred, batch['depth'], batch['mask'])
        assert loss.item() == 0
        loss.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
    finally:
        dataset.close()


def test_cpu_gpu_loss_and_gradients_agree():
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    gt = tensors([1., 2., 4.]); mask = torch.ones_like(gt, dtype=torch.bool)
    cpu = tensors([2., 1., 5.]).requires_grad_()
    gpu = cpu.detach().cuda().requires_grad_()
    cpu_loss = masked_l1_loss(cpu, gt, mask)
    with torch.autocast('cuda', dtype=torch.float16):
        gpu_loss = masked_l1_loss(gpu, gt.cuda(), mask.cuda())
    cpu_loss.backward(); gpu_loss.backward()
    assert gpu_loss.dtype == torch.float32
    assert torch.allclose(cpu_loss, gpu_loss.cpu(), atol=1e-6)
    assert torch.allclose(cpu.grad, gpu.grad.cpu(), atol=1e-6)


def test_loss_empty_mask_and_mismatched_shapes_fail():
    value = torch.ones(2, 1, 1, 2)
    mask = torch.ones_like(value, dtype=torch.bool)
    mask[0] = False
    with pytest.raises(ValueError, match='each image'):
        masked_l1_loss(value, value, mask)
    with pytest.raises(ValueError, match='equal shapes'):
        masked_l1_loss(value, value[:1], mask)
