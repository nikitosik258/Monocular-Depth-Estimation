import pytest
import torch
from torch.utils.data import DataLoader
from src.dataset import NYUDepthDataset
from src.metrics import depth_metrics, MetricAccumulator


def tensor(values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1)


def test_hand_calculated_metrics_with_invalid_masked_gt():
    gt = tensor([1, 2, 4, float('nan'), 0, float('inf')])
    pred = tensor([2, 1, 4, float('nan'), -4, float('inf')])
    mask = torch.tensor([[[[True, True, True, False, False, False]]]])
    result = depth_metrics(pred, gt, mask)
    assert result['mae'].item() == pytest.approx(2/3)
    assert result['rmse'].item() == pytest.approx((2/3)**0.5)
    assert result['absrel'].item() == pytest.approx(0.5)
    assert result['delta1'].item() == pytest.approx(1/3)
    assert all(v.dtype == torch.float32 and v.shape == (1,) for v in result.values())


def test_strict_delta_boundary_both_directions():
    gt = tensor([4., 5., 4., 5.])
    pred = tensor([5., 4., 4.99, 4.01])
    result = depth_metrics(pred, gt, torch.ones_like(gt, dtype=torch.bool))
    assert result['delta1'].item() == pytest.approx(0.5)


def test_batch_and_unequal_batches_image_weighting():
    gt = torch.ones(3, 1, 1, 2)
    pred = torch.tensor([[[[2., 2.]]], [[[3., 3.]]], [[[10., 10.]]]])
    mask = torch.ones_like(gt, dtype=torch.bool)
    batch = depth_metrics(pred, gt, mask)
    assert batch['mae'].tolist() == [1, 2, 9]
    acc = MetricAccumulator()
    acc.update(depth_metrics(pred[:2], gt[:2], mask[:2]))
    acc.update(depth_metrics(pred[2:], gt[2:], mask[2:]))
    assert acc.count == 3 and acc.compute()['mae'] == pytest.approx(4)
    full = MetricAccumulator(); full.update(batch)
    assert acc.compute() == full.compute()


def test_empty_masks_shapes_and_nonfinite_target():
    pred, gt = torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2)
    mask = torch.ones_like(gt, dtype=torch.bool)
    mask[1] = False
    with pytest.raises(ValueError, match='each image'):
        depth_metrics(pred, gt, mask)
    with pytest.raises(ValueError, match='equal shapes'):
        depth_metrics(pred, gt[:1], mask)
    with pytest.raises(TypeError, match='bool'):
        depth_metrics(pred, gt, torch.ones_like(gt))
    mask[:] = True
    for bad in (0., -1., 10.01, float('nan'), float('inf')):
        invalid_gt = gt.clone(); invalid_gt[0, 0, 0, 0] = bad
        with pytest.raises(ValueError, match='invalid target'):
            depth_metrics(pred, invalid_gt, mask)
    with pytest.raises(ValueError, match='zero images'):
        MetricAccumulator().compute()


@pytest.mark.parametrize('bad', [0., -1., float('nan'), float('inf')])
def test_invalid_prediction_fails(bad):
    with pytest.raises(ValueError, match='invalid prediction'):
        depth_metrics(tensor([bad]), tensor([1]), torch.ones(1, 1, 1, 1, dtype=torch.bool))


def test_cpu_gpu_agreement_and_autocast():
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    gt = tensor([1, 2, 4, 8]); pred = tensor([2, 1, 5, 6]); mask = torch.ones_like(gt, dtype=torch.bool)
    cpu = depth_metrics(pred, gt, mask)
    with torch.autocast('cuda', dtype=torch.float16):
        gpu = depth_metrics(pred.cuda(), gt.cuda(), mask.cuda())
    for name in cpu:
        assert gpu[name].dtype == torch.float32
        assert torch.allclose(cpu[name], gpu[name].cpu(), atol=1e-6, rtol=1e-6)


def test_real_validation_batch_identity():
    dataset = NYUDepthDataset('val')
    try:
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        result = depth_metrics(batch['depth'], batch['depth'], batch['mask'])
        for key in ('mae', 'rmse', 'absrel'):
            assert torch.equal(result[key], torch.zeros(2))
        assert torch.equal(result['delta1'], torch.ones(2))
    finally:
        dataset.close()
