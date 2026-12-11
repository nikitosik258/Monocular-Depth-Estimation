import pickle
import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import NYUDepthDataset
from src.transforms import DepthTransform, RGB_RESOLUTIONS


@pytest.mark.parametrize(('split', 'expected'), [('train', 695), ('val', 100), ('test', 654)])
def test_real_dataset(split, expected):
    dataset = NYUDepthDataset(split)
    try:
        assert len(dataset) == expected
        sample = dataset[0]
        assert sample['rgb'].shape == (3, 480, 640) and sample['rgb'].dtype == torch.uint8
        assert sample['depth'].shape == (1, 480, 640) and sample['depth'].dtype == torch.float32
        assert sample['mask'].shape == (1, 480, 640) and sample['mask'].dtype == torch.bool
        assert sample['image_id'] == dataset.rows[0]['image_id'] and sample['scene_id'] == dataset.rows[0]['scene_id']
        idx = int(dataset.rows[0]['python_index'])
        with h5py.File(dataset.hdf5_path, 'r') as raw:
            rgb = raw['images'][idx].transpose(2, 1, 0)
            depth = raw['depths'][idx].T
        np.testing.assert_array_equal(sample['rgb'].permute(1, 2, 0).numpy(), rgb)
        np.testing.assert_array_equal(sample['depth'][0].numpy(), depth)
        np.testing.assert_array_equal(sample['mask'][0].numpy(), np.isfinite(depth) & (depth > 0) & (depth <= 10))
        again = dataset[0]
        assert torch.equal(sample['rgb'], again['rgb']) and torch.equal(sample['depth'], again['depth'])
        copied = pickle.loads(pickle.dumps(dataset))
        assert copied._file is None
        assert torch.equal(copied[0]['rgb'], sample['rgb'])
        copied.close()
        dataset.close()
        assert torch.equal(dataset[0]['rgb'], sample['rgb'])
    finally:
        dataset.close()


def test_eval_resolutions_share_ground_truth():
    baseline = NYUDepthDataset('val')
    try:
        initial = baseline[0]
        for size in RGB_RESOLUTIONS:
            ds = NYUDepthDataset('val', DepthTransform(size))
            try:
                result = ds[0]
                assert result['rgb'].shape == (3, size[1], size[0])
                assert torch.equal(result['depth'], initial['depth'])
                assert torch.equal(result['mask'], initial['mask'])
                assert result['image_id'] == initial['image_id']
            finally:
                ds.close()
    finally:
        baseline.close()


def test_dataloader_spawn_after_parent_has_read():
    dataset = NYUDepthDataset('train', DepthTransform((320, 240)))
    try:
        expected = dataset[0]
        loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2, multiprocessing_context='spawn')
        batch = next(iter(loader))
        assert batch['rgb'].shape == (2, 3, 240, 320)
        assert batch['depth'].shape == batch['mask'].shape == (2, 1, 480, 640)
        assert torch.equal(batch['rgb'][0], expected['rgb'])
        assert batch['image_id'][0] == expected['image_id']
    finally:
        dataset.close()


def test_forbid_augmentation_on_eval():
    for split in ('val', 'test'):
        with pytest.raises(ValueError, match='only allowed on train'):
            NYUDepthDataset(split, DepthTransform(training=True))
