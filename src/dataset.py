"""Lazy, process-local HDF5 reader for the fixed NYU Depth V2 manifests."""
import csv
import os
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from src.transforms import DepthTransform, depth_valid_mask

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class NYUDepthDataset(Dataset):
    """Return RGB uint8 CHW, depth float32 metres, mask bool, and identifiers.

    The HDF5 file is opened lazily once per process; pickle state excludes the
    file handle for Windows spawn. Call close() for deterministic cleanup.
    """
    def __init__(self, split, transform=None, root=PROJECT_ROOT):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test')
        self.root = Path(root)
        self.split = split
        self.transform = transform if transform is not None else DepthTransform()
        if getattr(self.transform, 'training', False) and split != 'train':
            raise ValueError('Training augmentation is only allowed on train')
        self.hdf5_path = self.root / 'data/raw/nyu_depth_v2_labeled.mat'
        with (self.root / 'data/manifests' / f'{split}.csv').open(encoding='utf-8', newline='') as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError(f'Empty manifest: {split}')
        indices = []
        for row in self.rows:
            idx = int(row['python_index'])
            if idx < 0 or int(row['matlab_index']) != idx + 1 or not row['image_id'] or not row['scene_id']:
                raise ValueError('Invalid manifest row')
            indices.append(idx)
        if len(set(indices)) != len(indices):
            raise ValueError('Duplicate indices in manifest')
        self._file = None
        self._pid = None

    def __len__(self):
        return len(self.rows)

    def _get_file(self):
        pid = os.getpid()
        if self._file is not None and self._pid != pid:
            raise RuntimeError('HDF5 handle inherited across processes; use spawn or close dataset before forking')
        if self._file is None:
            self._file = h5py.File(self.hdf5_path, 'r')
            self._pid = pid
        return self._file

    def __getitem__(self, index):
        row = self.rows[index]
        data = self._get_file()
        source_index = int(row['python_index'])
        rgb = data['images'][source_index]
        depth = data['depths'][source_index]
        if rgb.shape != (3, 640, 480) or depth.shape != (640, 480):
            raise ValueError(f'Unexpected NYU shapes: RGB {rgb.shape}, depth {depth.shape}')
        if rgb.dtype != np.uint8 or depth.dtype != np.float32:
            raise TypeError(f'Unexpected NYU dtypes: RGB {rgb.dtype}, depth {depth.dtype}')
        rgb = rgb.transpose(2, 1, 0)
        depth = depth.T
        mask = depth_valid_mask(depth)
        rgb, depth, mask = self.transform(rgb, depth, mask)
        return {'rgb': rgb, 'depth': depth, 'mask': mask,
                'image_id': row['image_id'], 'scene_id': row['scene_id']}

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None
        state['_pid'] = None
        return state

    def __del__(self):
        try:
            self.close()
        except (AttributeError, OSError):
            pass
