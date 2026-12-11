import numpy as np
import h5py
import pytest
from scipy.io import savemat
from scripts.audit_data import matlab_indices, check_split, read_strings, rgb_hwc, depth_hw, valid_depth
from scripts.download_data import download


def test_indices_and_split():
    assert matlab_indices([1, 3], 3).tolist() == [0, 2]
    for values in ([0], [4], [1, 1], [1.5]):
        with pytest.raises(ValueError): matlab_indices(values, 3)
    train, test = check_split(np.arange(1, 796), np.arange(796, 1450), 1449)
    assert (len(train), len(test)) == (795, 654)
    with pytest.raises(ValueError): check_split(np.arange(1, 796), np.arange(795, 1449), 1449)


def test_strings(tmp_path):
    path = tmp_path / 'strings.h5'
    with h5py.File(path, 'w') as f:
        ds = f.create_dataset('scene', data=np.array([ord(c) for c in 'office_1'], dtype='uint16'))
        refs = f.create_dataset('scenes', (1, 1), dtype=h5py.ref_dtype)
        refs[0, 0] = ds.ref
        assert read_strings(f, 'scenes') == ['office_1']


def test_orientation_and_mask():
    image = np.zeros((3, 640, 480), dtype=np.uint8)
    image[2, 45, 70] = 123
    depth = np.zeros((640, 480), dtype=np.float32)
    depth[45, 70] = 2
    assert rgb_hwc(image)[70, 45, 2] == 123
    assert depth_hw(depth)[70, 45] == 2
    assert valid_depth(np.array([np.nan, np.inf, -1, 0, 0.1, 10, 10.1])).tolist() == [False, False, False, False, True, True, False]


def test_existing_split_not_downloaded(tmp_path, monkeypatch):
    path = tmp_path / 'splits.mat'
    savemat(path, {'trainNdxs': [[1]], 'testNdxs': [[2]]})
    import scripts.download_data as downloader
    def fail(*args, **kwargs): raise AssertionError('Network must not be used')
    monkeypatch.setattr(downloader, 'urlopen', fail)
    before = path.read_bytes()
    result = download('splits.mat', 'https://invalid.example/', tmp_path)
    assert path.read_bytes() == before and result['bytes'] == len(before)
