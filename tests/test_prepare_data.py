from pathlib import Path
import hashlib
import pytest
from scipy.io import loadmat
from scripts.audit_data import check_split
from scripts.prepare_data import ROOT, build_splits, load_metadata, write_manifests


@pytest.fixture(scope='module')
def input_data():
    rows = load_metadata(ROOT/'data/processed/metadata.csv')
    split = loadmat(ROOT/'data/raw/splits.mat')
    train, test = check_split(split['trainNdxs'], split['testNdxs'], 1449)
    return rows, train, test


def test_official_splits_and_scene_disjointness(input_data):
    rows, train, test = input_data
    parts = build_splits(rows, train, test)
    assert [len(parts[n]) for n in ('train','val','test')] == [695,100,654]
    assert {r['python_index'] for r in parts['test']} == set(map(int, test))
    assert {r['scene_type'] for r in parts['train']} == {r['scene_type'] for r in rows if r['official_split'] == 'train'}
    assert {r['python_index'] for p in parts.values() for r in p} == set(range(1449))
    for a,b in (('train','val'),('train','test'),('val','test')):
        assert not ({r['scene_id'] for r in parts[a]} & {r['scene_id'] for r in parts[b]})
        assert not ({r['image_id'] for r in parts[a]} & {r['image_id'] for r in parts[b]})


def test_reproducibility_and_manifest_bytes(input_data, tmp_path):
    rows, train, test = input_data
    first = build_splits(rows, train, test)
    assert first == build_splits(rows, train, test)
    write_manifests(first, tmp_path/'first')
    write_manifests(build_splits(rows, train, test), tmp_path/'second')
    for name in ('train','val','test'):
        assert (tmp_path/'first'/f'{name}.csv').read_bytes() == (tmp_path/'second'/f'{name}.csv').read_bytes()
        assert (tmp_path/'first'/f'{name}.csv').read_bytes() == (ROOT/'data/manifests'/f'{name}.csv').read_bytes()


def test_rejects_mismatched_metadata(input_data):
    rows, train, test = input_data
    broken = [r.copy() for r in rows]
    broken[0]['official_split'] = 'train' if broken[0]['official_split'] == 'test' else 'test'
    with pytest.raises(ValueError, match='official split'):
        build_splits(broken, train, test)
    broken = [r.copy() for r in rows]
    broken[0]['image_id'] = broken[1]['image_id']
    with pytest.raises(ValueError, match='Image IDs'):
        build_splits(broken, train, test)
