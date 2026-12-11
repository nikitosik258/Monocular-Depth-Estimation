"""Stream the labeled NYU v2 file and audit the official split."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_data import FILES, sha256


def matlab_indices(values, n):
    raw = np.asarray(values).ravel()
    if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
        raise ValueError('Split indices must be finite integers')
    idx = raw.astype(np.int64) - 1
    if np.any(idx < 0) or np.any(idx >= n) or len(np.unique(idx)) != len(idx):
        raise ValueError('Duplicate or out-of-range split index')
    return idx


def check_split(train, test, n):
    train, test = matlab_indices(train, n), matlab_indices(test, n)
    if len(train) != 795 or len(test) != 654 or len(np.intersect1d(train, test)) or len(np.union1d(train, test)) != n:
        raise ValueError('Official split count, disjointness or coverage failed')
    return train, test


def read_strings(file, key):
    refs = file[key][...].ravel()
    return [''.join(chr(int(c)) for c in file[ref][...].ravel() if c) for ref in refs]


def rgb_hwc(image):
    if image.shape != (3, 640, 480):
        raise ValueError(f'Unexpected image shape: {image.shape}')
    return image.transpose(2, 1, 0)


def depth_hw(depth):
    if depth.shape != (640, 480):
        raise ValueError(f'Unexpected depth shape: {depth.shape}')
    return depth.T


def valid_depth(depth):
    return np.isfinite(depth) & (depth > 0) & (depth <= 10)


def main():
    raw = ROOT / 'data/raw'
    path = raw / 'nyu_depth_v2_labeled.mat'
    split_path = raw / 'splits.mat'
    for folder in ('data/processed', 'data/manifests', 'results/metrics', 'results/logs'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    split = loadmat(split_path)
    train, test = check_split(split['trainNdxs'], split['testNdxs'], 1449)
    labels = [''] * 1449
    for idx in train: labels[idx] = 'train'
    for idx in test: labels[idx] = 'test'
    summaries = {key: Counter() for key in ('depths', 'rawDepths')}
    extrema = {key: [float('inf'), float('-inf')] for key in summaries}
    ratios = {key: [] for key in summaries}
    duplicates = defaultdict(list)
    records = []
    previews = []
    image_min, image_max, blank = 255, 0, []
    with h5py.File(path, 'r') as f:
        fields = {k: {'shape': list(v.shape), 'ndim': v.ndim, 'dtype': str(v.dtype)} for k, v in f.items() if isinstance(v, h5py.Dataset)}
        for key in ('images', 'depths', 'rawDepths', 'scenes', 'sceneTypes'):
            if key not in f: raise ValueError(f'Missing {key}')
        scenes, types = read_strings(f, 'scenes'), read_strings(f, 'sceneTypes')
        if len(scenes) != 1449 or len(types) != 1449 or any(not x.strip() for x in scenes + types):
            raise ValueError('Missing scene identifiers or types')
        for i in range(1449):
            rgb = rgb_hwc(f['images'][i])
            if rgb.dtype != np.uint8: raise ValueError('Unexpected RGB dtype')
            image_min = min(image_min, int(rgb.min()))
            image_max = max(image_max, int(rgb.max()))
            if not np.any(rgb): blank.append(i + 1)
            duplicates[hashlib.sha256(rgb.tobytes()).hexdigest()].append(i)
            stats = {}
            for key in summaries:
                d = depth_hw(f[key][i])
                if d.shape != rgb.shape[:2]: raise ValueError('Spatial mismatch')
                finite = np.isfinite(d)
                mask = valid_depth(d)
                s = summaries[key]
                s['pixels'] += d.size
                s['nan'] += int(np.isnan(d).sum())
                s['inf'] += int(np.isinf(d).sum())
                s['zero'] += int((finite & (d == 0)).sum())
                s['negative'] += int((finite & (d < 0)).sum())
                s['over_10m'] += int((finite & (d > 10)).sum())
                s['valid'] += int(mask.sum())
                if finite.any():
                    extrema[key][0] = min(extrema[key][0], float(d[finite].min()))
                    extrema[key][1] = max(extrema[key][1], float(d[finite].max()))
                ratios[key].append(float(mask.mean()))
                if key == 'depths':
                    if not mask.any(): raise ValueError(f'Empty valid depth at {i + 1}')
                    stats = {'depth_dtype': str(d.dtype), 'depth_min': float(d[mask].min()), 'depth_max': float(d[mask].max()), 'depth_mean': float(d[mask].mean()), 'valid_depth_pixels': int(mask.sum()), 'invalid_depth_pixels': int((~mask).sum()), 'valid_depth_ratio': float(mask.mean())}
                    if i in (0, 100, 500, 1000): previews.append((i, rgb.copy(), d.copy()))
            records.append({'image_id': f'{i+1:04d}', 'matlab_index': i+1, 'python_index': i, 'scene_id': scenes[i], 'scene_type': types[i], 'official_split': labels[i], 'width': rgb.shape[1], 'height': rgb.shape[0], 'channels': rgb.shape[2], 'rgb_dtype': str(rgb.dtype), **stats, 'duplicate_group': ''})
            if (i+1) % 100 == 0: print(f'Audited {i+1}/1449', flush=True)
    groups = [v for v in duplicates.values() if len(v) > 1]
    for number, group in enumerate(groups, 1):
        for i in group: records[i]['duplicate_group'] = number
    train_scenes, test_scenes = {scenes[i] for i in train}, {scenes[i] for i in test}
    overlap = sorted(train_scenes & test_scenes)
    hashes = {name: {'sha256': sha256(raw/name), 'bytes': (raw/name).stat().st_size, 'documented_url': url, 'acquisition': 'manually supplied; source not independently verified'} for name, url in FILES.items()}
    summary = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'files': hashes, 'fields': fields, 'rgb': {'count': len(records), 'shape_hwc': [480,640,3], 'dtype': 'uint8', 'min': image_min, 'max': image_max, 'all_zero_matlab_indices': blank}, 'depth': {k: {**dict(v), 'finite_min': extrema[k][0], 'finite_max': extrema[k][1], 'valid_ratio_min_per_image': min(ratios[k]), 'valid_ratio_max_per_image': max(ratios[k]), 'valid_ratio_mean_per_image': float(np.mean(ratios[k]))} for k,v in summaries.items()}, 'scene_count': len(set(scenes)), 'scene_type_count': len(set(types)), 'scene_image_counts': dict(sorted(Counter(scenes).items())), 'split': {'train_count': len(train), 'test_count': len(test), 'train_scene_count': len(train_scenes), 'test_scene_count': len(test_scenes), 'scene_overlap': overlap, 'indices_disjoint_and_complete': True}, 'duplicate_groups': [[{'matlab_index': i+1, 'scene_id': scenes[i], 'official_split': labels[i]} for i in group] for group in groups], 'mask': 'finite and 0 < depth <= 10 m', 'unit_source': 'https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html', 'orientation': 'MATLAB arrays read through HDF5: C,W,H to H,W,C and W,H to H,W; visual verification required'}
    with (ROOT/'data/processed/metadata.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    (ROOT/'data/manifests/source.json').write_text(json.dumps(hashes, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (ROOT/'results/metrics/dataset_audit.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    fig, axes = plt.subplots(len(previews), 2, figsize=(10, 3*len(previews)), constrained_layout=True)
    for row, (idx, rgb, depth) in enumerate(previews):
        axes[row,0].imshow(rgb); axes[row,0].set_title(f'RGB #{idx+1}')
        im = axes[row,1].imshow(depth, cmap='viridis', vmin=0, vmax=10); axes[row,1].set_title('Depth, m')
        for ax in axes[row]: ax.axis('off')
    fig.colorbar(im, ax=axes[:,1].tolist(), label='Depth (m)')
    fig.savefig(ROOT/'results/logs/dataset_preview.png', dpi=120); plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('fields','scene_image_counts')}, ensure_ascii=False, indent=2))
    if overlap: print('WARNING: Official train/test share scenes; resolve before stage 3.', file=sys.stderr)


if __name__ == '__main__':
    main()
