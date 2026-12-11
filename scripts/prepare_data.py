"""Create reproducible scene-disjoint train/validation/test manifests."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_data import check_split


def load_metadata(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ('python_index', 'matlab_index'):
            row[key] = int(row[key])
    return rows


def choose_validation(rows, seed=42, target=100, trials=1000):
    """Try seeded greedy scene selections; minimize size error then type imbalance."""
    scenes = defaultdict(list)
    for row in rows:
        if row['official_split'] == 'train':
            scenes[row['scene_id']].append(row)
    if not scenes or not 0 < target < sum(map(len, scenes.values())):
        raise ValueError('Invalid target or no official training scenes')
    for scene, group in scenes.items():
        if len({r['scene_type'] for r in group}) != 1:
            raise ValueError(f'Scene has multiple room types: {scene}')
    totals = Counter(r['scene_type'] for group in scenes.values() for r in group)
    scenes_per_type = Counter(group[0]['scene_type'] for group in scenes.values())
    total = sum(totals.values())
    scene_names = sorted(scenes)
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        order = scene_names.copy()
        rng.shuffle(order)
        chosen = []
        count = 0
        types = Counter()
        selected_scenes_by_type = Counter()
        for name in order:
            group = scenes[name]
            size = len(group)
            room_type = group[0]['scene_type']
            if count + size <= target and selected_scenes_by_type[room_type] < scenes_per_type[room_type] - 1:
                chosen.append(name)
                count += size
                types[room_type] += size
                selected_scenes_by_type[room_type] += 1
            if count == target:
                break
        imbalance = sum(abs(types[t] / count - totals[t] / total) for t in totals) if count else float('inf')
        score = (abs(target - count), imbalance)
        if best is None or score < best[0]:
            best = (score, tuple(sorted(chosen)))
    return set(best[1])


def build_splits(rows, official_train, official_test, seed=42, target=100):
    ids = [r['python_index'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(range(len(rows))):
        raise ValueError('Metadata indices must uniquely cover the dataset')
    image_ids = [r['image_id'] for r in rows]
    if any(not identifier for identifier in image_ids) or len(image_ids) != len(set(image_ids)):
        raise ValueError('Image IDs must be present and unique')
    train_ids, test_ids = set(map(int, official_train)), set(map(int, official_test))
    if {r['python_index'] for r in rows if r['official_split'] == 'train'} != train_ids:
        raise ValueError('Metadata train differs from official split')
    if {r['python_index'] for r in rows if r['official_split'] == 'test'} != test_ids:
        raise ValueError('Metadata test differs from official split')
    if any(r['matlab_index'] != r['python_index'] + 1 or not r['scene_id'].strip() for r in rows):
        raise ValueError('Invalid MATLAB index or missing scene')
    selected = choose_validation(rows, seed, target)
    parts = {'train': [], 'val': [], 'test': []}
    for row in rows:
        name = 'test' if row['official_split'] == 'test' else ('val' if row['scene_id'] in selected else 'train')
        parts[name].append(row)
    for a, b in (('train','val'), ('train','test'), ('val','test')):
        if {r['scene_id'] for r in parts[a]} & {r['scene_id'] for r in parts[b]}:
            raise ValueError(f'Scene overlap: {a} / {b}')
        if {r['python_index'] for r in parts[a]} & {r['python_index'] for r in parts[b]}:
            raise ValueError(f'Image overlap: {a} / {b}')
    return parts


def write_manifests(parts, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in parts.items():
        if not rows:
            raise ValueError(f'Empty split: {name}')
        path = output / f'{name}.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r['python_index']))


def main():
    metadata = ROOT/'data/processed/metadata.csv'
    rows = load_metadata(metadata)
    original = loadmat(ROOT/'data/raw/splits.mat')
    train, test = check_split(original['trainNdxs'], original['testNdxs'], 1449)
    parts = build_splits(rows, train, test)
    if parts != build_splits(rows, train, test):
        raise RuntimeError('Split is not reproducible')
    write_manifests(parts, ROOT/'data/manifests')
    print(json.dumps({name: {'images': len(group), 'scenes': len({r['scene_id'] for r in group}), 'types': len({r['scene_type'] for r in group})} for name, group in parts.items()}, indent=2))
    print('metadata_sha256:', hashlib.sha256(metadata.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
