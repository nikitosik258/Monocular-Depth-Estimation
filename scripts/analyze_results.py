"""Analyze the completed Test experiment without loading models or running inference."""
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('dav2_pretrained', 'dav2_finetuned', 'zoedepth_n_pretrained')
SIZES = ((640, 480), (480, 360), (320, 240), (160, 120), (80, 60))
ERRORS = ('mae', 'rmse', 'absrel')
METRICS = (*ERRORS, 'delta1')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(summary, per_image, run):
    """Validate complete paired data and compute per-configuration comparisons."""
    expected = {(model, width, height) for model in MODELS for width, height in SIZES}
    if run.get('status') != 'complete':
        raise ValueError('The experiment is not complete')
    groups = defaultdict(dict)
    reference_ids = None
    identity = {}
    for row in per_image:
        key = (row['model'], int(row['width']), int(row['height']))
        image_id = row['image_id']
        if key not in expected or image_id in groups[key]:
            raise ValueError(f'Unexpected or duplicated row {key}, {image_id}')
        values = {name: float(row[name]) for name in METRICS}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f'Non-finite metric for {key}, {image_id}')
        metadata = (row['scene_id'], row['gt_sha256'], row['mask_sha256'])
        if image_id in identity and identity[image_id] != metadata:
            raise ValueError(f'Image identity, GT, or mask mismatch for {image_id}')
        identity[image_id] = metadata
        groups[key][image_id] = values
    if set(groups) != expected or len(per_image) != 9810:
        raise ValueError('Expected exactly 15 configurations and 9810 rows')
    for key in expected:
        ids = set(groups[key])
        if len(ids) != 654:
            raise ValueError(f'Expected 654 images for {key}')
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f'Unpaired Test images for {key}')

    totals = {}
    for row in summary:
        key = (row['model'], int(row['width']), int(row['height']))
        if key not in expected or key in totals or int(row['n_images']) != 654:
            raise ValueError(f'Unexpected or duplicated summary {key}')
        values = {name: float(row[name]) for name in METRICS}
        for metric, value in values.items():
            recomputed = math.fsum(item[metric] for item in groups[key].values()) / 654
            if not math.isfinite(value) or not math.isclose(value, recomputed, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f'Summary mismatch for {key}: {metric}')
        totals[key] = values
    if set(totals) != expected or len(summary) != 15:
        raise ValueError('Expected exactly 15 summary rows')

    output = []
    for model in MODELS:
        reference = totals[(model, 640, 480)]
        for width, height in SIZES:
            values = totals[(model, width, height)]
            base = totals[('dav2_pretrained', width, height)]
            row = {'model': model, 'width': width, 'height': height, 'n_images': 654, **values}
            for name in ERRORS:
                row[f'{name}_change'] = values[name] - reference[name]
                row[f'{name}_change_pct'] = 100 * (values[name] - reference[name]) / reference[name]
                row[f'{name}_finetune_improvement'] = (base[name] - values[name]) if model == 'dav2_finetuned' else ''
                row[f'{name}_finetune_improvement_pct'] = 100 * (base[name] - values[name]) / base[name] if model == 'dav2_finetuned' else ''
            row['delta1_change_pp'] = 100 * (values['delta1'] - reference['delta1'])
            row['delta1_finetune_improvement_pp'] = 100 * (values['delta1'] - base['delta1']) if model == 'dav2_finetuned' else ''
            row['delta1_finetune_improvement_pct'] = 100 * (values['delta1'] - base['delta1']) / base['delta1'] if model == 'dav2_finetuned' else ''
            for metric in METRICS:
                candidates = {name: totals[(name, width, height)][metric] for name in MODELS}
                optimum = max(candidates.values()) if metric == 'delta1' else min(candidates.values())
                row[f'{metric}_best_models'] = '|'.join(name for name, value in candidates.items() if value == optimum)
            output.append(row)

    pairs = []
    for width, height in SIZES:
        for left, right in itertools.combinations(MODELS, 2):
            a, b = groups[(left, width, height)], groups[(right, width, height)]
            item = {'width': width, 'height': height, 'model_a': left, 'model_b': right, 'n_images': len(a)}
            for metric in METRICS:
                diffs = [b[image_id][metric] - a[image_id][metric] for image_id in sorted(a)]
                item[f'{metric}_mean_b_minus_a'] = math.fsum(diffs) / len(diffs)
                better = sum(d > 0 if metric == 'delta1' else d < 0 for d in diffs)
                item[f'{metric}_b_better_count'] = better
                item[f'{metric}_b_better_pct'] = 100 * better / len(diffs)
                item[f'{metric}_equal_count'] = sum(d == 0 for d in diffs)
            pairs.append(item)
    return output, pairs


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    inputs = [ROOT / 'results/metrics/per_image.csv', ROOT / 'results/metrics/summary.csv',
              ROOT / 'results/logs/evaluation_run.json', ROOT / 'results/logs/training_run.json']
    run = json.loads(inputs[2].read_text(encoding='utf-8'))
    training = json.loads(inputs[3].read_text(encoding='utf-8'))
    if training['status'] != 'complete' or training['best_epoch'] != 9:
        raise ValueError('Unexpected training run or checkpoint selection')
    comparison, pairs = analyze(read_csv(inputs[1]), read_csv(inputs[0]), run)
    write_csv(ROOT / 'results/metrics/comparison.csv', comparison)
    write_csv(ROOT / 'results/metrics/paired_comparison.csv', pairs)
    print('Validated 15 configurations, 9810 rows and per-image aggregation.')
    print('Source SHA-256:', {str(path.relative_to(ROOT)): sha256(path) for path in inputs})
    for row in pairs:
        if row['model_a'] == 'dav2_pretrained' and row['model_b'] == 'dav2_finetuned':
            print(f"{row['width']}x{row['height']}: lower AbsRel {row['absrel_b_better_count']}/{row['n_images']} ({row['absrel_b_better_pct']:.2f}%)")


if __name__ == '__main__':
    main()
