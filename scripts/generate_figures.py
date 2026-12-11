"""Generate article figures from saved experiment results and selected archives."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plots import (ARTICLE_MODELS, ARTICLE_SIZES, ARTICLE_STYLE,
                       article_architecture_figure, article_error_figure,
                       article_improvement_figure, article_metrics_figure,
                       article_paired_figure, article_qualitative_figure)
from scripts.analyze_results import analyze, read_csv

SHOWN_SIZES = ((640, 480), (320, 240), (80, 60))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(root):
    summary_path = root / 'results/metrics/summary.csv'
    image_path = root / 'results/metrics/per_image.csv'
    comparison_path = root / 'results/metrics/comparison.csv'
    pairs_path = root / 'results/metrics/paired_comparison.csv'
    run_path = root / 'results/logs/evaluation_run.json'
    training_path = root / 'results/logs/training_run.json'
    selection_path = root / 'results/predictions/test_examples/selection.json'
    sources = [summary_path, image_path, comparison_path, pairs_path, run_path, training_path, selection_path,
               root / 'src/plots.py', root / 'scripts/generate_figures.py', root / 'scripts/analyze_results.py']
    summary_rows, per_image = read_csv(summary_path), read_csv(image_path)
    run = json.loads(run_path.read_text(encoding='utf-8'))
    calculated_comparison, calculated_pairs = analyze(summary_rows, per_image, run)
    training = json.loads(training_path.read_text(encoding='utf-8'))
    if training.get('status') != 'complete' or training.get('best_epoch') != 9:
        raise ValueError('Training report does not match the final checkpoint')

    comparison_rows, pair_rows = read_csv(comparison_path), read_csv(pairs_path)
    # Regenerated tables must match the saved analysis exactly, including direction and counts.
    for saved, calculated in ((comparison_rows, calculated_comparison), (pair_rows, calculated_pairs)):
        if len(saved) != len(calculated):
            raise ValueError('Analysis tables have the wrong number of rows')
        for actual, expected in zip(saved, calculated):
            if actual != {key: str(value) for key, value in expected.items()}:
                raise ValueError('Analysis tables do not match the saved experiment')

    summary = {(r['model'], int(r['width']), int(r['height'])):
               {key: float(r[key]) for key in ('mae', 'rmse', 'absrel', 'delta1')} for r in summary_rows}
    comparison = {(r['model'], int(r['width']), int(r['height'])):
                  {'absrel_finetune_improvement_pct': float(r['absrel_finetune_improvement_pct'])}
                  for r in comparison_rows if r['model'] == 'dav2_finetuned'}
    pairs = {(int(r['width']), int(r['height'])): {'absrel_b_better_pct': float(r['absrel_b_better_pct'])}
             for r in pair_rows if r['model_a'] == 'dav2_pretrained' and r['model_b'] == 'dav2_finetuned'}
    if set(pairs) != set(ARTICLE_SIZES):
        raise ValueError('Missing paired comparison')

    selection = json.loads(selection_path.read_text(encoding='utf-8'))['images']
    if selection != run['examples'] or len(selection) != 3 or len(set(selection.values())) != 3:
        raise ValueError('Examples differ from the preselected Test scenes')
    rows_by_key = {(r['model'], int(r['width']), int(r['height']), r['image_id']): r for r in per_image}
    examples, rgb_refs, gt_refs = {}, {}, {}
    maximum_error = 0.0
    for model in ARTICLE_MODELS:
        for width, height in ARTICLE_SIZES:
            for image_id, scene in selection.items():
                key = (model, width, height, image_id)
                path = selection_path.parent / f'{model}_{width}x{height}_{image_id}.npz'
                sources.append(path)
                with np.load(path, allow_pickle=False) as archive:
                    if set(archive.files) != {'rgb', 'gt', 'prediction'}:
                        raise ValueError(f'Unexpected archive fields: {path}')
                    item = {field: archive[field].copy() for field in archive.files}
                rgb, gt, pred = item['rgb'], item['gt'], item['prediction']
                if (rgb.shape != (height, width, 3) or rgb.dtype != np.uint8 or
                        gt.shape != (480, 640) or pred.shape != gt.shape or
                        gt.dtype != np.float32 or pred.dtype != np.float32 or
                        not np.isfinite(gt).all() or not np.isfinite(pred).all()):
                    raise ValueError(f'Invalid image or depth array: {path}')
                row = rows_by_key[key]
                mask = np.isfinite(gt) & (gt > 0) & (gt <= 10)
                if row['scene_id'] != scene or not mask.any() or not (pred[mask] > 0).all():
                    raise ValueError(f'Wrong scene, mask or prediction: {path}')
                if sha256_array(gt) != row['gt_sha256'] or sha256_array(mask) != row['mask_sha256']:
                    raise ValueError(f'GT or mask does not match saved per-image results: {path}')
                if image_id in gt_refs and not np.array_equal(gt, gt_refs[image_id]):
                    raise ValueError(f'GT differs between configurations: {path}')
                gt_refs[image_id] = gt
                ref_key = (width, height, image_id)
                if ref_key in rgb_refs and not np.array_equal(rgb, rgb_refs[ref_key]):
                    raise ValueError(f'RGB differs between models: {path}')
                rgb_refs[ref_key] = rgb
                maximum_error = max(maximum_error, float(np.max(np.abs(pred - gt))))
                examples[key] = item
    return summary, comparison, pairs, examples, selection, math.ceil(maximum_error), sources


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def generate(root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output is not None else root / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    summary, comparison, pairs, examples, selection, error_max, sources = load_inputs(root)
    ids = list(selection)
    specs = [
        ('metrics_by_resolution', lambda: article_metrics_figure(summary), 'Четыре средние метрики по пяти разрешениям'),
        ('finetuning_improvement', lambda: article_improvement_figure(comparison), 'Относительное снижение AbsRel после дообучения'),
        ('paired_improvement', lambda: article_paired_figure(pairs), 'Доля парных изображений с меньшим AbsRel после дообучения'),
        ('qualitative_examples', lambda: article_qualitative_figure(examples, ids, SHOWN_SIZES), 'RGB, эталон и три модели, шкала глубины 0–10 м'),
        ('depth_error_examples', lambda: article_error_figure(examples, ids, SHOWN_SIZES, error_max), f'Абсолютная ошибка, общая шкала 0–{error_max} м'),
        ('architecture', article_architecture_figure, 'Упрощённая схема DAV2 и границы дообучения'),
    ]
    outputs = []
    with plt.rc_context(ARTICLE_STYLE):
        for name, factory, description in specs:
            fig = factory()
            for extension in ('png', 'pdf'):
                path = output / f'{name}.{extension}'
                metadata = {'CreationDate': None, 'ModDate': None} if extension == 'pdf' else {'Software': 'Matplotlib'}
                fig.savefig(path, dpi=300, metadata=metadata)
                outputs.append({'file': str(path.relative_to(root)) if path.is_relative_to(root) else path.name,
                                'description': description, 'format': extension,
                                'sha256': sha256(path)})
            plt.close(fig)
            print(f'Generated {name}.png and {name}.pdf', flush=True)

    manifest = {
        'description': 'Фактические данные этапов 7–9, инференс и обучение не выполняются',
        'command': '.\\.venv\\Scripts\\python.exe scripts/generate_figures.py',
        'output_directory': 'figures/', 'dpi': 300, 'font': 'DejaVu Sans',
        'models': ARTICLE_MODELS, 'sizes_wh': ARTICLE_SIZES,
        'examples': selection, 'example_sizes_wh': SHOWN_SIZES,
        'selection_rule': 'Первые три разные сцены в Test manifest до расчёта метрик',
        'depth_display_range_m': [0, 10], 'absolute_error_display_range_m': [0, error_max],
        'error_scale_basis': 'Округлённый вверх максимум по всем 45 архивам без отсечения',
        'data_sources': [{'file': str(path.relative_to(root)).replace('\\', '/'), 'sha256': sha256(path)} for path in sources],
        'outputs': outputs,
    }
    return manifest


if __name__ == '__main__':
    manifest = generate()
    target = ROOT / 'results/logs/figures_manifest.json'
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Manifest: {target.relative_to(ROOT)}')
