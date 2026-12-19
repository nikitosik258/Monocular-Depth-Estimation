"""Run the three established depth models on IndoorDepth-Curated-20.

Run from the project root: python -m scripts.evaluate_indoor_custom
Outputs are isolated from the NYU experiment; requires local model weights and CUDA.
"""
import csv
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluate import PRETRAINED_SHA256
from src.models import MODEL_SPECS, load_model
from src.plots import custom_depth_figure
from src.train import fingerprints, load_decoder
from src.transforms import RGB_RESOLUTIONS, resize_prediction, resize_rgb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'indoor_depth_custom'
PREDICTIONS = ROOT / 'results/predictions/indoor_depth_custom'
FIGURES = ROOT / 'figures/indoor_depth_custom'
RUN = ROOT / 'results/logs/indoor_depth_custom_run.json'
STATES = ('dav2_pretrained', 'dav2_finetuned', 'zoedepth_n_pretrained')
SELECTED = ('corridor_01', 'kitchen_01', 'living_01', 'office_01', 'stairs_01')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_sources():
    status = json.loads((DATA / 'dataset_status.json').read_text(encoding='utf-8'))
    with (DATA / 'SOURCES.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not status['complete'] or len(rows) != 20 or len({row['id'] for row in rows}) != 20:
        raise ValueError('Dataset is incomplete or contains duplicate IDs')
    if Counter(row['category'] for row in rows) != Counter({'corridor': 4, 'kitchen': 4, 'living_room': 4, 'office': 4, 'stairs': 4}):
        raise ValueError('Unexpected scene categories')
    for row in rows:
        path = (DATA / row['file']).resolve()
        if not path.is_relative_to((DATA / 'images').resolve()) or not path.is_file():
            raise ValueError('Invalid input path')
        digest = sha256(path)
        if row['status'] != 'verified' or digest != row['output_sha256'] or digest != status['files'].get(row['file']):
            raise ValueError(f'Input checksum mismatch: {row["id"]}')
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f'Invalid image: {row["id"]}')
    return sorted(rows, key=lambda row: row['id'])


def main():
    if any(path.exists() for path in (PREDICTIONS, FIGURES, RUN)):
        raise FileExistsError('Custom experiment outputs already exist; do not overwrite')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    sources = read_sources()
    chosen = [row['id'] for row in sources if row['id'] in SELECTED]
    if tuple(chosen) != SELECTED:
        raise ValueError('Missing preselected image')
    # Selection is fixed here, before any predictions are computed.
    weights = {name: sha256(ROOT / 'checkpoints' / spec['directory'] / 'model.safetensors')
               for name, spec in MODEL_SPECS.items()}
    if weights != PRETRAINED_SHA256:
        raise ValueError('Pretrained model hashes differ from the NYU evaluation')
    cp_path = ROOT / 'checkpoints/dav2_finetuned_best.pth'
    cp_hash = sha256(cp_path)
    expected_hash = json.loads((ROOT / 'results/logs/evaluation_run.json').read_text(encoding='utf-8'))['finetuned_checkpoint_sha256']
    if cp_hash != expected_hash:
        raise ValueError('Checkpoint differs from NYU evaluation')
    checkpoint = torch.load(cp_path, map_location='cpu', weights_only=True)
    if (checkpoint['epoch'], checkpoint['revision']) != (9, MODEL_SPECS['dav2']['revision']):
        raise ValueError('Unexpected finetuned model epoch/revision')
    training = json.loads((ROOT / 'results/logs/training_run.json').read_text(encoding='utf-8'))
    PREDICTIONS.mkdir(parents=True)
    FIGURES.mkdir(parents=True)
    records, start, minima, maxima = [], time.perf_counter(), [], []
    try:
        for state in STATES:
            model_name = 'zoedepth' if state == 'zoedepth_n_pretrained' else 'dav2'
            model = load_model(model_name).float().eval()
            if state == 'dav2_finetuned':
                load_decoder(model, checkpoint['decoder'])
                if fingerprints(model) != training['best_fingerprints']:
                    raise ValueError('Finetuned components differ from the training report')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast('cuda', enabled=False):
                for row in sources:
                    rgb = cv2.cvtColor(cv2.imread(str(DATA / row['file'])), cv2.COLOR_BGR2RGB)
                    for width, height in RGB_RESOLUTIONS:
                        image = resize_rgb(rgb, (width, height))
                        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]
                        prediction, shapes = model(tensor, return_shapes=True)
                        if prediction.dtype != torch.float32:
                            raise ValueError('Expected FP32 prediction')
                        depth = resize_prediction(prediction, torch.empty((480, 640)))[0, 0].cpu().numpy()
                        if depth.shape != (480, 640) or not np.isfinite(depth).all() or (depth <= 0).any():
                            raise ValueError(f'Invalid depth: {state}, {row["id"]}, {width}x{height}')
                        filename = f'{state}_{row["id"]}_{width}x{height}.npz'
                        np.savez_compressed(PREDICTIONS / filename, depth=depth)
                        minima.append(float(depth.min()))
                        maxima.append(float(depth.max()))
                        records.append({'image_id': row['id'], 'category': row['category'], 'model': state,
                                        'width': width, 'height': height, 'file': filename, 'shapes': shapes})
                    print(f'{state}: {row["id"]} — {len(records)}/300', flush=True)
            print(f'{state}: peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB', flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        expected = {(r['id'], state, *size) for r in sources for state in STATES for size in RGB_RESOLUTIONS}
        actual = {(r['image_id'], r['model'], r['width'], r['height']) for r in records}
        if len(records) != 300 or actual != expected or len(actual) != 300:
            raise ValueError('Incomplete or duplicate predictions')
        for row in sources:
            if row['id'] not in SELECTED:
                continue
            predictions = {}
            for state in STATES:
                for width, height in RGB_RESOLUTIONS:
                    name = f'{state}_{row["id"]}_{width}x{height}.npz'
                    with np.load(PREDICTIONS / name, allow_pickle=False) as archive:
                        predictions[(state, width, height)] = archive['depth']
            rgb = cv2.cvtColor(cv2.imread(str(DATA / row['file'])), cv2.COLOR_BGR2RGB)
            fig = custom_depth_figure(rgb, predictions, row['id'], f'{row["author"]} · {row["license"]}')
            for extension in ('png', 'pdf'):
                fig.savefig(FIGURES / f'{row["id"]}.{extension}', dpi=300)
            plt.close(fig)
        run = {'status': 'complete', 'dataset': 'indoor_depth_custom', 'images': len(sources),
               'counts_by_category': dict(Counter(row['category'] for row in sources)),
               'selected_before_inference': list(SELECTED), 'n_predictions': len(records),
               'seed_selection_rule': 'First numbered image in each of five categories, fixed before inference',
               'protocol': 'FP32 inference_mode; INTER_AREA; native model processor; ZoeDepth flip averaging; bilinear output 640x480; no GT calibration',
               'display_depth_m': [0, 10], 'min_prediction_m': min(minima), 'max_prediction_m': max(maxima),
               'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
               'duration_seconds': time.perf_counter() - start, 'pretrained_sha256': weights,
               'checkpoint_sha256': cp_hash, 'checkpoint_epoch': checkpoint['epoch'],
               'model_specs': MODEL_SPECS, 'dataset_status_sha256': sha256(DATA / 'dataset_status.json'),
               'sources_csv_sha256': sha256(DATA / 'SOURCES.csv'), 'records': records}
        RUN.write_text(json.dumps(run, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'Complete: {len(records)} predictions, {run["duration_seconds"]:.1f} s', flush=True)
    except Exception:
        print('Run interrupted; partial outputs retained for inspection; no completion report written.', flush=True)
        raise


if __name__ == '__main__':
    main()
