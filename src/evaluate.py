"""Pretrained Validation baseline and final Test resolution grid."""
import csv
import gc
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.dataset import NYUDepthDataset
from src.metrics import METRIC_NAMES, depth_metrics, MetricAccumulator
from src.models import load_model, MODEL_SPECS
from src.transforms import DepthTransform, RGB_RESOLUTIONS, resize_prediction
from src.plots import save_baseline_examples

ROOT = Path(__file__).resolve().parents[1]


def technical_check(model, device='cuda', samples=2, root=ROOT):
    """Check every approved RGB resolution on the same first Validation frames."""
    results = []
    for size in RGB_RESOLUTIONS:
        dataset = NYUDepthDataset('val', DepthTransform(size), root=root)
        try:
            for idx in range(min(samples, len(dataset))):
                item = dataset[idx]
                if device.startswith('cuda'):
                    torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    output, shapes = model(item['rgb'].unsqueeze(0), return_shapes=True)
                    output = resize_prediction(output, item['depth'])
                    depth_metrics(output, item['depth'].unsqueeze(0).to(device), item['mask'].unsqueeze(0).to(device))
                results.append({'model': model.name, 'image_id': item['image_id'], 'rgb_size_wh': list(size),
                                **shapes, 'output_gt_shape': list(output.shape),
                                'depth_min_m': float(output.min().item()), 'depth_max_m': float(output.max().item()),
                                'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                                'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device.startswith('cuda') else None})
        finally:
            dataset.close()
    return results


def evaluate_one_model(name, device='cuda', collect_examples=True, root=ROOT):
    """Evaluate one pretrained model on all Validation examples, no crop/clipping."""
    model = load_model(name, device=device, root=root).eval()
    torch.cuda.empty_cache() if device.startswith('cuda') else None
    checks = technical_check(model, device=device, root=root)
    dataset = NYUDepthDataset('val', DepthTransform((640, 480)), root=root)
    accumulator = MetricAccumulator()
    rows, examples = [], []
    try:
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        if device.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for number, batch in enumerate(loader, 1):
                raw = model(batch['rgb'])
                prediction = resize_prediction(raw, batch['depth'])
                gt = batch['depth'].to(device)
                mask = batch['mask'].to(device)
                metrics = depth_metrics(prediction, gt, mask)
                accumulator.update(metrics)
                rows.append({'model': name, 'model_id': MODEL_SPECS[name]['id'],
                             'revision': MODEL_SPECS[name]['revision'], 'image_id': batch['image_id'][0],
                             'scene_id': batch['scene_id'][0], **{k: float(v[0].item()) for k, v in metrics.items()}})
                if collect_examples and len(examples) < 3 and batch['scene_id'][0] not in {x['scene_id'] for x in examples}:
                    examples.append({'image_id': batch['image_id'][0], 'scene_id': batch['scene_id'][0],
                                     'rgb': batch['rgb'][0].permute(1,2,0).numpy(),
                                     'gt': batch['depth'][0,0].numpy(), 'prediction': prediction[0,0].cpu().numpy()})
                if number % 10 == 0: print(f'{name}: {number}/{len(dataset)}', flush=True)
        if accumulator.count != len(dataset): raise RuntimeError('Incomplete validation run')
        peak = {'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device.startswith('cuda') else None}
        summary = {'model': name, 'model_id': MODEL_SPECS[name]['id'], 'revision': MODEL_SPECS[name]['revision'],
                   'n_images': accumulator.count, **accumulator.compute(), **peak}
        info = {'parameters': sum(p.numel() for p in model.parameters()), 'technical_checks': checks}
        if name == 'dav2':
            info['components'] = {key: sum(p.numel() for p in getattr(model.model,key).parameters()) for key in ('backbone','neck','head')}
        return rows, summary, info, examples
    finally:
        dataset.close()
        del model
        gc.collect()
        if device.startswith('cuda'): torch.cuda.empty_cache()


def run_baseline(root=ROOT, device='cuda'):
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; baseline requested on GPU')
    all_rows, summaries, audit = [], [], {}
    for name in ('dav2', 'zoedepth'):
        rows, summary, info, examples = evaluate_one_model(name, device=device, root=root)
        all_rows.extend(rows); summaries.append(summary); audit[name] = info
        save_baseline_examples(name, examples, root=root)
    if {r['image_id'] for r in all_rows if r['model']=='dav2'} != {r['image_id'] for r in all_rows if r['model']=='zoedepth'}:
        raise RuntimeError('Validation image IDs differ between models')
    output = Path(root)/'results/metrics'
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('baseline_validation_per_image.csv', all_rows), ('baseline_validation.csv', summaries)):
        with (output/filename).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    (Path(root)/'results/logs/baseline_technical_checks.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    return summaries


TEST_MODELS = {
    'dav2_pretrained': 'dav2',
    'dav2_finetuned': 'dav2',
    'zoedepth_n_pretrained': 'zoedepth',
}
PRETRAINED_SHA256 = {
    'dav2': 'e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3',
    'zoedepth': 'b616e347efc30e64822be28d2464c2fcd0b665b5fdbc9a135d53d168c31c77ab',
}


def _verify_finetuned(model, checkpoint, root):
    from src.train import fingerprints, load_decoder, validate

    report = json.loads((root / 'results/logs/training_run.json').read_text(encoding='utf-8'))
    revision = MODEL_SPECS['dav2']['revision']
    if (report['status'], report['best_epoch'], report['revision']) != ('complete', 9, revision):
        raise ValueError('Training report does not identify the approved epoch and revision')
    if (checkpoint['epoch'], checkpoint['revision']) != (9, revision):
        raise ValueError('Unexpected best checkpoint epoch or revision')
    before = fingerprints(model)
    if before != report['pretrained_fingerprints']:
        raise ValueError('Unexpected pretrained component hashes')
    load_decoder(model, checkpoint['decoder'])
    after = fingerprints(model)
    if after != report['best_fingerprints'] or after['backbone'] != before['backbone']:
        raise ValueError('Unexpected component hashes after loading decoder')
    if any(after[name] == before[name] for name in ('neck', 'head')):
        raise ValueError('Decoder components must differ from pretrained weights')
    dataset = NYUDepthDataset('val', root=root)
    try:
        actual = validate(model, DataLoader(dataset, batch_size=1, num_workers=0))
    finally:
        dataset.close()
    with (root / 'results/metrics/finetuned_validation.csv').open(encoding='utf-8', newline='') as stream:
        expected = next(row for row in csv.DictReader(stream) if row['model'] == 'dav2_finetuned')
    differences = {name: abs(actual[name] - float(expected[name])) for name in METRIC_NAMES}
    if (actual['n_images'] != 100 or int(expected['n_images']) != 100 or int(expected['epoch']) != 9
            or max(differences.values()) > 1e-6):
        raise ValueError(f'Validation checkpoint verification failed: {differences}')
    return {'epoch': 9, 'revision': revision, 'pretrained_components': before,
            'checkpoint_components': after, 'validation': actual, 'absolute_differences': differences}


def _test_batch(model, batch):
    import hashlib

    gt, mask = batch['depth'], batch['mask']
    mask_hash = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
    gt_hash = hashlib.sha256(gt.numpy().tobytes()).hexdigest()
    if gt.shape != (1, 1, 480, 640):
        raise ValueError('Expected full original Test depth grid')
    prediction, shapes = model(batch['rgb'], return_shapes=True)
    if prediction.dtype != torch.float32:
        raise ValueError('Expected float32 prediction')
    prediction = resize_prediction(prediction, gt)
    values = depth_metrics(prediction, gt.cuda(), mask.cuda())
    return prediction, values, shapes, gt_hash, mask_hash


def audit_test_tables(rows, summaries, expected):
    """Check all configuration keys, image/scene coverage, GT, masks and means."""
    groups = {}
    references = {}
    for row in rows:
        key = (row['model'], int(row['width']), int(row['height']))
        group = groups.setdefault(key, {})
        image_id = row['image_id']
        if image_id in group or expected.get(image_id) != row['scene_id']:
            raise ValueError(f'Duplicate or unexpected Test image/scene: {key}, {image_id}')
        hashes = (row['gt_sha256'], row['mask_sha256'])
        if references.setdefault(image_id, hashes) != hashes:
            raise ValueError(f'Ground truth or mask changed: {image_id}')
        if not all(math.isfinite(float(row[name])) for name in METRIC_NAMES):
            raise ValueError(f'Non-finite metrics: {key}, {image_id}')
        group[image_id] = row
    keys = {(name, *size) for name in TEST_MODELS for size in RGB_RESOLUTIONS}
    if groups.keys() != keys or len(rows) != len(keys) * len(expected) or len(summaries) != len(keys):
        raise ValueError('Wrong number of configurations or per-image rows')
    seen = set()
    for summary in summaries:
        key = (summary['model'], int(summary['width']), int(summary['height']))
        if key in seen or key not in groups or groups[key].keys() != expected.keys():
            raise ValueError(f'Duplicate configuration or incomplete Test coverage: {key}')
        seen.add(key)
        if int(summary['n_images']) != len(expected):
            raise ValueError(f'Wrong summary image count: {key}')
        for name in METRIC_NAMES:
            mean = math.fsum(float(row[name]) for row in groups[key].values()) / len(expected)
            if not math.isclose(mean, float(summary[name]), abs_tol=1e-12, rel_tol=0):
                raise ValueError(f'Aggregate {name} differs from per-image results: {key}')
    return {'configurations': len(keys), 'rows': len(rows), 'images_per_configuration': len(expected),
            'matching_test_ids_scenes_gt_and_masks': True, 'finite_metrics': True,
            'duplicates': 0, 'missing_images': 0, 'aggregates_recomputed': True}


def run_test_evaluation(root=ROOT):
    """Run the approved Test grid sequentially on CUDA in FP32."""
    import time
    from importlib.metadata import version
    import numpy as np
    from scipy.io import loadmat
    import yaml
    from scripts.download_data import sha256
    from src.train import write_csv, write_json

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the Test experiment')
    root = Path(root)
    started = time.perf_counter()
    config = yaml.safe_load((root / 'configs/evaluation.yaml').read_text(encoding='utf-8'))
    states = config['model_states']
    if (tuple(tuple(size) for size in config['rgb_resolutions_wh']) != RGB_RESOLUTIONS
            or [state['id'] for state in states] != list(TEST_MODELS)):
        raise ValueError('Unexpected Test experiment grid')
    for state in states:
        spec = MODEL_SPECS[TEST_MODELS[state['id']]]
        if (state['model_id'], state['revision']) != (spec['id'], spec['revision']):
            raise ValueError(f'Model revision mismatch for {state["id"]}')
    paths = {name: root / 'checkpoints' / spec['directory'] for name, spec in MODEL_SPECS.items()}
    weights = {name: {file: sha256(path / file) for file in
                      ('model.safetensors', 'config.json', 'preprocessor_config.json')}
               for name, path in paths.items()}
    if any(weights[name]['model.safetensors'] != digest for name, digest in PRETRAINED_SHA256.items()):
        raise ValueError('Pretrained weight hash differs from stage 6')
    checkpoint_path = root / states[1]['checkpoint']
    checkpoint_hash = sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    manifest_path = root / config['dataset']['test_manifest']
    with manifest_path.open(encoding='utf-8', newline='') as stream:
        records = list(csv.DictReader(stream))
    split_path = root / 'data/raw/splits.mat'
    official = {int(i) - 1 for i in loadmat(split_path)['testNdxs'].ravel()}
    expected = {row['image_id']: row['scene_id'] for row in records}
    if (len(records) != len(expected) or len(official) != 654
            or {int(row['python_index']) for row in records} != official
            or any(row['official_split'] != 'test' for row in records)):
        raise ValueError('Test manifest does not match the official split')

    selected = {}
    for row in records:
        if row['scene_id'] not in selected.values():
            selected[row['image_id']] = row['scene_id']
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise ValueError('Need three distinct Test scenes')
    output = root / config['outputs']['prediction_dir'] / 'test_examples'
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'selection.json', {
        'rule': 'First three distinct scenes in fixed Test manifest order, one image per scene',
        'images': selected,
    })
    print('Examples selected:', selected, flush=True)

    model = load_model('dav2', root=root).float().eval()
    preflight = _verify_finetuned(model, checkpoint, root)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('Epoch 9 Validation preflight passed:', preflight['absolute_differences'], flush=True)

    rows, summaries, configurations = [], [], []
    for state in states:
        name = state['id']
        model = load_model(TEST_MODELS[name], root=root).float().eval()
        if name == 'dav2_finetuned':
            from src.train import load_decoder
            load_decoder(model, checkpoint['decoder'])
        for width, height in RGB_RESOLUTIONS:
            begin = time.perf_counter()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            dataset = NYUDepthDataset('test', DepthTransform((width, height)), root=root)
            accumulator = MetricAccumulator()
            observed_shapes = set()
            try:
                with torch.inference_mode(), torch.autocast('cuda', enabled=False):
                    for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
                        image_id, scene_id = batch['image_id'][0], batch['scene_id'][0]
                        try:
                            pred, values, shapes, gt_hash, mask_hash = _test_batch(model, batch)
                        except (RuntimeError, ValueError) as error:
                            raise RuntimeError(f'{name} {width}x{height}, Test image {image_id}: {error}') from error
                        accumulator.update(values)
                        observed_shapes.add(json.dumps(shapes, sort_keys=True))
                        row = {'model': name, 'model_id': state['model_id'], 'revision': state['revision'],
                               'width': width, 'height': height, 'image_id': image_id, 'scene_id': scene_id,
                               'gt_sha256': gt_hash, 'mask_sha256': mask_hash,
                               **{key: float(value.item()) for key, value in values.items()}}
                        rows.append(row)
                        if image_id in selected:
                            np.savez_compressed(output / f'{name}_{width}x{height}_{image_id}.npz',
                                                rgb=batch['rgb'][0].permute(1, 2, 0).numpy(),
                                                gt=batch['depth'][0, 0].numpy(),
                                                prediction=pred[0, 0].cpu().numpy())
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                summaries.append({'model': name, 'model_id': state['model_id'], 'revision': state['revision'],
                                  'width': width, 'height': height,
                                  'n_images': accumulator.count, **accumulator.compute()})
                configurations.append({'model': name, 'rgb_size_wh': [width, height],
                                       'tensor_shapes': [json.loads(shape) for shape in sorted(observed_shapes)],
                                       'seconds': elapsed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                       'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
                print(f'{name} {width}x{height}: {accumulator.count} images, {elapsed:.1f} s', flush=True)
            finally:
                dataset.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    checks = audit_test_tables(rows, summaries, expected)
    for filename, table in (('per_image_metrics', rows), ('aggregate_metrics', summaries)):
        write_csv(root / config['outputs'][filename], table)
    if sha256(checkpoint_path) != checkpoint_hash:
        raise RuntimeError('Best checkpoint changed during evaluation')
    audit = {'status': 'complete', 'config': config, 'configurations': configurations,
             'duration_seconds': time.perf_counter() - started, 'device': torch.cuda.get_device_name(),
             'precision': 'float32', 'cuda': torch.version.cuda, 'zoe_flip_averaging': True,
             'versions': {name: version(name) for name in ('torch', 'torchvision', 'transformers', 'numpy', 'opencv-python', 'h5py')},
             'validation_preflight': preflight, 'pretrained_sha256': weights,
             'finetuned_checkpoint_sha256': checkpoint_hash, 'test_manifest_sha256': sha256(manifest_path),
             'official_splits_sha256': sha256(split_path), 'examples': selected, 'checks': checks}
    write_json(root / config['outputs']['run_metadata'], audit)
    return summaries


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run the approved Test grid on CUDA')
    parser.add_argument('--test-grid', action='store_true', required=True)
    parser.parse_args()
    run_test_evaluation()

