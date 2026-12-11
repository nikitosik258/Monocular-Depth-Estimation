"""Fine-tune the DAV2 decoder on the fixed NYU Train/Validation split."""
import argparse
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.dataset import NYUDepthDataset
from src.losses import masked_l1_loss
from src.metrics import METRIC_NAMES, MetricAccumulator, depth_metrics
from src.models import MODEL_SPECS, load_model
from src.transforms import DepthTransform, resize_prediction

ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def freeze_backbone(model):
    model.requires_grad_(False)
    model.model.neck.requires_grad_(True)
    model.model.head.requires_grad_(True)
    set_training(model)


def set_training(model):
    model.train()
    model.model.backbone.eval()


def fingerprint(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fingerprints(model):
    return {name: fingerprint(getattr(model.model, name)) for name in ('backbone', 'neck', 'head')}


def decoder_state(model):
    return {name: {key: value.detach().cpu() for key, value in getattr(model.model, name).state_dict().items()}
            for name in ('neck', 'head')}


def load_decoder(model, state):
    for name in ('neck', 'head'):
        getattr(model.model, name).load_state_dict(state[name])


def peak_memory():
    mib = 1024 ** 2
    return {'peak_allocated_mib': torch.cuda.max_memory_allocated() / mib,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / mib}


def train_epoch(model, batches, optimizer, scaler, accumulation=1):
    set_training(model)
    batches = iter(batches)
    params = optimizer.param_groups[0]['params']
    total_error = total_pixels = skipped = steps = 0
    while group := list(islice(batches, accumulation)):
        counts = [int(batch['mask'].sum()) for batch in group]
        pixels = sum(counts)
        if pixels == 0:
            raise ValueError('Empty effective training batch')
        optimizer.zero_grad(set_to_none=True)
        for batch, count in zip(group, counts):
            gt, mask = batch['depth'].cuda(), batch['mask'].cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                raw = model(batch['rgb'])
            loss = masked_l1_loss(resize_prediction(raw.float(), gt), gt, mask)
            scaler.scale(loss * (count / pixels)).backward()
            total_error += loss.item() * count
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        steps += 1
        total_pixels += pixels
    if not steps:
        raise ValueError('Empty training loader')
    return {'train_loss': total_error / total_pixels, 'optimizer_steps': steps - skipped,
            'amp_skipped_steps': skipped, 'gradients_finite': bool(torch.stack([
                torch.isfinite(param.grad).all() for param in params if param.grad is not None
            ]).all().item()), 'amp_output_dtype': str(raw.dtype)}


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    accumulator = MetricAccumulator()
    total_error = pixels = 0
    for batch in loader:
        gt, mask = batch['depth'].cuda(), batch['mask'].cuda()
        pred = resize_prediction(model(batch['rgb']).float(), gt)
        values = depth_metrics(pred, gt, mask)
        count = int(mask.sum())
        total_error += masked_l1_loss(pred, gt, mask).item() * count
        pixels += count
        accumulator.update(values)
    return {'loss': total_error / pixels, **accumulator.compute(), 'n_images': accumulator.count}


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_checkpoint(path, state):
    temp = path.with_suffix('.pth.tmp')
    torch.save(state, temp)
    temp.replace(path)


def loader(dataset, batch_size, seed=None):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None,
                      generator=generator, num_workers=0)


def make_optimizer(model, config):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=config['optimizer']['learning_rate'],
                             weight_decay=config['optimizer']['weight_decay'])


def smoke(config, train_set):
    effective_batch = config['training']['batch_size']
    if effective_batch != 4:
        raise ValueError('Stage 7 requires an effective batch size of 4')
    for size in (effective_batch, 2, 1):
        model = optimizer = None
        try:
            seed_all(config['seed'])
            model = load_model('dav2')
            freeze_backbone(model)
            before = fingerprints(model)
            optimizer = make_optimizer(model, config)
            scaler = torch.amp.GradScaler('cuda', init_scale=1024)
            torch.cuda.reset_peak_memory_stats()
            stats = train_epoch(model, islice(loader(train_set, size, config['seed']), 4 // size),
                                optimizer, scaler, 4 // size)
            after = fingerprints(model)
            stats.update(batch_size=size, accumulation=4 // size, **peak_memory(),
                         backbone_unchanged=after['backbone'] == before['backbone'],
                         backbone_without_grad=all(p.grad is None for p in model.model.backbone.parameters()),
                         backbone_eval=not model.model.backbone.training,
                         neck_changed=after['neck'] != before['neck'], head_changed=after['head'] != before['head'])
            if not all(stats[key] for key in ('optimizer_steps', 'gradients_finite', 'backbone_unchanged',
                                              'backbone_without_grad', 'backbone_eval', 'neck_changed', 'head_changed')):
                raise RuntimeError(f'Smoke verification failed: {stats}')
            return stats
        except torch.OutOfMemoryError:
            print(f'CUDA OOM in smoke test, batch {size}', flush=True)
        finally:
            del model, optimizer
            torch.cuda.empty_cache()
    raise RuntimeError('Smoke test exceeded VRAM even at batch size 1')


def run(resume=False):
    started = time.perf_counter()
    config = yaml.safe_load((ROOT / 'configs/training.yaml').read_text(encoding='utf-8'))
    seed = config['seed']
    training = config['training']
    logs = ROOT / config['outputs']['log_dir']
    metrics = ROOT / 'results/metrics'
    best_path = ROOT / training['checkpoint']['best_path']
    last_path = ROOT / training['checkpoint']['last_path']
    run_path = logs / 'training_run.json'
    if last_path.exists() != resume:
        raise RuntimeError('Use --resume if and only if the last checkpoint exists')
    train_set = NYUDepthDataset('train', DepthTransform(training=True))
    val_set = NYUDepthDataset('val')
    if (len(train_set), len(val_set)) != (695, 100):
        raise ValueError('Unexpected Train/Validation sizes')
    try:
        if resume:
            saved = torch.load(last_path, map_location='cpu', weights_only=True)
            data = saved['run']
            if data['config'] != config:
                raise ValueError('Training config differs from the last checkpoint')
        else:
            smoke_result = smoke(config, train_set)
            print('Smoke:', json.dumps(smoke_result), flush=True)
            data = {'config': config, 'smoke': smoke_result, 'history': [], 'best_epoch': None,
                    'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
                    'cuda': torch.version.cuda, 'revision': MODEL_SPECS['dav2']['revision']}
        seed_all(seed)
        model = load_model('dav2')
        freeze_backbone(model)
        original = fingerprints(model)
        val_loader = loader(val_set, 1)
        optimizer = make_optimizer(model, config)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['scheduler']['t_max'])
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        if resume:
            if original != data['pretrained_fingerprints']:
                raise ValueError('Pretrained model differs from saved run')
            load_decoder(model, saved['decoder'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            scaler.load_state_dict(saved['scaler'])
            best_state = saved['best_decoder']
        else:
            data['pretrained_fingerprints'] = original
            baseline = validate(model, val_loader)
            with (metrics / 'baseline_validation.csv').open(encoding='utf-8', newline='') as stream:
                expected = next(row for row in csv.DictReader(stream) if row['model'] == 'dav2')
            errors = {key: abs(baseline[key] - float(expected[key])) for key in METRIC_NAMES}
            if max(errors.values()) > 1e-5 or baseline['n_images'] != int(expected['n_images']):
                raise RuntimeError(f'Baseline differs from stage 6: {errors}')
            data.update(baseline=baseline, baseline_absolute_differences=errors)
            print('Baseline verified:', json.dumps(baseline), flush=True)
        batch_size = data['smoke']['batch_size']
        patience = training['early_stopping']['patience']
        history = data['history']
        if resume and history:
            write_csv(logs / 'training.csv', history)
        previous_seconds = data.get('total_seconds', 0)
        data['status'] = 'running'
        write_json(run_path, data)
        for epoch in range(len(history) + 1, training['max_epochs'] + 1):
            if data['best_epoch'] and epoch - 1 - data['best_epoch'] >= patience:
                break
            epoch_start = time.perf_counter()
            torch.manual_seed(seed + epoch)
            torch.cuda.reset_peak_memory_stats()
            lr = optimizer.param_groups[0]['lr']
            stats = train_epoch(model, loader(train_set, batch_size, seed + epoch), optimizer,
                                scaler, data['smoke']['accumulation'])
            val = validate(model, val_loader)
            row = {'epoch': epoch, **stats, **{f'val_{k}': v for k, v in val.items()},
                   'learning_rate': lr, 'epoch_seconds': time.perf_counter() - epoch_start, **peak_memory()}
            history.append(row)
            if data['best_epoch'] is None or val['absrel'] < history[data['best_epoch'] - 1]['val_absrel']:
                data['best_epoch'] = epoch
                best_state = decoder_state(model)
            scheduler.step()
            data['total_seconds'] = previous_seconds + time.perf_counter() - started
            save_checkpoint(last_path, {'run': data, 'decoder': decoder_state(model), 'best_decoder': best_state,
                                        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                                        'scaler': scaler.state_dict()})
            if epoch == data['best_epoch']:
                save_checkpoint(best_path, {'decoder': best_state, 'epoch': epoch, 'revision': data['revision']})
            write_csv(logs / 'training.csv', history)
            write_json(run_path, data)
            print(f'Epoch {epoch}: Train L1 {stats["train_loss"]:.5f}, Val AbsRel {val["absrel"]:.5f}, '
                  f'{row["epoch_seconds"]:.1f} s, peak {row["peak_allocated_mib"]:.0f} MiB', flush=True)

        data['last_fingerprints'] = fingerprints(model)
        if data['last_fingerprints']['backbone'] != original['backbone']:
            raise RuntimeError('Backbone changed during training')
        save_checkpoint(best_path, {'decoder': best_state, 'epoch': data['best_epoch'], 'revision': data['revision']})
        del optimizer, scheduler, model
        if resume:
            del saved
        torch.cuda.empty_cache()
        best = torch.load(best_path, map_location='cpu', weights_only=True)
        model = load_model('dav2')
        load_decoder(model, best['decoder'])
        verified = fingerprints(model)
        if verified['backbone'] != original['backbone'] or any(verified[k] == original[k] for k in ('neck', 'head')):
            raise RuntimeError('Unexpected parameter changes in the reloaded best model')
        final = validate(model, val_loader)
        if abs(final['absrel'] - history[data['best_epoch'] - 1]['val_absrel']) > 1e-6:
            raise RuntimeError('Reloaded checkpoint does not reproduce best AbsRel')
        write_csv(metrics / 'finetuned_validation.csv', [
            {'model': 'dav2_pretrained', 'epoch': 0, **data['baseline']},
            {'model': 'dav2_finetuned', 'epoch': best['epoch'], **final}])
        from src.plots import save_training_curves
        save_training_curves(history, ROOT / 'figures/training')
        data.update(status='complete', final_validation=final, best_fingerprints=verified,
                    stop_reason='max_epochs' if len(history) == training['max_epochs'] else 'early_stopping',
                    total_seconds=previous_seconds + time.perf_counter() - started)
        write_json(run_path, data)
        print('Finished:', json.dumps(final), flush=True)
    finally:
        train_set.close()
        val_set.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Resume from the most recent completed epoch')
    run(parser.parse_args().resume)
