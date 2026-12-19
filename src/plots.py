"""EDA plots using the fixed manifests and original NYU HDF5 arrays."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np

from scripts.audit_data import depth_hw, rgb_hwc, valid_depth

ROOT = Path(__file__).resolve().parents[1]


def custom_depth_figure(rgb, predictions, image_id, attribution):
    """Qualitative comparison: one image, three models and five RGB sizes."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    sizes = ((640, 480), (480, 360), (320, 240), (160, 120), (80, 60))
    models = (('dav2_pretrained', 'DAV2 исходная'),
              ('dav2_finetuned', 'DAV2 дообученная'),
              ('zoedepth_n_pretrained', 'ZoeDepth-N'))
    fig, axes = plt.subplots(3, 6, figsize=(14, 6.1), constrained_layout=True)
    for row, (model, title) in enumerate(models):
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(title, fontsize=11)
        for col, size in enumerate(sizes, 1):
            depth = predictions[(model, *size)]
            axes[row, col].imshow(depth, cmap='viridis', vmin=0, vmax=10)
            if row == 0:
                axes[row, col].set_title(f'{size[0]}×{size[1]}', fontsize=10)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title('Исходное RGB', fontsize=10)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 10), cmap='viridis'), ax=axes,
                 location='bottom', shrink=.52, pad=.025, label='Предсказанная глубина, м')
    fig.suptitle(f'{image_id} · {attribution}', fontsize=10)
    return fig
RESOLUTIONS = [(640, 480), (480, 360), (320, 240), (160, 120), (80, 60)]


def read_manifests(root=ROOT):
    result = {}
    for name in ('train', 'val', 'test'):
        with (root/'data/manifests'/f'{name}.csv').open(encoding='utf-8', newline='') as stream:
            result[name] = list(csv.DictReader(stream))
    return result


def analyze_eda(parts, root=ROOT):
    """Compute exact fixed-bin depth histograms and masks, streaming Train/Val."""
    bins = np.linspace(0, 10, 101)
    result = {}
    examples = []
    with h5py.File(root/'data/raw/nyu_depth_v2_labeled.mat', 'r') as data:
        for name in ('train', 'val'):
            hist = np.zeros(len(bins)-1, dtype=np.int64)
            ratios = {'depths': [], 'rawDepths': []}
            sum_depth, pixel_count = 0.0, 0
            for row in parts[name]:
                idx = int(row['python_index'])
                for key in ratios:
                    depth = depth_hw(data[key][idx])
                    mask = valid_depth(depth)
                    ratios[key].append(float(mask.mean()))
                    if key == 'depths':
                        values = depth[mask]
                        hist += np.histogram(values, bins=bins)[0]
                        sum_depth += float(values.sum(dtype=np.float64))
                        pixel_count += values.size
                if name == 'val' and len(examples) < 3 and row['scene_id'] not in {x['scene_id'] for x in examples}:
                    examples.append({'matlab_index': int(row['matlab_index']), 'scene_id': row['scene_id'],
                                     'rgb': rgb_hwc(data['images'][idx]), 'depth': depth_hw(data['depths'][idx])})
            result[name] = {'hist': hist, 'bins': bins, 'ratios': ratios,
                            'mean_depth_m': sum_depth / pixel_count, 'pixels': pixel_count}
    return result, examples


def save_figures(parts, analysis, examples, root=ROOT):
    """Write five complementary EDA figures, all with 300 dpi."""
    output = root/'figures/eda'
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
    x = np.arange(3)
    names = ('train','val','test')
    for offset, values, label in [(-0.2, [len(parts[n]) for n in names], 'Images'),
                                  (0.2, [len({r['scene_id'] for r in parts[n]}) for n in names], 'Scenes')]:
        bars = ax.bar(x+offset, values, width=.4, label=label)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(x, ['Train','Validation','Test']); ax.set_ylabel('Count'); ax.legend(); ax.set_ylim(0, 800)
    fig.savefig(output/'split_counts.png', dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,6), constrained_layout=True)
    categories = sorted({r['scene_type'] for n in ('train','val') for r in parts[n]}, key=lambda t: -sum(r['scene_type']==t for n in ('train','val') for r in parts[n]))
    ypos = np.arange(len(categories)); width=.4
    for shift, name in ((-width/2,'train'), (width/2,'val')):
        counts = Counter(r['scene_type'] for r in parts[name]); total = len(parts[name])
        ax.barh(ypos+shift, [100*counts[t]/total for t in categories], height=width, label=name.title())
    ax.set_yticks(ypos, categories); ax.invert_yaxis(); ax.set_xlabel('Images in split (%)'); ax.legend()
    fig.savefig(output/'room_types.png', dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4), constrained_layout=True)
    for name in ('train','val'):
        obj = analysis[name]; hist = obj['hist'].astype(float); widths = np.diff(obj['bins'])
        ax.stairs(hist/hist.sum()/widths, obj['bins'], label=f'{name.title()} (all valid pixels)')
    ax.set(xlabel='Depth (m)', ylabel='Density (1/m)', xlim=(0,10)); ax.legend()
    fig.savefig(output/'depth_distribution.png', dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4), constrained_layout=True)
    samples = [analysis[n]['ratios'][key] for n in ('train','val') for key in ('depths','rawDepths')]
    ax.boxplot(samples, tick_labels=['Train\ndepths','Train\nrawDepths','Val\ndepths','Val\nrawDepths'], showfliers=True)
    ax.set(ylabel='Valid pixel fraction per image', ylim=(0,1.05)); ax.grid(axis='y', alpha=.3)
    fig.savefig(output/'valid_pixels.png', dpi=300); plt.close(fig)

    fig, axes = plt.subplots(len(examples), 2, figsize=(8,3*len(examples)), constrained_layout=True, squeeze=False)
    for line, item in enumerate(examples):
        axes[line,0].imshow(item['rgb']); axes[line,0].set_title(f"RGB #{item['matlab_index']} ({item['scene_id']})")
        im = axes[line,1].imshow(item['depth'], vmin=0, vmax=10, cmap='viridis'); axes[line,1].set_title('Depth (m)')
        for axis in axes[line]: axis.axis('off')
    fig.colorbar(im, ax=axes[:,1].tolist(), label='Depth (m)')
    fig.savefig(output/'rgb_depth_examples.png', dpi=300); plt.close(fig)

    rgb = examples[0]['rgb']
    fig, axes = plt.subplots(1, 5, figsize=(16,3), constrained_layout=True)
    for ax, size in zip(axes, RESOLUTIONS):
        reduced = rgb if size == (640,480) else cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        ax.imshow(reduced, interpolation='nearest'); ax.set_title(f'{size[0]}×{size[1]}'); ax.axis('off')
    fig.suptitle(f"RGB #{examples[0]['matlab_index']}: area downsampling; nearest display")
    fig.savefig(output/'rgb_resolutions.png', dpi=300); plt.close(fig)
    return sorted(str(p.relative_to(root)) for p in output.glob('*.png'))


def summarize_eda(parts, analysis, examples):
    summary = {'split': {}, 'eda_population': 'train and validation only', 'depth_histogram': 'all valid pixels, 100 bins, 0 to 10 m', 'mask': 'finite and 0 < depth <= 10 m', 'example_matlab_indices': [x['matlab_index'] for x in examples]}
    for name in parts:
        rows = parts[name]
        entry = {'images': len(rows), 'scenes': len({r['scene_id'] for r in rows}), 'room_types': dict(sorted(Counter(r['scene_type'] for r in rows).items()))}
        if name != 'test':
            obj = analysis[name]
            entry['mean_valid_depth_m'] = obj['mean_depth_m']
            entry['valid_depth_pixels'] = obj['pixels']
            entry['valid_fraction'] = {key: {'min': min(values), 'mean': float(np.mean(values)), 'max': max(values)} for key, values in obj['ratios'].items()}
        summary['split'][name] = entry
    return summary


def save_summary(summary, root=ROOT):
    path = root/'results/metrics/eda_summary.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return path


def save_baseline_examples(name, examples, root=ROOT):
    """Save RGB, GT and metric prediction with one shared physical scale."""
    if not examples:
        raise ValueError('No real baseline examples provided')
    output = root/'figures/baseline'
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 3*len(examples)), constrained_layout=True, squeeze=False)
    for row, item in enumerate(examples):
        axes[row,0].imshow(item['rgb']); axes[row,0].set_title(f"RGB #{item['image_id']}")
        axes[row,1].imshow(item['gt'], vmin=0, vmax=10, cmap='viridis'); axes[row,1].set_title('GT (m)')
        im = axes[row,2].imshow(item['prediction'], vmin=0, vmax=10, cmap='viridis'); axes[row,2].set_title(f'{name} (m)')
        for ax in axes[row]: ax.axis('off')
    fig.colorbar(im, ax=axes[:,1:].ravel().tolist(), label='Depth (m); display limits only')
    path = output/f'{name}_examples.png'
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


def save_training_curves(history, output):
    """Plot observed loss and Validation metrics by epoch."""
    output.mkdir(parents=True, exist_ok=True)
    epochs = [row['epoch'] for row in history]
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label in [('train_loss', 'Train'), ('val_loss', 'Validation')]:
        axis.plot(epochs, [row[key] for row in history], marker='o', label=label)
    axis.set(xlabel='Epoch', ylabel='Masked L1 (m)', xticks=epochs)
    axis.legend()
    fig.savefig(output / 'loss.png', dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for axis, key, label in zip(axes.flat, ('mae', 'rmse', 'absrel', 'delta1'),
                                ('MAE (m)', 'RMSE (m)', 'AbsRel', 'Delta 1')):
        axis.plot(epochs, [row[f'val_{key}'] for row in history], marker='o')
        axis.set(xlabel='Epoch', ylabel=label)
    fig.savefig(output / 'validation_metrics.png', dpi=300)
    plt.close(fig)


# Article plots use one shared visual identity for the three model states.
ARTICLE_MODELS = {
    'dav2_pretrained': ('DAV2 исходная', '#0072B2', 'o'),
    'dav2_finetuned': ('DAV2 дообученная', '#D55E00', 's'),
    'zoedepth_n_pretrained': ('ZoeDepth-N', '#009E73', '^'),
}
ARTICLE_SIZES = ((640, 480), (480, 360), (320, 240), (160, 120), (80, 60))
ARTICLE_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
    'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
}


def _article_axis(axis):
    axis.set_xticks(range(len(ARTICLE_SIZES)), [f'{w}×{h}' for w, h in ARTICLE_SIZES], rotation=30, ha='right')
    axis.set_xlabel('Разрешение RGB, пикс.')
    axis.grid(axis='y', alpha=.25, linewidth=.5)


def article_metrics_figure(summary):
    """Four metrics for three fixed model states; summary values are per-image means."""
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), layout='constrained')
    settings = [('mae', 'MAE, м'), ('rmse', 'RMSE, м'), ('absrel', 'AbsRel'), ('delta1', 'δ₁')]
    for axis, (metric, label) in zip(axes.flat, settings):
        for model, (name, color, marker) in ARTICLE_MODELS.items():
            data = [summary[(model, *size)][metric] for size in ARTICLE_SIZES]
            axis.plot(range(len(data)), data, color=color, marker=marker, markersize=4,
                      linewidth=1.3, label=name)
        axis.set_ylabel(label)
        _article_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    return fig


def article_improvement_figure(comparison):
    fig, axis = plt.subplots(figsize=(3.45, 2.8), layout='constrained')
    values = [comparison[('dav2_finetuned', *size)]['absrel_finetune_improvement_pct'] for size in ARTICLE_SIZES]
    label, color, marker = ARTICLE_MODELS['dav2_finetuned']
    axis.plot(range(5), values, color=color, marker=marker, linewidth=1.3, label=label)
    axis.set_ylabel('Снижение AbsRel к исходной, %')
    _article_axis(axis)
    axis.legend(frameon=False)
    return fig


def article_paired_figure(pairs):
    fig, axis = plt.subplots(figsize=(3.45, 2.8), layout='constrained')
    values = [pairs[size]['absrel_b_better_pct'] for size in ARTICLE_SIZES]
    label, color, marker = ARTICLE_MODELS['dav2_finetuned']
    axis.plot(range(5), values, color=color, marker=marker, linewidth=1.3, label=label)
    axis.set_ylabel('Изображения с меньшим AbsRel, %')
    axis.set_ylim(0, 100)
    _article_axis(axis)
    axis.legend(title='Относительно исходной DAV2', title_fontsize=6, frameon=False)
    return fig


def article_qualitative_figure(examples, selected_ids, shown_sizes):
    """RGB, GT and predictions; all metric maps use one 0–10 metre scale."""
    rows = [(image_id, size) for image_id in selected_ids for size in shown_sizes]
    fig, axes = plt.subplots(len(rows), 5, figsize=(7.1, 7.8), layout='constrained', squeeze=False)
    headings = ['RGB', 'Эталон', 'DAV2\nисходная', 'DAV2\nдообученная', 'ZoeDepth-N']
    image = None
    for row_index, (image_id, size) in enumerate(rows):
        data = examples[('dav2_pretrained', *size, image_id)]
        axes[row_index, 0].imshow(data['rgb'], interpolation='nearest')
        axes[row_index, 0].set_ylabel(f"№ {image_id}\n{size[0]}×{size[1]}", fontsize=7)
        image = axes[row_index, 1].imshow(data['gt'], cmap='viridis', vmin=0, vmax=10)
        for column, model in enumerate(ARTICLE_MODELS, start=2):
            axes[row_index, column].imshow(examples[(model, *size, image_id)]['prediction'],
                                            cmap='viridis', vmin=0, vmax=10)
        for axis in axes[row_index]:
            axis.set_xticks([]); axis.set_yticks([])
        if row_index == 0:
            for axis, heading in zip(axes[row_index], headings): axis.set_title(heading)
    fig.colorbar(image, ax=axes[:, 1:].ravel().tolist(), orientation='horizontal',
                 fraction=.022, pad=.025, label='Глубина, м (шкала 0–10)')
    return fig


def article_error_figure(examples, selected_ids, shown_sizes, maximum):
    """Absolute errors use one shared, non-saturating scale across all archives."""
    rows = [(image_id, size) for image_id in selected_ids for size in shown_sizes]
    fig, axes = plt.subplots(len(rows), 3, figsize=(5.2, 7.8), layout='constrained', squeeze=False)
    image = None
    for row_index, (image_id, size) in enumerate(rows):
        for column, (model, (name, _, _)) in enumerate(ARTICLE_MODELS.items()):
            data = examples[(model, *size, image_id)]
            error = np.abs(data['prediction'] - data['gt'])
            image = axes[row_index, column].imshow(error, cmap='magma', vmin=0, vmax=maximum)
            axes[row_index, column].set_xticks([]); axes[row_index, column].set_yticks([])
            if row_index == 0: axes[row_index, column].set_title(name)
        axes[row_index, 0].set_ylabel(f'№ {image_id}\n{size[0]}×{size[1]}', fontsize=7)
    fig.colorbar(image, ax=axes.ravel().tolist(), orientation='horizontal',
                 fraction=.022, pad=.025, label='Абсолютная ошибка, м')
    return fig


def article_architecture_figure():
    """Simplified HF Depth Anything V2 components used during fine-tuning."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.1, 2.0), layout='constrained')
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis('off')
    boxes = [(0.1, 1.0, 1.65, 'RGB\n640×480', '#f0f0f0'),
             (2.1, 1.0, 2.0, 'Backbone\nDINOv2\nзаморожен', '#D6EAF8'),
             (4.45, 1.0, 1.65, 'Neck\nобучается', '#FDE9D9'),
             (6.45, 1.0, 1.35, 'Head\nобучается', '#FDE9D9'),
             (8.15, 1.0, 1.65, 'Глубина\nв метрах', '#f0f0f0')]
    for x, y, width, label, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), width, 1.1, boxstyle='round,pad=0.07',
                                    linewidth=.8, edgecolor='#333333', facecolor=color))
        ax.text(x + width/2, y + .55, label, ha='center', va='center', fontsize=8)
    for left, right in zip(boxes, boxes[1:]):
        ax.add_patch(FancyArrowPatch((left[0] + left[2] + .1, 1.55), (right[0] - .12, 1.55),
                                    arrowstyle='-|>', mutation_scale=10, linewidth=.9, color='#333333'))
    ax.text(5, .28, 'Штатная предобработка и билинейное приведение к размеру эталона', ha='center', fontsize=7)
    return fig
