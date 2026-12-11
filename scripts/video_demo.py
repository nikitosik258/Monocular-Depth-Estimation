"""Qualitative DAV2 video demo; run from project root with python -m scripts.video_demo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.models import MODEL_SPECS, load_model
from src.train import load_decoder
from src.transforms import resize_prediction, resize_rgb

ROOT = Path(__file__).resolve().parents[1]
SIZES = ((640, 480), (320, 240), (80, 60))


def crop_four_three(frame):
    h, w = frame.shape[:2]
    if w * 3 > h * 4:
        new_w = h * 4 // 3
        x = (w - new_w) // 2
        return frame[:, x:x + new_w]
    new_h = w * 3 // 4
    y = (h - new_h) // 2
    return frame[y:y + new_h, :]


def label(panel, text):
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 35), (0, 0, 0), -1)
    cv2.putText(panel, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def color_depth(depth):
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('Prediction contains non-finite or non-positive depth')
    # Saturation affects display only; no prediction or metric is calibrated.
    indices = np.rint(np.clip(depth, 0, 10) * 25.5).astype(np.uint8)
    panel = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)
    ramp = np.tile(np.arange(256, dtype=np.uint8), (12, 1))
    panel[440:452, 190:446] = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)
    cv2.putText(panel, '0 m', (145, 452), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, '10 m', (450, 452), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'data/video/input.mp4')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/video/depth_demo.mp4')
    parser.add_argument('--figures', type=Path, default=ROOT / 'figures/video')
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f'Input video not found: {args.input}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this demo')
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError('Cannot open input video')
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or total <= 0:
        raise ValueError('Invalid input FPS or frame count')
    checkpoint_path = ROOT / 'checkpoints/dav2_finetuned_best.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (checkpoint['epoch'], checkpoint['revision']) != (9, MODEL_SPECS['dav2']['revision']):
        raise ValueError('Unexpected checkpoint epoch or base revision')
    model = load_model('dav2', device='cuda')
    load_decoder(model, checkpoint['decoder'])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 960))
    if not writer.isOpened():
        raise RuntimeError('Cannot open MP4 output writer')
    examples = {0, total // 2, total - 1}
    count = 0
    low, high = float('inf'), float('-inf')
    start = time.monotonic()
    try:
        with torch.inference_mode():
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                crop = crop_four_three(frame)
                # Normalize every source frame to a common 640x480 reference.
                rgb = cv2.cvtColor(cv2.resize(crop, (640, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                panels = [label(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 'Input RGB (center crop 4:3)')]
                for size in SIZES:
                    image = resize_rgb(rgb, size)
                    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]
                    pred = model(tensor)
                    pred = resize_prediction(pred, torch.empty((480, 640))).squeeze().float().cpu().numpy()
                    low, high = min(low, float(pred.min())), max(high, float(pred.max()))
                    panels.append(label(color_depth(pred), f'Depth: RGB {size[0]}x{size[1]}'))
                result = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
                writer.write(result)
                if count in examples and not cv2.imwrite(str(args.figures / f'frame_{count:06d}.png'), result):
                    raise RuntimeError('Failed to write example frame')
                count += 1
    finally:
        capture.release()
        writer.release()
    if count != total:
        raise RuntimeError(f'Decoded {count} frames, metadata declares {total}')
    check = cv2.VideoCapture(str(args.output))
    decoded = 0
    while True:
        ok, image = check.read()
        if not ok:
            break
        if image.shape[:2] != (960, 1280):
            raise RuntimeError('Unexpected output dimensions')
        decoded += 1
    out_fps = check.get(cv2.CAP_PROP_FPS)
    check.release()
    if decoded != count or abs(out_fps - fps) > .01:
        raise RuntimeError(f'Output verification failed: frames={decoded}, fps={out_fps}')
    info = {'frames': count, 'fps_input': fps, 'fps_output': out_fps, 'output_size': [1280, 960],
            'prediction_min_m': low, 'prediction_max_m': high, 'display_scale_m': [0, 10],
            'checkpoint_epoch': checkpoint['epoch'], 'revision': checkpoint['revision'],
            'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            'device': torch.cuda.get_device_name(), 'duration_seconds': time.monotonic() - start,
            'examples_zero_based': sorted(examples)}
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
