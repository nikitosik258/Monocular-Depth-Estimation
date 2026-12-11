"""Local Hugging Face metric-depth adapters; no implicit gradient disabling."""
from pathlib import Path
import torch
from torch import nn
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parents[1]
MODEL_SPECS = {
    'dav2': {'id': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf',
             'revision': '8078d68a9c75a972131914f6afd0c1723be0da7f', 'directory': 'dav2'},
    'zoedepth': {'id': 'Intel/zoedepth-nyu',
                 'revision': '52ae69caf7896c927909b3ceab4249c235e16dc1', 'directory': 'zoedepth'},
}


class MetricDepthModel(nn.Module):
    """Adapter accepting Dataset RGB uint8 NCHW and returning metric N1HW.

    ZoeDepth's native padding removal requires its original input image size.
    Optional flip-averaging follows the Hugging Face ZoeDepth reference. The
    caller owns eval/no_grad; normal forward keeps gradients for future training.
    """
    def __init__(self, name, model, processor):
        super().__init__()
        if name not in MODEL_SPECS:
            raise ValueError(f'Unsupported model: {name}')
        if name == 'dav2' and model.config.depth_estimation_type != 'metric':
            raise ValueError('Depth Anything checkpoint must be metric')
        self.name = name
        self.model = model
        self.processor = processor

    def prepare(self, rgb):
        if not isinstance(rgb, torch.Tensor) or rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError('Expected unnormalized RGB uint8 NCHW tensor')
        images = [image.permute(1, 2, 0).contiguous().cpu().numpy() for image in rgb]
        values = self.processor(images=images, return_tensors='pt', input_data_format='channels_last')
        return {key: value.to(next(self.model.parameters()).device) for key, value in values.items()}

    def forward(self, rgb, *, zoe_flip=True, return_shapes=False):
        source_size = (rgb.shape[-2], rgb.shape[-1])
        inputs = self.prepare(rgb)
        outputs = self.model(**inputs)
        raw_shape = tuple(outputs.predicted_depth.shape)
        if self.name == 'zoedepth':
            flipped = self.model(pixel_values=torch.flip(inputs['pixel_values'], dims=[-1])) if zoe_flip else None
            native = self.processor.post_process_depth_estimation(
                outputs, outputs_flipped=flipped, source_sizes=[source_size] * rgb.shape[0])
            prediction = torch.stack([x['predicted_depth'] for x in native]).unsqueeze(1)
        else:
            prediction = outputs.predicted_depth.unsqueeze(1)
        if return_shapes:
            return prediction, {'source_rgb': list(rgb.shape), 'pixel_values': list(inputs['pixel_values'].shape),
                                'raw_depth': list(raw_shape), 'native_depth': list(prediction.shape)}
        return prediction


def load_model(name, device='cuda', root=ROOT):
    if name not in MODEL_SPECS:
        raise ValueError(f'Unsupported model: {name}')
    directory = Path(root) / 'checkpoints' / MODEL_SPECS[name]['directory']
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    return MetricDepthModel(name, model, processor).to(device)
