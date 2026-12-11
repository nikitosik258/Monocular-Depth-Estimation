from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from src.models import MetricDepthModel
from src.transforms import resize_prediction


class DummyProcessor:
    def __init__(self): self.seen = None
    def __call__(self, images, **kwargs):
        self.seen = (images, kwargs)
        return {'pixel_values': torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()}
    def post_process_depth_estimation(self, outputs, outputs_flipped, source_sizes):
        assert outputs_flipped is not None
        return [{'predicted_depth': x} for x in outputs.predicted_depth]


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__(); self.weight = nn.Parameter(torch.tensor(1.0)); self.config = SimpleNamespace(depth_estimation_type='metric')
    def forward(self, pixel_values):
        return SimpleNamespace(predicted_depth=pixel_values[:,0] * self.weight + 1)


def test_rgb_passed_once_as_uint8_and_gradient_preserved():
    processor = DummyProcessor(); adapter = MetricDepthModel('dav2', DummyModel(), processor)
    rgb = torch.zeros(2, 3, 4, 5, dtype=torch.uint8); rgb[:,0] = 100
    output, shapes = adapter(rgb, return_shapes=True)
    assert processor.seen[0][0].dtype == np.uint8 and processor.seen[0][0][0,0].tolist() == [100, 0, 0]
    assert output.shape == (2,1,4,5) and shapes['pixel_values'] == [2,3,4,5]
    resize_prediction(output, torch.ones(2,1,8,10)).mean().backward()
    assert adapter.model.weight.grad.item() == pytest.approx(100)
    with pytest.raises(ValueError): adapter(rgb.float())


def test_zoe_uses_native_postprocessing_and_flip():
    processor = DummyProcessor(); adapter = MetricDepthModel('zoedepth', DummyModel(), processor)
    result = adapter(torch.ones(1,3,4,5,dtype=torch.uint8))
    assert result.shape == (1,1,4,5) and result.requires_grad
