"""Add trainable local contrast to P3 crack classification with a neutral start."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.torch_utils import initialize_weights

from src.reem_detail_fusion import build_detail_detector


class LocalContrastAdapter(nn.Module):
    """Learn a residual from features relative to their local background."""

    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.mix = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, features):
        neighborhood = F.avg_pool2d(features, 5, stride=1, padding=2, count_include_pad=False)
        detail = features - neighborhood
        return features + self.mix(F.silu(self.norm(self.spatial(detail))))


def build_contrast_detector(source, seed, verbose=False):
    model = build_detail_detector(source, seed)
    head = model.model[-1]
    if head.end2end:
        raise ValueError("This adapter expects the standard YOLO11n detection head")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        adapter = LocalContrastAdapter(model.model[-2].channels)
    initialize_weights(adapter)
    head.cv3[0] = nn.Sequential(adapter, *head.cv3[0].children())
    model.yaml["p3_classification_contrast"] = True
    if verbose:
        model.info()
    return model
