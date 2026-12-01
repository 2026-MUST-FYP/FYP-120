"""Condition the P2 residual on local direction and line continuity."""

import torch
from torch import nn
from torch.nn import functional as F

from base.REEM import REEM
from src.reem_detail_fusion import build_detail_detector, subpixel_contrast


class DetailContinuityGate(nn.Module):
    """Learn per-location strengths for the existing fine-detail residual."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Conv2d(5, 1, 3, padding=1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)

    def forward(self, detail):
        horizontal, vertical, diagonal = (part.abs().mean(dim=1, keepdim=True) for part in detail.chunk(3, dim=1))
        horizontal_persistence = F.avg_pool2d(horizontal, (1, 9), stride=1, padding=(0, 4), count_include_pad=False)
        vertical_persistence = F.avg_pool2d(vertical, (9, 1), stride=1, padding=(4, 0), count_include_pad=False)
        evidence = torch.cat((horizontal, vertical, diagonal, horizontal_persistence, vertical_persistence), dim=1)
        return 2 * self.gain(evidence).sigmoid()


class GatedDetailREEM(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.gate = DetailContinuityGate()

    def forward(self, inputs):
        coarse, fine = inputs
        contrast = subpixel_contrast(fine, self.original.channels)
        normalized = self.original.detail_norm(contrast)
        residual = self.original.detail_projection(normalized)
        return REEM.forward(self.original, coarse) + residual * self.gate(normalized)


def build_gated_detail_detector(source, seed, verbose=False):
    model = build_detail_detector(source, seed)
    original = model.model[-2]
    with torch.random.fork_rng(devices=[]):
        replacement = GatedDetailREEM(original)
    replacement.i, replacement.f = original.i, original.f.copy()
    replacement.type = f"{GatedDetailREEM.__module__}.{GatedDetailREEM.__name__}"
    replacement.np = sum(weight.numel() for weight in replacement.parameters())
    model.model[-2] = replacement
    model.yaml["head"][-2][2] = "GatedDetailREEM"
    if verbose:
        model.info()
    return model
