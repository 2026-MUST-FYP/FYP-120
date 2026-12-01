"""YOLO11n P3 combinations for the REEM and Context ablation."""

import torch
from torch import nn
from ultralytics.utils.torch_utils import initialize_weights

from src.reem_detail_fusion import build_detail_detector
from src.reem_p3 import build_detector


class ContextP3(nn.Module):
    """The residual Context configuration previously tested on its own."""

    def __init__(self, channels):
        super().__init__()
        branch_channels = channels // 2
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, branch_channels, 3, padding=rate, dilation=rate, bias=False),
                          nn.BatchNorm2d(branch_channels), nn.SiLU())
            for rate in (1, 3, 5)
        )
        merged = 3 * branch_channels
        squeezed = max(merged // 8, 8)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(merged, squeezed, 1), nn.SiLU(),
                                nn.Conv2d(squeezed, merged, 1), nn.Sigmoid())
        self.project = nn.Sequential(nn.Conv2d(merged, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.SiLU())
        self.alpha = nn.Parameter(torch.tensor(.1))

    def forward(self, x):
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return x + self.alpha.tanh() * self.project(context * self.se(context))


def build_module_detector(source, variant, seed, verbose=False):
    if variant == "baseline":
        return build_detector(source, "baseline", seed, verbose)
    if variant == "context":
        model = build_detector(source, "baseline", seed)
    elif variant == "detail_context":
        model = build_detail_detector(source, seed)
    else:
        raise ValueError(f"Unknown module combination: {variant}")

    head = model.model[-1]
    p3_index, p4_index, p5_index = head.f
    context_index = head.i
    channels = source.model[16].cv2.conv.out_channels
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        context = ContextP3(channels)
    initialize_weights(context)
    context.i, context.f = context_index, p3_index
    context.type = f"{ContextP3.__module__}.{ContextP3.__name__}"
    context.np = sum(parameter.numel() for parameter in context.parameters())
    head.i, head.f = context_index + 1, [context_index, p4_index, p5_index]
    model.model = nn.Sequential(*list(model.model.children())[:-1], context, head)
    model.save = sorted(set(model.save + [p3_index, context_index]))
    model.yaml["head"].insert(-1, [p3_index, 1, "ContextP3", [channels]])
    model.yaml["head"][-1][0] = head.f.copy()
    if verbose:
        model.info()
    return model
