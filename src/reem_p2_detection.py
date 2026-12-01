"""Add a P2 prediction path while preserving the P3 REEM detector."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.reem_detail_fusion import build_detail_detector
from src.reem_p3 import build_detector


class P2PredictionFusion(nn.Module):
    """Fuse high-resolution P2 detail with projected P3 features for prediction."""

    def __init__(self, channels):
        super().__init__()
        self.lateral = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.lateral.weight)

    def forward(self, features):
        fine, coarse = features
        return fine + F.interpolate(self.lateral(coarse), size=fine.shape[-2:], mode="nearest")


def build_p2_prediction_detector(source, seed, verbose=False, *, detail_reem=True):
    if detail_reem:
        model = build_detail_detector(source, seed)
    else:
        model = build_detector(source, "baseline", seed)
    head = model.model[-1]
    if head.end2end or head.nl != 3 or not torch.equal(head.stride, head.stride.new_tensor([8, 16, 32])):
        raise ValueError("Expected the standard three-scale YOLO11n detection head")

    fine_index, coarse_index = 2, head.f[0]
    channels = source.model[fine_index].cv2.conv.out_channels
    if channels != source.model[16].cv2.conv.out_channels:
        raise ValueError("The P2 and P3 inputs must have the same number of channels")
    fusion = P2PredictionFusion(channels)
    fusion.i, fusion.f = head.i, [fine_index, coarse_index]
    fusion.type = f"{P2PredictionFusion.__module__}.{P2PredictionFusion.__name__}"
    fusion.np = sum(parameter.numel() for parameter in fusion.parameters())
    head.cv2.insert(0, deepcopy(head.cv2[0]))
    head.cv3.insert(0, deepcopy(head.cv3[0]))
    with torch.no_grad():
        head.cv3[0][-1].bias.sub_(math.log(4))
    head.nl += 1
    head.i += 1
    head.f = [fusion.i, *head.f]
    head.stride = torch.cat((head.stride[:1] / 2, head.stride))
    head.shape = None
    model.stride = head.stride
    model.model = nn.Sequential(*list(model.model.children())[:-1], fusion, head)
    model.save = sorted(set(model.save + [fine_index, coarse_index, fusion.i]))
    model.yaml["head"].insert(-1, [fusion.f.copy(), 1, "P2PredictionFusion", [channels]])
    model.yaml["head"][-1][0] = head.f.copy()
    if verbose:
        model.info()
    return model
