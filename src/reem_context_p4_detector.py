"""Apply residual Context to the P4 detection input of P2-detail REEM."""

import torch
from torch import nn
from ultralytics.utils.torch_utils import initialize_weights

from src.reem_context_detector import ContextP3
from src.reem_detail_fusion import build_detail_detector


def build_p4_context_detector(source, seed, verbose=False):
    model = build_detail_detector(source, seed)
    head = model.model[-1]
    p3_index, p4_index, p5_index = head.f
    context_index = head.i
    channels = model.model[p4_index].cv2.conv.out_channels
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        context = ContextP3(channels)
    initialize_weights(context)
    context.i, context.f = context_index, p4_index
    context.type = f"{ContextP3.__module__}.{ContextP3.__name__}"
    context.np = sum(parameter.numel() for parameter in context.parameters())
    head.i, head.f = context_index + 1, [p3_index, context_index, p5_index]
    model.model = nn.Sequential(*list(model.model.children())[:-1], context, head)
    model.save = sorted(set(model.save + [p4_index, context_index]))
    model.yaml["head"].insert(-1, [p4_index, 1, "ContextP3", [channels]])
    model.yaml["head"][-1][0] = head.f.copy()
    if verbose:
        model.info()
    return model
