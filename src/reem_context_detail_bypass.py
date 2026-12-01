"""Apply Context to the coarse REEM output before adding fine P2 detail."""

from torch import nn

from base.REEM import REEM
from src.reem_context_detector import build_module_detector
from src.reem_detail_fusion import subpixel_contrast


class DetailBypassContext(nn.Module):
    def __init__(self, detail, context):
        super().__init__()
        self.detail = detail
        self.context = context

    def forward(self, inputs):
        coarse, fine = inputs
        local = subpixel_contrast(fine, self.detail.channels)
        residual = self.detail.detail_projection(self.detail.detail_norm(local))
        return self.context(REEM.forward(self.detail, coarse)) + residual


def build_detail_bypass_detector(source, seed, verbose=False):
    model = build_module_detector(source, "detail_context", seed)
    detail, context, head = list(model.model.children())[-3:]
    combined = DetailBypassContext(detail, context)
    combined.i, combined.f = detail.i, detail.f.copy()
    combined.type = f"{DetailBypassContext.__module__}.{DetailBypassContext.__name__}"
    combined.np = sum(parameter.numel() for parameter in combined.parameters())
    head.i -= 1
    head.f[0] = combined.i
    model.model = nn.Sequential(*list(model.model.children())[:-3], combined, head)
    model.save = [index for index in model.save if index != context.i]
    model.yaml["head"][-3:] = [[combined.f.copy(), 1, "DetailBypassContext", [detail.channels]], model.yaml["head"][-1]]
    model.yaml["head"][-1][0] = head.f.copy()
    if verbose:
        model.info()
    return model
