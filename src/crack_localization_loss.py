"""Short-side-conditioned CIoU/NWD loss for thin-crack training."""

import torch
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou


def nwd_loss(predicted, target, scale):
    """Compute 1 - NWD for paired axis-aligned boxes in input-image pixels."""
    delta = predicted.float() - target.float()
    left_top, right_bottom = delta.chunk(2, dim=-1)
    center = (left_top + right_bottom) / 2
    half_size = (right_bottom - left_top) / 2
    distance = torch.linalg.vector_norm(torch.cat((center, half_size), dim=-1), dim=-1)
    return -torch.expm1(-distance / scale)


class ShortSideBoxLoss(BboxLoss):
    def __init__(self, reg_max, short_side, scale, mix):
        super().__init__(reg_max)
        self.short_side = short_side
        self.scale = scale
        self.mix = mix
        self.anchor_strides = None

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask):
        overlap_loss, dfl = super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                            target_scores_sum, fg_mask)
        strides = self.anchor_strides.unsqueeze(0).expand_as(fg_mask)[fg_mask].unsqueeze(-1)
        assigned = target_bboxes[fg_mask]
        target_px = assigned * strides
        short = (target_px[:, 2:] - target_px[:, :2]).amin(dim=-1)
        blend = self.mix * (2 - short / self.short_side).clamp(0, 1)
        short_mask = blend > 0
        if not short_mask.any():
            return overlap_loss, dfl
        predicted = pred_bboxes[fg_mask][short_mask]
        assigned_short = assigned[short_mask]
        ciou_loss = 1 - bbox_iou(predicted, assigned_short, xywh=False, CIoU=True).squeeze(-1)
        geometry = nwd_loss(predicted * strides[short_mask], target_px[short_mask], self.scale)
        weight = target_scores.sum(-1)[fg_mask][short_mask]
        correction = ((geometry - ciou_loss) * blend[short_mask] * weight).sum() / target_scores_sum
        return overlap_loss + correction, dfl


class ShortSideDetectionLoss(v8DetectionLoss):
    def __init__(self, model, *, short_side, scale, mix):
        super().__init__(model)
        self.bbox_loss = ShortSideBoxLoss(self.reg_max, short_side, scale, mix).to(self.device)

    def __call__(self, preds, batch):
        features = preds[1] if isinstance(preds, tuple) else preds
        self.bbox_loss.anchor_strides = torch.cat([
            stride.expand(feature.shape[-2] * feature.shape[-1])
            for stride, feature in zip(self.stride, features, strict=True)
        ])
        return super().__call__(preds, batch)
