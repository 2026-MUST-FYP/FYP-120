"""Use a short-side-conditioned similarity for task-aligned sample assignment."""

from ultralytics.utils.tal import TaskAlignedAssigner

from src.crack_localization_loss import nwd_loss


class ShortSideAssigner(TaskAlignedAssigner):
    def __init__(self, *, short_side, scale, mix, **kwargs):
        super().__init__(**kwargs)
        self.short_side = short_side
        self.scale = scale
        self.mix = mix

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        overlap = super().iou_calculation(gt_bboxes, pd_bboxes)
        short = (gt_bboxes[:, 2:] - gt_bboxes[:, :2]).amin(dim=-1)
        blend = self.mix * (2 - short / self.short_side).clamp(0, 1)
        similarity = 1 - nwd_loss(pd_bboxes, gt_bboxes, self.scale)
        return overlap.lerp(similarity.to(overlap.dtype), blend.to(overlap.dtype))
