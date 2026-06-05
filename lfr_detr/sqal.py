from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou

_EPS = 1e-6


def cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = x.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack((x1, y1, x2, y2), dim=-1)


def box_area_xyxy(x: torch.Tensor) -> torch.Tensor:
    wh = (x[..., 2:] - x[..., :2]).clamp(min=0)
    return wh[..., 0] * wh[..., 1]


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = box_area_xyxy(a)
    area_b = box_area_xyxy(b)
    union = area_a + area_b - inter + _EPS
    return (inter / union).clamp_(0, 1)


def giou_loss_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    area_a = box_area_xyxy(a)
    area_b = box_area_xyxy(b)
    union = area_a + area_b - inter + _EPS
    iou = inter / union

    lt_c = torch.minimum(a[..., :2], b[..., :2])
    rb_c = torch.maximum(a[..., 2:], b[..., 2:])
    wh_c = (rb_c - lt_c).clamp(min=0)
    area_c = wh_c[..., 0] * wh_c[..., 1] + _EPS

    giou = iou - (area_c - union) / area_c
    return (1.0 - giou).clamp(min=0)


def sqal_losses_multiclass(
    pred_logits: torch.Tensor,
    pred_boxes_cxcywh: torch.Tensor,
    tgt_labels: torch.Tensor,
    tgt_boxes_cxcywh: torch.Tensor,
    alpha: float = 0.5,
    lambda_l1: float = 5.0,
    lambda_giou: float = 2.0,
    lambda_cls: float = 1.0,
) -> dict:
    """
    Multi-class SQAL loss for matched positive pairs.

    Inputs:
      pred_logits: [M, C]
      pred_boxes_cxcywh: [M, 4] (normalized or absolute, but consistent with targets)
      tgt_labels: [M]
      tgt_boxes_cxcywh: [M, 4]
    """
    if pred_logits.ndim != 2:
        raise ValueError(f"pred_logits must be [M, C], got {tuple(pred_logits.shape)}")
    if pred_boxes_cxcywh.shape[-1] != 4 or tgt_boxes_cxcywh.shape[-1] != 4:
        raise ValueError("boxes must have last dim = 4")

    p_xyxy = cxcywh_to_xyxy(pred_boxes_cxcywh)
    t_xyxy = cxcywh_to_xyxy(tgt_boxes_cxcywh)

    q = box_iou_xyxy(p_xyxy, t_xyxy).detach()

    ce = F.cross_entropy(pred_logits, tgt_labels, reduction="none")
    loss_cls = (q * ce).mean() * lambda_cls

    areas = box_area_xyxy(t_xyxy).clamp(min=_EPS)
    mean_area = areas.mean().detach()
    w = (1.0 + alpha * (mean_area / areas)).detach()

    l1 = (pred_boxes_cxcywh - tgt_boxes_cxcywh).abs().sum(dim=-1)
    giou = giou_loss_xyxy(p_xyxy, t_xyxy)

    loss_reg = (w * (lambda_l1 * l1 + lambda_giou * giou)).mean()

    return {
        "loss_cls_sqal": loss_cls,
        "loss_reg_sqal": loss_reg,
        "loss_sqal": loss_cls + loss_reg,
    }


class SQALRTDETRDetectionLoss(RTDETRDetectionLoss):
    """RT-DETR detection criterion with Scale and Quality Adaptive Loss."""

    def __init__(
        self,
        *args,
        sqal_alpha: float = 0.5,
        sqal_gain: float = 0.1,
        sqal_lambda_l1: float = 5.0,
        sqal_lambda_giou: float = 2.0,
        sqal_lambda_cls: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sqal_alpha = sqal_alpha
        self.sqal_gain = sqal_gain
        self.sqal_lambda_l1 = sqal_lambda_l1
        self.sqal_lambda_giou = sqal_lambda_giou
        self.sqal_lambda_cls = sqal_lambda_cls

    def _get_loss(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
        masks: torch.Tensor | None = None,
        gt_mask: torch.Tensor | None = None,
        postfix: str = "",
        match_indices: list[tuple] | None = None,
    ) -> dict[str, torch.Tensor]:
        if match_indices is None:
            match_indices = self.matcher(
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=masks, gt_mask=gt_mask
            )

        idx, gt_idx = self._get_index(match_indices)
        pred_assigned, gt_assigned = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        if len(gt_assigned):
            gt_scores[idx] = bbox_iou(pred_assigned.detach(), gt_assigned, xywh=True).squeeze(-1)

        losses = {
            **self._get_loss_class(pred_scores, targets, gt_scores, len(gt_assigned), postfix),
            **self._get_loss_bbox(pred_assigned, gt_assigned, postfix),
        }

        name_sqal = f"loss_sqal{postfix}"
        if len(gt_assigned):
            sqal = sqal_losses_multiclass(
                pred_scores[idx],
                pred_assigned,
                gt_cls[gt_idx],
                gt_assigned,
                alpha=self.sqal_alpha,
                lambda_l1=self.sqal_lambda_l1,
                lambda_giou=self.sqal_lambda_giou,
                lambda_cls=self.sqal_lambda_cls,
            )
            losses[name_sqal] = sqal["loss_sqal"] * self.sqal_gain
        else:
            losses[name_sqal] = pred_scores.sum() * 0.0

        return losses


# Scale and Quality Adaptive Loss, SQAL.
