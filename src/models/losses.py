from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(
        self,
        foreground_class: int = 1,
        smooth: float = 1.0,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.foreground_class = foreground_class
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)[:, self.foreground_class]
        tgt = (target == self.foreground_class).float()
        if self.ignore_index is not None:
            valid = (target != self.ignore_index).float()
            probs = probs * valid
            tgt = tgt * valid
        inter = (probs * tgt).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BoundaryIoULoss(nn.Module):
    def __init__(
        self,
        foreground_class: int = 1,
        dilation: int = 5,
        smooth: float = 1.0,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.foreground_class = foreground_class
        self.dilation = dilation
        self.smooth = smooth
        self.ignore_index = ignore_index

    @staticmethod
    def _boundary_band(mask: torch.Tensor, radius: int) -> torch.Tensor:
        k = 2 * radius + 1
        dilated = F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)
        eroded = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=radius)
        return (dilated - eroded).clamp(0.0, 1.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)[:, self.foreground_class : self.foreground_class + 1]
        tgt = (target == self.foreground_class).float().unsqueeze(1)
        if self.ignore_index is not None:
            valid = (target != self.ignore_index).float().unsqueeze(1)
            probs = probs * valid
            tgt = tgt * valid
        p_band = self._boundary_band(probs, self.dilation)
        t_band = self._boundary_band(tgt, self.dilation)
        inter = (p_band * t_band).sum(dim=(1, 2, 3))
        union = (p_band + t_band - p_band * t_band).sum(dim=(1, 2, 3))
        biou = (inter + self.smooth) / (union + self.smooth)
        return 1.0 - biou.mean()


class ChannelSpatialAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return f * self.channel(f) * self.spatial(f)


class DistillationPair(nn.Module):
    def __init__(self, t_channels: int, s_channels: int) -> None:
        super().__init__()
        self.attn = ChannelSpatialAttention(t_channels)
        self.proj = nn.Conv2d(s_channels, t_channels, kernel_size=1, bias=False)

    def forward(self, teacher_feat: torch.Tensor, student_feat: torch.Tensor) -> torch.Tensor:
        refined_t = self.attn(teacher_feat).detach()
        proj_s = self.proj(student_feat)
        if proj_s.shape[-2:] != refined_t.shape[-2:]:
            proj_s = F.interpolate(proj_s, size=refined_t.shape[-2:], mode="bilinear", align_corners=False)
        return F.mse_loss(proj_s, refined_t)


class AttentionGuidedDistillation(nn.Module):
    def __init__(self, pairs: List[DistillationPair]) -> None:
        super().__init__()
        self.pairs = nn.ModuleList(pairs)

    def forward(
        self,
        teacher_feats: List[torch.Tensor],
        student_feats: List[torch.Tensor],
    ) -> torch.Tensor:
        if len(teacher_feats) != len(self.pairs):
            raise ValueError(f"got {len(teacher_feats)} teacher features but {len(self.pairs)} pairs")
        loss = teacher_feats[0].new_zeros(())
        for pair, tf, sf in zip(self.pairs, teacher_feats, student_feats):
            loss = loss + pair(tf, sf)
        return loss / max(len(self.pairs), 1)


@dataclass
class LossWeights:
    ce: float = 1.0
    dice: float = 1.0
    boundary: float = 0.3
    kd: float = 0.5


class CompositeSegLoss(nn.Module):
    def __init__(
        self,
        weights: Optional[LossWeights] = None,
        teacher_channels: Optional[List[int]] = None,
        student_channels: Optional[List[int]] = None,
        num_classes: int = 2,
        foreground_class: int = 1,
        boundary_dilation: int = 5,
        ignore_index: Optional[int] = None,
        ce_class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.num_classes = num_classes

        self.ce = nn.CrossEntropyLoss(
            weight=ce_class_weights,
            ignore_index=ignore_index if ignore_index is not None else -100,
        )
        self.dice = DiceLoss(foreground_class=foreground_class, ignore_index=ignore_index)
        self.biou = BoundaryIoULoss(
            foreground_class=foreground_class,
            dilation=boundary_dilation,
            ignore_index=ignore_index,
        )

        if teacher_channels is not None and student_channels is not None:
            if len(teacher_channels) != len(student_channels):
                raise ValueError("teacher_channels and student_channels must have equal length")
            self.kd: Optional[AttentionGuidedDistillation] = AttentionGuidedDistillation(
                [DistillationPair(tc, sc) for tc, sc in zip(teacher_channels, student_channels)]
            )
        else:
            self.kd = None

    def forward(
        self,
        student_out: Dict[str, torch.Tensor],
        target: torch.Tensor,
        teacher_out: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        logits = student_out["logits"]
        out: Dict[str, torch.Tensor] = {}

        l_ce = self.ce(logits, target.long())
        out["ce"] = l_ce.detach()

        l_dice = self.dice(logits, target.long())
        out["dice"] = l_dice.detach()

        total = self.weights.ce * l_ce + self.weights.dice * l_dice

        if self.weights.boundary > 0:
            l_b = self.biou(logits, target.long())
            out["biou"] = l_b.detach()
            total = total + self.weights.boundary * l_b

        if self.kd is not None and teacher_out is not None and self.weights.kd > 0:
            l_kd = self.kd(teacher_out["features"], student_out["features"])
            out["kd"] = l_kd.detach()
            total = total + self.weights.kd * l_kd

        out["total"] = total
        return out


def build_loss_for_stage(
    stage: int,
    teacher_channels: Optional[List[int]] = None,
    student_channels: Optional[List[int]] = None,
    num_classes: int = 2,
    ce_class_weights: Optional[torch.Tensor] = None,
) -> CompositeSegLoss:
    if stage == 2:
        w = LossWeights(ce=1.0, dice=1.0, boundary=0.0, kd=0.0)
    elif stage == 3:
        w = LossWeights(ce=1.0, dice=1.0, boundary=0.3, kd=0.5)
    else:
        raise ValueError(f"stage must be 2 or 3 (got {stage})")
    return CompositeSegLoss(
        weights=w,
        teacher_channels=teacher_channels if stage == 3 else None,
        student_channels=student_channels if stage == 3 else None,
        num_classes=num_classes,
        ce_class_weights=ce_class_weights,
    )
