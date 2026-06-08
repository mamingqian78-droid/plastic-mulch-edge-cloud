from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np


def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def confusion_matrix(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 2,
    ignore_index: Optional[int] = 255,
) -> np.ndarray:
    pred = _to_numpy(pred).flatten()
    target = _to_numpy(target).flatten()
    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]
    idx = num_classes * target.astype(np.int64) + pred.astype(np.int64)
    cm = np.bincount(idx, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes)


def per_class_iou(cm: np.ndarray, smooth: float = 1e-9) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    return tp / (tp + fp + fn + smooth)


def per_class_f1(cm: np.ndarray, smooth: float = 1e-9) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = tp / (tp + fp + smooth)
    recall = tp / (tp + fn + smooth)
    return 2 * precision * recall / (precision + recall + smooth)


def mean_iou(cm: np.ndarray) -> float:
    return float(per_class_iou(cm).mean())


def mean_f1(cm: np.ndarray) -> float:
    return float(per_class_f1(cm).mean())


def _boundary_band(mask: np.ndarray, dilation: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dilation + 1,) * 2)
    return (cv2.dilate(m, k) - cv2.erode(m, k)).astype(bool)


def boundary_iou(
    pred: np.ndarray,
    target: np.ndarray,
    foreground_class: int = 1,
    dilation: int = 5,
    ignore_index: Optional[int] = 255,
) -> float:
    pred = _to_numpy(pred)
    target = _to_numpy(target)

    p = pred == foreground_class
    t = target == foreground_class
    if ignore_index is not None:
        valid = target != ignore_index
        p &= valid
        t &= valid

    p_band = _boundary_band(p, dilation)
    t_band = _boundary_band(t, dilation)

    inter = np.logical_and(p_band, t_band).sum()
    union = np.logical_or(p_band, t_band).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter / union)


def cohens_kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return 0.0
    po = np.diag(cm).sum() / n
    row = cm.sum(axis=1) / n
    col = cm.sum(axis=0) / n
    pe = (row * col).sum()
    if 1.0 - pe < 1e-12:
        return 0.0
    return float((po - pe) / (1.0 - pe))


def small_fragment_mask(
    target: np.ndarray,
    max_area_pixels: int = 200,
    foreground_class: int = 1,
) -> np.ndarray:
    target = _to_numpy(target).astype(np.uint8)
    fg = (target == foreground_class).astype(np.uint8)
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros_like(fg, dtype=bool)
    for c in range(1, n_comp):
        if stats[c, cv2.CC_STAT_AREA] <= max_area_pixels:
            keep |= (labels == c)
    return keep


@dataclass
class SegmentationMetrics:
    iou: float
    f1: float
    boundary_iou: float
    accuracy: float
    kappa: float
    kappa_small_fragments: float
    cm: np.ndarray

    def as_dict(self) -> Dict[str, float]:
        return {
            "IoU": self.iou,
            "F1": self.f1,
            "Boundary IoU": self.boundary_iou,
            "Accuracy": self.accuracy,
            "Cohen kappa": self.kappa,
            "Cohen kappa (<200 px)": self.kappa_small_fragments,
        }


def evaluate_dataset(
    pairs: Iterable[Tuple[np.ndarray, np.ndarray]],
    num_classes: int = 2,
    foreground_class: int = 1,
    boundary_dilation: int = 5,
    ignore_index: Optional[int] = 255,
) -> SegmentationMetrics:
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
    cm_small = np.zeros((num_classes, num_classes), dtype=np.int64)
    biou_samples = []

    for pred, target in pairs:
        cm_total += confusion_matrix(pred, target, num_classes=num_classes, ignore_index=ignore_index)
        biou_samples.append(
            boundary_iou(
                pred, target,
                foreground_class=foreground_class,
                dilation=boundary_dilation,
                ignore_index=ignore_index,
            )
        )
        sm = small_fragment_mask(target, foreground_class=foreground_class)
        if sm.any():
            ig = ignore_index if ignore_index is not None else 0
            cm_small += confusion_matrix(
                np.where(sm, pred, ig),
                np.where(sm, target, ig),
                num_classes=num_classes,
                ignore_index=ignore_index,
            )

    iou = mean_iou(cm_total)
    f1 = mean_f1(cm_total)
    acc = float(np.diag(cm_total).sum() / max(cm_total.sum(), 1))
    kappa = cohens_kappa(cm_total)
    kappa_small = cohens_kappa(cm_small) if cm_small.sum() > 0 else float("nan")
    biou = float(np.mean(biou_samples)) if biou_samples else float("nan")

    return SegmentationMetrics(
        iou=iou, f1=f1, boundary_iou=biou, accuracy=acc,
        kappa=kappa, kappa_small_fragments=kappa_small, cm=cm_total,
    )
