from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


@dataclass
class TemporalFusion:
    alpha: float = 0.7
    homography_aware: bool = True

    def fuse(
        self,
        mask_t: np.ndarray,
        mask_prev: Optional[np.ndarray],
        homography: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if mask_prev is None:
            return mask_t.copy()
        if mask_t.shape != mask_prev.shape:
            raise ValueError(f"mask shape mismatch: {mask_t.shape} vs {mask_prev.shape}")

        if self.homography_aware and homography is not None:
            h, w = mask_t.shape[:2]
            warped_prev = cv2.warpPerspective(
                mask_prev.astype(np.float32), homography, (w, h), flags=cv2.INTER_LINEAR
            )
        else:
            warped_prev = mask_prev.astype(np.float32)

        fused = self.alpha * mask_t.astype(np.float32) + (1.0 - self.alpha) * warped_prev
        if mask_t.dtype in (np.bool_, np.uint8) and set(np.unique(mask_t)).issubset({0, 1}):
            fused = (fused > 0.5).astype(np.uint8)
        return fused


def uncertainty_bbox(
    logits: torch.Tensor,
    crop_ratio: float,
    foreground_class: int = 1,
) -> Tuple[int, int, int, int]:
    if logits.ndim == 4:
        logits = logits[0]
    probs = torch.softmax(logits, dim=0).clamp_min(1e-8)
    entropy = -(probs * probs.log()).sum(dim=0)

    h, w = entropy.shape
    flat = entropy.flatten()
    threshold = torch.quantile(flat, 0.75)
    hi_mask = entropy >= threshold

    if hi_mask.sum() == 0:
        cy, cx = h // 2, w // 2
    else:
        ys, xs = torch.where(hi_mask)
        cy = int(ys.float().mean().item())
        cx = int(xs.float().mean().item())

    crop_h = max(1, int(round((crop_ratio * h * w) ** 0.5)))
    crop_w = crop_h
    y0 = max(0, min(h - crop_h, cy - crop_h // 2))
    x0 = max(0, min(w - crop_w, cx - crop_w // 2))
    return y0, x0, y0 + crop_h, x0 + crop_w


def extract_roi(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    y0, x0, y1, x1 = bbox
    return frame[y0:y1, x0:x1].copy()


def paste_roi_mask(
    base_mask: np.ndarray,
    roi_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    out = base_mask.copy()
    y0, x0, y1, x1 = bbox
    if roi_mask.shape[:2] != (y1 - y0, x1 - x0):
        roi_mask = cv2.resize(
            roi_mask.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
        )
    out[y0:y1, x0:x1] = roi_mask
    return out


def jpeg_encode(frame: np.ndarray, quality: int) -> bytes:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected RGB image, got shape {frame.shape}")
    quality = int(max(1, min(100, quality)))
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def transmission_latency_ms(payload_bytes: int, bandwidth_mbps: float) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    return 1000.0 * 8.0 * payload_bytes / (bandwidth_mbps * 1e6)
