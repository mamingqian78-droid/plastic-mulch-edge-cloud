import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch

from ..decision import (
    DecisionThresholds,
    DecisionWeights,
    EWMABandwidth,
    Regime,
    ThreeFactorDecisionModule,
)
from .fusion import (
    TemporalFusion,
    extract_roi,
    jpeg_encode,
    paste_roi_mask,
    transmission_latency_ms,
    uncertainty_bbox,
)


@dataclass
class InferenceConfig:
    k_dense: int = 14
    r_roi: float = 0.22
    q_jpeg: int = 72
    tau_1: float = 0.36
    tau_2: float = 0.62
    weights: DecisionWeights = field(default_factory=DecisionWeights)
    foreground_class: int = 1
    num_classes: int = 2
    b_max_mbps: float = 540.0
    ewma_alpha: float = 0.3
    fusion_alpha: float = 0.7

    @classmethod
    def from_vector(
        cls, x: np.ndarray, weights: Optional[DecisionWeights] = None
    ) -> "InferenceConfig":
        return cls(
            k_dense=int(round(float(x[0]))),
            r_roi=float(x[1]),
            q_jpeg=int(round(float(x[2]))),
            tau_1=float(x[3]),
            tau_2=float(x[4]),
            weights=weights or DecisionWeights(),
        )


@dataclass
class FrameOutcome:
    t: int
    regime: Regime
    mask: np.ndarray
    factor_B: float
    factor_C: float
    factor_R: float
    decision_D: float
    bandwidth_mbps: float
    payload_bytes: int
    onboard_ms: float
    tx_ms: float
    cloud_ms: float
    fuse_ms: float

    @property
    def e2e_ms(self) -> float:
        return self.onboard_ms + self.tx_ms + self.cloud_ms + self.fuse_ms


CloudTeacher = Callable[[np.ndarray], np.ndarray]


def make_local_cloud_teacher(model: torch.nn.Module, device: str = "cuda") -> CloudTeacher:
    def _call(tile: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(tile).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            out = model(x)
        pred = out["logits"].argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        if pred.shape != tile.shape[:2]:
            pred = cv2.resize(pred, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
        return pred

    return _call


class EdgeCloudPipeline:
    def __init__(
        self,
        student: torch.nn.Module,
        cloud_teacher: CloudTeacher,
        config: InferenceConfig,
        device: str = "cuda",
    ) -> None:
        self.student = student
        self.cloud_teacher = cloud_teacher
        self.config = config
        self.device = device

        self.decision = ThreeFactorDecisionModule(
            weights=config.weights,
            thresholds=DecisionThresholds(tau_1=config.tau_1, tau_2=config.tau_2),
            ewma=EWMABandwidth(alpha=config.ewma_alpha, b_max=config.b_max_mbps),
            foreground_class=config.foreground_class,
            n_classes=config.num_classes,
        )
        self.fusion = TemporalFusion(alpha=config.fusion_alpha)

        self._prev_mask: Optional[np.ndarray] = None
        self._frame_idx: int = 0
        self._outcomes: List[FrameOutcome] = []

    def process(self, frame: np.ndarray, bandwidth_mbps: float) -> FrameOutcome:
        t0 = time.perf_counter()
        x = torch.from_numpy(frame).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        self.student.eval()
        with torch.no_grad():
            s_out = self.student(x)
        student_mask = s_out["logits"].argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        t_onboard = (time.perf_counter() - t0) * 1000.0

        trace = self.decision.step(
            frame=frame,
            student_logits=s_out["logits"].squeeze(0).cpu(),
            bandwidth_mbps=bandwidth_mbps,
        )

        payload = b""
        t_tx = t_cloud = 0.0
        if trace.regime is Regime.LOCAL:
            mask = student_mask
        elif trace.regime is Regime.ROI:
            bbox = uncertainty_bbox(
                s_out["logits"],
                crop_ratio=self.config.r_roi,
                foreground_class=self.config.foreground_class,
            )
            roi = extract_roi(frame, bbox)
            payload = jpeg_encode(roi, self.config.q_jpeg)
            t_tx = transmission_latency_ms(len(payload), bandwidth_mbps)
            t1 = time.perf_counter()
            roi_mask = self.cloud_teacher(roi)
            t_cloud = (time.perf_counter() - t1) * 1000.0
            mask = paste_roi_mask(student_mask, roi_mask, bbox)
        else:
            payload = jpeg_encode(frame, self.config.q_jpeg)
            t_tx = transmission_latency_ms(len(payload), bandwidth_mbps)
            t1 = time.perf_counter()
            mask = self.cloud_teacher(frame)
            t_cloud = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if self._frame_idx % max(self.config.k_dense, 1) == 0:
            mask = self.fusion.fuse(mask, self._prev_mask)
        t_fuse = (time.perf_counter() - t2) * 1000.0

        outcome = FrameOutcome(
            t=self._frame_idx, regime=trace.regime, mask=mask,
            factor_B=trace.B, factor_C=trace.C, factor_R=trace.R, decision_D=trace.D,
            bandwidth_mbps=bandwidth_mbps, payload_bytes=len(payload),
            onboard_ms=t_onboard, tx_ms=t_tx, cloud_ms=t_cloud, fuse_ms=t_fuse,
        )
        self._outcomes.append(outcome)
        self._prev_mask = mask
        self._frame_idx += 1
        return outcome

    @property
    def history(self) -> List[FrameOutcome]:
        return list(self._outcomes)

    def reset(self) -> None:
        self.decision.reset()
        self._prev_mask = None
        self._frame_idx = 0
        self._outcomes.clear()

    def summary(self) -> Dict[str, float]:
        if not self._outcomes:
            return {}
        e2e = np.array([o.e2e_ms for o in self._outcomes])
        return {
            "n_frames": float(len(self._outcomes)),
            "median_e2e_ms": float(np.median(e2e)),
            "p95_e2e_ms": float(np.percentile(e2e, 95)),
            "p99_e2e_ms": float(np.percentile(e2e, 99)),
            "fps": float(1000.0 / max(np.median(e2e), 1e-6)),
            "offload_ratio": self.decision.offload_ratio(),
        }
