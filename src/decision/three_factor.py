from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np
import torch

from .entropy import confidence_factor, normalised_confidence
from .ewma import EWMABandwidth
from .motion import motion_compensated_residual


class Regime(str, Enum):
    LOCAL = "local"
    ROI = "roi"
    FULL = "full"


@dataclass
class DecisionWeights:
    w_B: float = 0.45
    w_C: float = 0.35
    w_R: float = 0.20

    def __post_init__(self) -> None:
        s = self.w_B + self.w_C + self.w_R
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1.0, got {s}")
        if min(self.w_B, self.w_C, self.w_R) < 0:
            raise ValueError("weights must be non-negative")


@dataclass
class DecisionThresholds:
    tau_1: float = 0.36
    tau_2: float = 0.62

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_1 < self.tau_2 <= 1.0):
            raise ValueError(f"need 0 <= tau_1 < tau_2 <= 1, got ({self.tau_1}, {self.tau_2})")


@dataclass
class DecisionTrace:
    t: int
    B: float
    C: float
    R: float
    D: float
    regime: Regime
    bandwidth_raw: float = 0.0


@dataclass
class ThreeFactorDecisionModule:
    weights: DecisionWeights = field(default_factory=DecisionWeights)
    thresholds: DecisionThresholds = field(default_factory=DecisionThresholds)
    ewma: EWMABandwidth = field(default_factory=EWMABandwidth)
    foreground_class: int = 1
    n_classes: int = 2

    _prev_frame: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _t: int = field(default=0, init=False, repr=False)
    _history: List[DecisionTrace] = field(default_factory=list, init=False, repr=False)

    def step(
        self,
        frame: np.ndarray,
        student_logits: torch.Tensor,
        bandwidth_mbps: float,
    ) -> DecisionTrace:
        B_norm = self.ewma.update(bandwidth_mbps)
        c_raw = confidence_factor(student_logits, foreground_class=self.foreground_class)
        C_norm = normalised_confidence(c_raw, n_classes=self.n_classes)
        R_raw = motion_compensated_residual(frame, self._prev_frame)

        D = self.weights.w_B * B_norm + self.weights.w_C * C_norm + self.weights.w_R * R_raw

        if D < self.thresholds.tau_1:
            regime = Regime.LOCAL
        elif D < self.thresholds.tau_2:
            regime = Regime.ROI
        else:
            regime = Regime.FULL

        trace = DecisionTrace(
            t=self._t, B=B_norm, C=C_norm, R=R_raw, D=float(D),
            regime=regime, bandwidth_raw=float(bandwidth_mbps),
        )
        self._history.append(trace)
        self._prev_frame = frame.copy()
        self._t += 1
        return trace

    @property
    def history(self) -> List[DecisionTrace]:
        return list(self._history)

    def offload_ratio(self, window: Optional[int] = None) -> float:
        h = self._history if window is None else self._history[-window:]
        if not h:
            return 0.0
        return sum(1 for r in h if r.regime is not Regime.LOCAL) / len(h)

    def reset(self) -> None:
        self.ewma.reset()
        self._prev_frame = None
        self._t = 0
        self._history.clear()
