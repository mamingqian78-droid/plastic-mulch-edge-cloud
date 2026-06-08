from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class OperatingPoint:
    label: str
    x: np.ndarray
    miou: float
    latency_ms: float
    index: int


def _normalise_front(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    rng = F.max(axis=0) - F.min(axis=0)
    rng[rng < 1e-12] = 1.0
    return (F - F.min(axis=0)) / rng


def find_knee_point(raw_F: np.ndarray) -> int:
    if raw_F.shape[0] < 3:
        return int(raw_F.shape[0] // 2)

    F_min = np.stack([1.0 - raw_F[:, 0], raw_F[:, 1]], axis=1)
    Fn = _normalise_front(F_min)
    order = np.argsort(Fn[:, 0])
    Fs = Fn[order]

    n = Fs.shape[0]
    kappa = np.zeros(n)
    for i in range(1, n - 1):
        d2_1 = Fs[i - 1, 0] - 2 * Fs[i, 0] + Fs[i + 1, 0]
        d2_2 = Fs[i - 1, 1] - 2 * Fs[i, 1] + Fs[i + 1, 1]
        denom = (
            1.0
            + (Fs[i + 1, 0] - Fs[i - 1, 0]) ** 2
            + (Fs[i + 1, 1] - Fs[i - 1, 1]) ** 2
        ) ** 1.5
        kappa[i] = (abs(d2_1) + abs(d2_2)) / denom

    return int(order[int(np.argmax(kappa))])


def pick_operating_points(
    X: np.ndarray,
    raw_F: np.ndarray,
    miou_floor: float = 0.65,
    latency_ceiling_ms: float = 1500.0,
) -> Tuple[OperatingPoint, OperatingPoint, OperatingPoint]:
    if X.shape[0] != raw_F.shape[0]:
        raise ValueError(f"X and raw_F must have equal length; got {X.shape[0]} vs {raw_F.shape[0]}")

    miou = raw_F[:, 0]
    lat = raw_F[:, 1]

    mask_a = lat <= latency_ceiling_ms
    if not mask_a.any():
        idx_a = int(np.argmax(miou))
    else:
        candidates = np.where(mask_a)[0]
        idx_a = int(candidates[np.argmax(miou[candidates])])

    mask_l = miou >= miou_floor
    if not mask_l.any():
        idx_l = int(np.argmin(lat))
    else:
        candidates = np.where(mask_l)[0]
        idx_l = int(candidates[np.argmin(lat[candidates])])

    idx_b = find_knee_point(raw_F)

    return (
        OperatingPoint("latency-priority", X[idx_l], float(miou[idx_l]), float(lat[idx_l]), idx_l),
        OperatingPoint("balanced",         X[idx_b], float(miou[idx_b]), float(lat[idx_b]), idx_b),
        OperatingPoint("accuracy-priority",X[idx_a], float(miou[idx_a]), float(lat[idx_a]), idx_a),
    )
