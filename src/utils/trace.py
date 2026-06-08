import random
from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@dataclass
class BandwidthTrace:
    samples_mbps: np.ndarray
    fps: int = 30

    @classmethod
    def from_csv(cls, path: str, fps: int = 30) -> "BandwidthTrace":
        arr = np.loadtxt(path, delimiter=",").astype(float).flatten()
        if arr.size == 0:
            raise ValueError(f"bandwidth trace file {path} contains no samples")
        return cls(samples_mbps=arr, fps=int(fps))

    @property
    def n_frames(self) -> int:
        return int(self.samples_mbps.size)

    @property
    def duration_s(self) -> float:
        return self.n_frames / float(self.fps)

    def __iter__(self) -> Iterator[Tuple[float, float]]:
        for i, b in enumerate(self.samples_mbps):
            yield i / self.fps, float(b)

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        ts = np.arange(self.n_frames, dtype=float) / float(self.fps)
        return ts, self.samples_mbps.astype(float)
