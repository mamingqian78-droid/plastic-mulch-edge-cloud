from dataclasses import dataclass


@dataclass
class EWMABandwidth:
    alpha: float = 0.3
    b_max: float = 540.0
    init: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.b_max <= 0:
            raise ValueError(f"b_max must be positive, got {self.b_max}")
        self._state = float(self.init)

    @property
    def value(self) -> float:
        return self._state

    def update(self, b_t: float) -> float:
        b_norm = max(0.0, min(1.0, b_t / self.b_max))
        self._state = self.alpha * b_norm + (1.0 - self.alpha) * self._state
        return self._state

    def reset(self) -> None:
        self._state = float(self.init)
