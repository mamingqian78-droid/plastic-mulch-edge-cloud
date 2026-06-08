import math

import torch

_EPS = 1e-8


def per_pixel_entropy(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 4:
        raise ValueError(f"expected 4D logits, got shape {tuple(logits.shape)}")
    probs = torch.softmax(logits, dim=1).clamp_min(_EPS)
    return -(probs * probs.log()).sum(dim=1)


def confidence_factor(
    logits: torch.Tensor,
    foreground_class: int = 1,
    min_region_pixels: int = 16,
) -> float:
    if logits.ndim == 3:
        logits = logits.unsqueeze(0)

    H_map = per_pixel_entropy(logits)
    pred = logits.argmax(dim=1)
    mask = pred == foreground_class

    n_fg = int(mask.sum().item())
    if n_fg < min_region_pixels:
        return float(H_map.mean().item())
    return float((H_map * mask.float()).sum().item() / n_fg)


def normalised_confidence(c_t: float, n_classes: int = 2) -> float:
    h_max = math.log(max(n_classes, 2))
    return max(0.0, min(1.0, c_t / h_max))
