import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _random_flip(img: np.ndarray, mask: np.ndarray, rng) -> Tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        mask = mask[:, ::-1].copy()
    if rng.random() < 0.5:
        img = img[::-1].copy()
        mask = mask[::-1].copy()
    return img, mask


def _random_rotate_90(img: np.ndarray, mask: np.ndarray, rng) -> Tuple[np.ndarray, np.ndarray]:
    k = int(rng.integers(0, 4))
    if k:
        img = np.rot90(img, k=k).copy()
        mask = np.rot90(mask, k=k).copy()
    return img, mask


def _photometric_jitter(img: np.ndarray, rng, strength: float = 0.15) -> np.ndarray:
    img = img.astype(np.float32)
    img *= 1.0 + rng.uniform(-strength, strength)
    img += rng.uniform(-strength, strength) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class StageTransform:
    image_size: Tuple[int, int] = (512, 512)
    do_flip: bool = True
    do_rotate90: bool = True
    do_jitter: bool = True
    jitter_strength: float = 0.15
    ignore_index: int = 255

    @classmethod
    def for_stage(cls, stage: int) -> "StageTransform":
        if stage == 2:
            return cls(image_size=(640, 640), do_jitter=False, jitter_strength=0.0)
        if stage == 3:
            return cls(image_size=(512, 512))
        raise ValueError(f"stage must be 2 or 3 (got {stage})")


def _default_image_loader(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"unreadable image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _default_mask_loader(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"unreadable mask: {path}")
    return m.astype(np.int64)


class ResidueSegDataset(Dataset):
    """Image/mask pairs under <root>/{images,masks}/ indexed by <root>/splits/<split>.txt."""

    def __init__(
        self,
        root: str,
        split: str,
        transform: Optional[StageTransform] = None,
        augment: bool = True,
        image_loader: Optional[Callable[[str], np.ndarray]] = None,
        mask_loader: Optional[Callable[[str], np.ndarray]] = None,
        seed: int = 0,
    ) -> None:
        self.root = root
        self.split = split
        self.transform = transform or StageTransform()
        self.augment = augment

        split_path = os.path.join(root, "splits", f"{split}.txt")
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"missing split file: {split_path}")
        with open(split_path) as f:
            self.ids: List[str] = [ln.strip() for ln in f if ln.strip()]

        self._img_loader = image_loader or _default_image_loader
        self._mask_loader = mask_loader or _default_mask_loader
        self._rng = np.random.default_rng(seed)

    def _resolve(self, sample_id: str, sub: str) -> str:
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            p = os.path.join(self.root, sub, f"{sample_id}{ext}")
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"{sample_id} not found under {sub}/")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        sid = self.ids[index]
        img = self._img_loader(self._resolve(sid, "images"))
        mask = self._mask_loader(self._resolve(sid, "masks"))

        target_size = self.transform.image_size
        if img.shape[:2] != target_size:
            img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(
                mask.astype(np.uint8), (target_size[1], target_size[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int64)

        if self.augment:
            if self.transform.do_flip:
                img, mask = _random_flip(img, mask, self._rng)
            if self.transform.do_rotate90:
                img, mask = _random_rotate_90(img, mask, self._rng)
            if self.transform.do_jitter:
                img = _photometric_jitter(img, self._rng, strength=self.transform.jitter_strength)

        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
        y = torch.from_numpy(mask).long()
        return x, y, sid
