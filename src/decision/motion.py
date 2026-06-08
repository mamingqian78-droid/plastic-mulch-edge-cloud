from typing import Optional

import cv2
import numpy as np


def _estimate_homography(
    img_prev: np.ndarray,
    img_curr: np.ndarray,
    max_features: int = 500,
    good_ratio: float = 0.75,
) -> Optional[np.ndarray]:
    g_prev = cv2.cvtColor(img_prev, cv2.COLOR_RGB2GRAY) if img_prev.ndim == 3 else img_prev
    g_curr = cv2.cvtColor(img_curr, cv2.COLOR_RGB2GRAY) if img_curr.ndim == 3 else img_curr

    orb = cv2.ORB_create(nfeatures=max_features)
    kp_p, des_p = orb.detectAndCompute(g_prev, None)
    kp_c, des_c = orb.detectAndCompute(g_curr, None)
    if des_p is None or des_c is None or len(kp_p) < 8 or len(kp_c) < 8:
        return None

    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_p, des_c, k=2)
    good = [
        m
        for pair in matches
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < good_ratio * n.distance
    ]
    if len(good) < 8:
        return None

    pts_p = np.float32([kp_p[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_c = np.float32([kp_c[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(pts_p, pts_c, cv2.RANSAC, 3.0)
    return H


def motion_compensated_residual(
    img_curr: np.ndarray,
    img_prev: Optional[np.ndarray],
    homography: Optional[np.ndarray] = None,
) -> float:
    if img_prev is None:
        return 1.0
    if img_curr.shape != img_prev.shape:
        raise ValueError(f"shape mismatch: {img_curr.shape} vs {img_prev.shape}")

    if homography is None:
        homography = _estimate_homography(img_prev, img_curr)

    h, w = img_curr.shape[:2]
    if homography is None:
        warped = img_prev
    else:
        warped = cv2.warpPerspective(img_prev, homography, (w, h), flags=cv2.INTER_LINEAR)

    diff = np.abs(img_curr.astype(np.float32) - warped.astype(np.float32))
    return float(diff.mean() / 255.0)
