"""Corner and blob detection using Harris and Hessian methods."""

from __future__ import annotations

import cv2
import numpy as np

from .segmentation import to_gray


def detect_harris_corners(image: np.ndarray, threshold_ratio: float = 0.01) -> np.ndarray:
    """Locate corners via the Harris response function.

    Returns an (N, 2) array of (x, y) coordinates.
    """
    grayscale = to_gray(image).astype(np.float32)

    harris_resp = cv2.cornerHarris(grayscale, blockSize=2, ksize=3, k=0.04)
    harris_resp = cv2.dilate(harris_resp, None)

    cutoff = threshold_ratio * harris_resp.max()
    row_coords, col_coords = np.where(harris_resp > cutoff)

    if col_coords.size == 0:
        return np.empty((0, 2), dtype=np.int32)

    return np.stack([col_coords, row_coords], axis=1).astype(np.int32)


def detect_hessian_corners(image: np.ndarray, threshold_ratio: float = 0.005) -> np.ndarray:
    """Detect corners and blob centres using the determinant of the Hessian.

    Complements Harris detection: Harris may miss blob centres, but the
    Hessian determinant captures them effectively.

    Returns an (N, 2) array of (x, y) coordinates.
    """
    grayscale = to_gray(image).astype(np.float32)

    # Compute second-order partial derivatives via Sobel
    dxx = cv2.Sobel(grayscale, cv2.CV_64F, 2, 0, ksize=3)
    dyy = cv2.Sobel(grayscale, cv2.CV_64F, 0, 2, ksize=3)
    dxy = cv2.Sobel(grayscale, cv2.CV_64F, 1, 1, ksize=3)

    # Hessian determinant: dxx*dyy - dxy²
    hessian_det = dxx * dyy - dxy ** 2

    # Retain only the positive portion (corners / blobs)
    positive_part = np.clip(hessian_det, 0, None)
    peak = positive_part.max()
    if peak == 0:
        return np.empty((0, 2), dtype=np.int32)

    cutoff = threshold_ratio * peak
    row_coords, col_coords = np.where(positive_part > cutoff)

    if col_coords.size == 0:
        return np.empty((0, 2), dtype=np.int32)

    return np.stack([col_coords, row_coords], axis=1).astype(np.int32)


def detect_corners(
    image: np.ndarray,
    method: str = "both",
    harris_ratio: float = 0.01,
    hessian_ratio: float = 0.005,
) -> np.ndarray:
    """Unified corner detector supporting ``"harris"``, ``"hessian"``, or ``"both"``.

    Returns an (N, 2) array of unique (x, y) corner coordinates.
    """
    segments: list[np.ndarray] = []
    if method in ("harris", "both"):
        segments.append(detect_harris_corners(image, threshold_ratio=harris_ratio))
    if method in ("hessian", "both"):
        segments.append(detect_hessian_corners(image, threshold_ratio=hessian_ratio))

    nonempty = [s for s in segments if s.size > 0]
    if nonempty:
        merged = np.concatenate(nonempty, axis=0)
    else:
        merged = np.empty((0, 2), dtype=np.int32)
    return merged
