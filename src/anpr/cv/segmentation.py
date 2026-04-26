"""Image segmentation helpers for plate region extraction."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a colour image to single-channel grayscale (pass-through if already grey)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def threshold_plate_regions(image: np.ndarray) -> np.ndarray:
    """Produce a binary mask of likely plate regions using adaptive thresholding."""
    mono = to_gray(image)
    blurred = cv2.GaussianBlur(mono, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    structuring_el = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, structuring_el, iterations=2)
    return binary


def region_growing(
    image: np.ndarray,
    seed: tuple[int, int],
    intensity_threshold: int = 25,
) -> np.ndarray:
    """Flood-fill based region growing from a seed point.

    Returns a binary mask the same size as *image*.
    """
    mono = to_gray(image)
    rows, cols = mono.shape
    sx, sy = seed
    sx = max(0, min(cols - 1, sx))
    sy = max(0, min(rows - 1, sy))

    fill_mask = np.zeros((rows + 2, cols + 2), dtype=np.uint8)
    fill_flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY

    cv2.floodFill(
        mono,
        fill_mask,
        (sx, sy),
        newVal=255,
        loDiff=intensity_threshold,
        upDiff=intensity_threshold,
        flags=fill_flags,
    )

    return fill_mask[1:-1, 1:-1]


def edge_contour_candidates(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Extract bounding boxes of contours that plausibly contain a plate.

    Filters by minimum area and aspect ratio constraints.
    """
    mono = to_gray(image)
    edge_map = cv2.Canny(mono, 80, 200)
    contour_list, _ = cv2.findContours(edge_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    viable: list[tuple[int, int, int, int]] = []
    for cnt in contour_list:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        region_area = bw * bh
        if region_area < 500:
            continue

        ratio = bw / max(bh, 1)
        if 1.8 <= ratio <= 7.5:
            viable.append((bx, by, bx + bw, by + bh))

    return viable
