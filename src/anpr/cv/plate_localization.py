"""Plate region localisation: combines segmentation, edges, and corner scoring."""

from __future__ import annotations

import cv2
import numpy as np

from .corners import detect_harris_corners
from .segmentation import edge_contour_candidates, region_growing, threshold_plate_regions


def _constrain_bbox(
    left: int, top: int, right: int, bottom: int, img_w: int, img_h: int,
) -> tuple[int, int, int, int]:
    """Clamp coordinates so the box stays within image bounds."""
    left = max(0, min(img_w - 1, left))
    top = max(0, min(img_h - 1, top))
    right = max(1, min(img_w, right))
    bottom = max(1, min(img_h, bottom))
    if right <= left or bottom <= top:
        return (0, 0, img_w, img_h)
    return (left, top, right, bottom)


def _count_corners_in_box(corners: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """Count how many corner points fall inside the given bounding box."""
    x1, y1, x2, y2 = box
    if corners.size == 0:
        return 0
    in_x = (corners[:, 0] >= x1) & (corners[:, 0] <= x2)
    in_y = (corners[:, 1] >= y1) & (corners[:, 1] <= y2)
    return int((in_x & in_y).sum())


def _mask_to_bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Derive the tight bounding box from a binary mask, or None if too small."""
    row_indices, col_indices = np.where(mask > 0)
    if len(col_indices) < 20:
        return None
    return (int(col_indices.min()), int(row_indices.min()),
            int(col_indices.max()), int(row_indices.max()))


def _select_best_plate_box(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """Score candidate regions and return the best plate bounding box."""
    img_h, img_w = image.shape[:2]

    thresh_mask = threshold_plate_regions(image)
    centre_seed = (img_w // 2, img_h // 2)
    grown_mask = region_growing(image, centre_seed)

    contour_boxes = edge_contour_candidates(image)

    thresh_box = _mask_to_bounding_box(thresh_mask)
    if thresh_box is not None:
        contour_boxes.append(thresh_box)

    grown_box = _mask_to_bounding_box(grown_mask)
    if grown_box is not None:
        contour_boxes.append(grown_box)

    if not contour_boxes:
        return None

    harris_pts = detect_harris_corners(image)

    ranked: list[tuple[float, tuple[int, int, int, int]]] = []
    for candidate in contour_boxes:
        x1, y1, x2, y2 = _constrain_bbox(*candidate, img_w=img_w, img_h=img_h)
        box_area = max(1, (x2 - x1) * (y2 - y1))
        density = _count_corners_in_box(harris_pts, (x1, y1, x2, y2)) / box_area
        aspect = (x2 - x1) / max((y2 - y1), 1)

        # Favour plate-like aspect ratios (~3.5:1)
        aspect_fitness = 1.0 - min(abs(aspect - 3.5) / 3.5, 1.0)
        combined = 0.6 * density + 0.4 * aspect_fitness
        ranked.append((combined, (x1, y1, x2, y2)))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked[0][1]


def _attempt_perspective_correction(crop: np.ndarray) -> np.ndarray | None:
    """Try to de-skew a plate crop using perspective transformation."""
    mono = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(mono, 80, 180)
    outlines, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        return None

    biggest = max(outlines, key=cv2.contourArea)
    min_rect = cv2.minAreaRect(biggest)
    quad = cv2.boxPoints(min_rect).astype(np.float32)
    target_w = int(max(min_rect[1][0], min_rect[1][1]))
    target_h = int(min(min_rect[1][0], min_rect[1][1]))
    if target_w <= 10 or target_h <= 10:
        return None

    destination = np.array(
        [[0, target_h - 1], [0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1]],
        dtype=np.float32,
    )
    warp_mat = cv2.getPerspectiveTransform(quad, destination)
    rectified = cv2.warpPerspective(crop, warp_mat, (target_w, target_h))
    if rectified.size == 0:
        return None
    return rectified


def localize_plate_region_with_bbox(
    image: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Localise the plate within *image*, returning (cropped_plate, bbox)."""
    img_h, img_w = image.shape[:2]
    box = _select_best_plate_box(image)
    if box is None:
        return image, (0, 0, img_w, img_h)

    x1, y1, x2, y2 = _constrain_bbox(*box, img_w=img_w, img_h=img_h)
    plate_crop = image[y1:y2, x1:x2]
    if plate_crop.size == 0:
        return image, (0, 0, img_w, img_h)

    corrected = _attempt_perspective_correction(plate_crop)
    if corrected is not None:
        return corrected, (x1, y1, x2, y2)

    return plate_crop, (x1, y1, x2, y2)


def localize_plate_region(image: np.ndarray) -> np.ndarray:
    """Convenience wrapper that returns only the cropped plate image."""
    plate_img, _ = localize_plate_region_with_bbox(image)
    return plate_img
