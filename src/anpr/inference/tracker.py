"""Simple centroid-based object tracker for consecutive video frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrackedObject:
    """Represents a single tracked entity with its spatial position."""

    object_id: int
    centre: tuple[float, float]
    frames_missing: int = 0


class CentroidTracker:
    """Associates detections across frames using nearest-centroid matching."""

    def __init__(self, max_distance: float = 60.0, max_missed: int = 10) -> None:
        self.distance_limit = max_distance
        self.miss_tolerance = max_missed
        self._next_id = 1
        self.tracks: dict[int, TrackedObject] = {}

    def _euclidean(self, pt_a: tuple[float, float], pt_b: tuple[float, float]) -> float:
        """Compute Euclidean distance between two 2D points."""
        v_a = np.array(pt_a, dtype=np.float32)
        v_b = np.array(pt_b, dtype=np.float32)
        return float(np.linalg.norm(v_a - v_b))

    def update(
        self, detections: list[tuple[int, int, int, int]],
    ) -> dict[int, tuple[int, int, int, int]]:
        """Match *detections* to existing tracks and return {track_id: bbox}."""

        # No detections → increment miss counter on all tracks, prune stale ones
        if not detections:
            expired = []
            for tid, obj in self.tracks.items():
                obj.frames_missing += 1
                if obj.frames_missing > self.miss_tolerance:
                    expired.append(tid)
            for tid in expired:
                del self.tracks[tid]
            return {}

        centres = [
            ((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in detections
        ]
        matched: dict[int, int] = {}  # track_id → detection index

        for det_idx, det_centre in enumerate(centres):
            closest_id = None
            closest_dist = float("inf")

            for tid, obj in self.tracks.items():
                d = self._euclidean(obj.centre, det_centre)
                if d < closest_dist and d <= self.distance_limit and tid not in matched:
                    closest_dist = d
                    closest_id = tid

            if closest_id is None:
                # Spawn a new track
                new_id = self._next_id
                self._next_id += 1
                self.tracks[new_id] = TrackedObject(
                    object_id=new_id, centre=det_centre, frames_missing=0,
                )
                matched[new_id] = det_idx
            else:
                self.tracks[closest_id].centre = det_centre
                self.tracks[closest_id].frames_missing = 0
                matched[closest_id] = det_idx

        # Increment miss counter for unmatched tracks and prune
        used_ids = set(matched.keys())
        expired = []
        for tid, obj in self.tracks.items():
            if tid not in used_ids:
                obj.frames_missing += 1
                if obj.frames_missing > self.miss_tolerance:
                    expired.append(tid)
        for tid in expired:
            del self.tracks[tid]

        return {tid: detections[didx] for tid, didx in matched.items()}
