"""Parking zone occupancy tracking and session management."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional


# ── Simple zone counter helpers ────────────────────────────────────────

def update_occupancy(zone_counts: dict[str, int], zone: str, delta: int = 1) -> None:
    """Adjust a zone counter by *delta*, flooring at zero."""
    current = zone_counts.get(zone, 0)
    zone_counts[zone] = max(0, current + delta)


def compute_occupancy_summary(records: list[dict]) -> dict[str, int]:
    """Aggregate detection records into per-zone totals."""
    totals: dict[str, int] = defaultdict(int)
    for rec in records:
        area = rec.get("zone", "Unknown")
        totals[area] += 1
    return dict(totals)


# ── Session-aware vehicle tracker ──────────────────────────────────────

class ParkingSessionTracker:
    """Maintains entry/exit timestamps for vehicles across zones.

    Example::

        mgr = ParkingSessionTracker(capacity={"A": 20, "B": 15})
        mgr.enter("MH12AB1234", zone="A")
        mgr.exit("MH12AB1234", zone="A")
        print(mgr.zone_summary())
    """

    def __init__(self, capacity: Optional[dict[str, int]] = None) -> None:
        # zone → {plate → entry_iso_timestamp}
        self._occupied: dict[str, dict[str, str]] = defaultdict(dict)
        # finished sessions containing entry, exit, and duration
        self.sessions: list[dict] = []
        self.capacity = capacity or {}

    def enter(self, plate: str, zone: str = "Unknown") -> dict:
        """Log a vehicle arriving at *zone*."""
        now_iso = datetime.now(timezone.utc).isoformat()
        self._occupied[zone][plate.upper()] = now_iso
        return {"plate": plate.upper(), "zone": zone, "entry": now_iso, "event": "enter"}

    def exit(self, plate: str, zone: str = "Unknown") -> dict:
        """Log a vehicle leaving *zone* and compute dwell time if possible."""
        plate = plate.upper()
        exit_iso = datetime.now(timezone.utc).isoformat()
        entry_iso = self._occupied[zone].pop(plate, None)

        record: dict = {"plate": plate, "zone": zone, "exit": exit_iso, "event": "exit"}
        if entry_iso is not None:
            record["entry"] = entry_iso
            try:
                t_in = datetime.fromisoformat(entry_iso)
                t_out = datetime.fromisoformat(exit_iso)
                record["duration_s"] = (t_out - t_in).total_seconds()
            except Exception:
                record["duration_s"] = None
            self.sessions.append(record)

        return record

    def zone_summary(self) -> dict[str, dict]:
        """Per-zone snapshot: current count, capacity, utilisation, availability."""
        overview: dict[str, dict] = {}
        all_zones = set(self._occupied) | set(self.capacity)
        for zone_name in all_zones:
            occupied_count = len(self._occupied.get(zone_name, {}))
            max_capacity = self.capacity.get(zone_name, 0)
            overview[zone_name] = {
                "current": occupied_count,
                "capacity": max_capacity,
                "utilisation": round(occupied_count / max_capacity, 4) if max_capacity else None,
                "available": max(0, max_capacity - occupied_count) if max_capacity else None,
            }
        return overview

    @property
    def active_plates(self) -> dict[str, list[str]]:
        """Mapping of zone → list of plates currently parked there."""
        return {zone: list(vehicles) for zone, vehicles in self._occupied.items()}

    def total_current(self) -> int:
        """Count of all currently parked vehicles across every zone."""
        return sum(len(vehicles) for vehicles in self._occupied.values())
