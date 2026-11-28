"""Department / block zone entry-exit detection with polygonal ROIs.

Reference point: bottom-centre of the bounding box (shared with
line_crossing.reference_point). A zone transition is confirmed only after
the point stays in the new zone for ZONE_CONFIRM_FRAMES consecutive
observations of the SAME local track, which suppresses bounding-box jitter.

Zone geometry comes ONLY from config.ZONES. Nothing is inferred from line
coordinates. A line crossing and a zone entry are different event types.
"""
from __future__ import annotations

from dataclasses import dataclass

from line_crossing import reference_point


@dataclass
class ZoneEvent:
    event_id: str  # e.g. 'cam1_Z001'
    camera_id: str
    local_key: str
    zone_id: str
    previous_zone_id: str  # '' means outside all zones
    event_type: str  # 'ENTER' | 'EXIT'
    timestamp_sec: float
    frame_index: int
    confidence: float = 1.0
    global_id: str = ""  # filled during reconciliation (empty = unresolved)


def point_in_polygon(point: tuple[float, float], polygon: list) -> bool:
    """Ray-casting point-in-polygon test. Points on edges count as inside."""
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        if ((yi > y) != (yj > y)) and (
            x <= (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


class ZoneManager:
    """Per-camera zone tracker. One instance per camera."""

    def __init__(
        self,
        camera_id: str,
        zones: list[dict] | None = None,
        confirm_frames: int = 5,
        exit_confirm_frames: int = 5,
        exit_events: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.zones: list[dict] = list(zones or [])
        self.confirm_frames = max(1, int(confirm_frames))
        self.exit_confirm_frames = max(1, int(exit_confirm_frames))
        self.exit_events = bool(exit_events)
        self._current_zone: dict[str, str] = {}  # local_key -> zone_id ('' = outside)
        self._pending_zone: dict[str, tuple[str, int]] = {}  # local_key -> (zone, run)
        self._event_counter = 0
        self.events: list[ZoneEvent] = []

    @property
    def configured(self) -> bool:
        return len(self.zones) > 0

    def zone_of_point(self, point: tuple[float, float]) -> str:
        for z in self.zones:
            if point_in_polygon(point, z["points"]):
                return z["zone_id"]
        return ""

    def update(
        self,
        local_key: str,
        bbox: tuple[float, float, float, float],
        timestamp_sec: float,
        frame_index: int,
        confidence: float = 1.0,
    ) -> list[ZoneEvent]:
        """Feed one observation; return 0-1 new zone events."""
        if not self.zones:
            return []
        zone = self.zone_of_point(reference_point(bbox))
        current = self._current_zone.get(local_key, "")
        if zone == current:
            self._pending_zone.pop(local_key, None)
            return []
        # New zone differs: require confirmation over consecutive frames.
        pending_zone, run = self._pending_zone.get(local_key, (zone, 0))
        if pending_zone != zone:
            pending_zone, run = zone, 0
        run += 1
        self._pending_zone[local_key] = (pending_zone, run)
        needed = self.confirm_frames if zone else self.exit_confirm_frames
        fired: list[ZoneEvent] = []
        if run >= needed:
            self._pending_zone.pop(local_key, None)
            self._current_zone[local_key] = zone
            if zone:
                fired.append(self._make_event(
                    local_key, zone, current, "ENTER",
                    timestamp_sec, frame_index, confidence))
            elif self.exit_events and current:
                fired.append(self._make_event(
                    local_key, current, current, "EXIT",
                    timestamp_sec, frame_index, confidence))
        return fired

    def _make_event(self, local_key, zone_id, prev_zone, kind,
                    ts, frame_index, confidence) -> ZoneEvent:
        self._event_counter += 1
        if kind == "EXIT":
            ev = ZoneEvent(
                event_id=f"{self.camera_id}_Z{self._event_counter:03d}",
                camera_id=self.camera_id, local_key=local_key,
                zone_id="", previous_zone_id=prev_zone, event_type="EXIT",
                timestamp_sec=ts, frame_index=frame_index,
                confidence=float(confidence),
            )
        else:
            ev = ZoneEvent(
                event_id=f"{self.camera_id}_Z{self._event_counter:03d}",
                camera_id=self.camera_id, local_key=local_key,
                zone_id=zone_id, previous_zone_id=prev_zone, event_type="ENTER",
                timestamp_sec=ts, frame_index=frame_index,
                confidence=float(confidence),
            )
        self.events.append(ev)
        return ev

    def current_zone_of(self, local_key: str) -> str:
        return self._current_zone.get(local_key, "")

    def all_events(self) -> list[ZoneEvent]:
        return list(self.events)
