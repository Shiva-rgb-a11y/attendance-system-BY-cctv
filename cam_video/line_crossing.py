"""Two independent virtual counting lines per camera.

Reference point: bottom-centre of the bounding box ((x1+x2)/2, y2).
A crossing fires only when the reference point changes side between two
consecutive observations of the SAME local track, with a per-track,
per-line cooldown to suppress jitter duplicates.

Crossing events are movement information only — never proof of identity.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CrossingEvent:
    camera_id: str
    local_key: str  # e.g. 'cam1_T003'
    line_name: str  # 'line1' | 'line2' (display names from config, e.g. LINE_1)
    direction: str  # 'positive' | 'negative' | 'unknown'
    timestamp_sec: float
    frame_index: int
    event_id: str = ""  # assigned by the counter, e.g. 'cam1_X001'
    confidence: float = 1.0  # tracker detection confidence at crossing time
    global_id: str = ""  # filled during reconciliation (empty = unresolved)


def _side(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """Signed side of point relative to directed line a->b (>0 left, <0 right)."""
    (px, py), (ax, ay), (bx, by) = point, a, b
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def reference_point(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


class LineCrossingCounter:
    def __init__(
        self,
        camera_id: str,
        line1: tuple[tuple[float, float], tuple[float, float]],
        line2: tuple[tuple[float, float], tuple[float, float]],
        cooldown_sec: float = 2.0,
    ) -> None:
        self.camera_id = camera_id
        self.lines = {"line1": (tuple(line1[0]), tuple(line1[1])),
                      "line2": (tuple(line2[0]), tuple(line2[1]))}
        self.cooldown_sec = cooldown_sec
        self._event_counter = 0
        self._last_side: dict[tuple[str, str], float] = {}  # (local_key, line) -> sign
        self._last_event_t: dict[tuple[str, str], float] = {}
        self.events: list[CrossingEvent] = []

    def update(
        self,
        local_key: str,
        bbox: tuple[float, float, float, float],
        timestamp_sec: float,
        frame_index: int,
        confidence: float = 1.0,
    ) -> list[CrossingEvent]:
        """Feed one observation; return (0-2) new crossing events."""
        pt = reference_point(bbox)
        fired: list[CrossingEvent] = []
        for line_name, (a, b) in self.lines.items():
            s = _side(pt, a, b)
            if abs(s) < 1e-9:
                continue  # on the line: keep previous side, no event
            sign = 1.0 if s > 0 else -1.0
            key = (local_key, line_name)
            prev = self._last_side.get(key)
            self._last_side[key] = sign
            if prev is None or prev == sign:
                continue  # first sighting or no transition
            last_t = self._last_event_t.get(key, float("-inf"))
            if timestamp_sec - last_t < self.cooldown_sec:
                continue  # debounce jitter
            direction = "positive" if sign > 0 else "negative"
            self._event_counter += 1
            ev = CrossingEvent(
                camera_id=self.camera_id,
                local_key=local_key,
                line_name=line_name,
                direction=direction,
                timestamp_sec=timestamp_sec,
                frame_index=frame_index,
                event_id=f"{self.camera_id}_X{self._event_counter:03d}",
                confidence=float(confidence),
            )
            self.events.append(ev)
            self._last_event_t[key] = timestamp_sec
            fired.append(ev)
        return fired

    def all_events(self) -> list[CrossingEvent]:
        return list(self.events)
