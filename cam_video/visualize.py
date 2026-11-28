"""Annotated output videos: boxes, local IDs, Global IDs, lines, zones, events."""
from __future__ import annotations

import cv2
import numpy as np

BOX_COLOR = (255, 0, 0)      # blue-ish for boxes
EVENT_COLOR = (0, 255, 255)  # yellow for crossing flashes
ZONE_EVENT_COLOR = (255, 0, 255)  # magenta for zone events
PENDING_COLOR = (0, 165, 255)  # orange for provisional identities


class VideoAnnotator:
    """Draws overlays on a frame (never resizes/crops the frame)."""

    def __init__(
        self,
        line1: tuple[tuple[int, int], tuple[int, int]],
        line2: tuple[tuple[int, int], tuple[int, int]],
        line_names: tuple[str, str] = ("LINE_1", "LINE_2"),
        line_colors: dict | None = None,
        line_thickness: int = 2,
        zones: list[dict] | None = None,
        zone_colors: dict | None = None,
    ) -> None:
        self.line1 = line1
        self.line2 = line2
        self.line_names = line_names
        self.line_colors = line_colors or {
            line_names[0]: (0, 0, 255), line_names[1]: (0, 255, 0)}
        self.line_thickness = line_thickness
        self.zones = zones or []
        self.zone_colors = zone_colors or {}

    def annotate(
        self,
        frame,
        tracks,
        gid_of: dict[str, str] | None = None,
        status_of: dict[str, str] | None = None,
        zone_of: dict[str, str] | None = None,
        recent_events: list | None = None,
        recent_zone_events: list | None = None,
        status_text: str = "",
    ):
        gid_of = gid_of or {}
        status_of = status_of or {}
        zone_of = zone_of or {}
        # -- virtual lines with configured names/colours -------------------
        for line, name in ((self.line1, self.line_names[0]),
                           (self.line2, self.line_names[1])):
            color = self.line_colors.get(name, (0, 0, 255))
            cv2.line(frame, tuple(map(int, line[0])), tuple(map(int, line[1])),
                     color, self.line_thickness)
            cv2.putText(frame, name, tuple(map(int, line[0])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # -- zone polygons with labels --------------------------------------
        for z in self.zones:
            pts = np.array(z["points"], dtype=np.int32).reshape((-1, 1, 2))
            color = self.zone_colors.get(z["zone_id"],
                                         self.zone_colors.get("default", (255, 0, 255)))
            cv2.polylines(frame, [pts], True, color, 2)
            lx, ly = int(pts[0][0][0]), int(pts[0][0][1])
            cv2.putText(frame, z["zone_id"], (lx, max(0, ly - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # -- tracks -----------------------------------------------------------
        for t in tracks:
            x1, y1, x2, y2 = (int(round(v)) for v in t.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
            gid = gid_of.get(t.local_key)
            istatus = status_of.get(t.local_key, "")
            zone = zone_of.get(t.local_key, "")
            if gid and istatus == "PROVISIONAL":
                id_txt, id_color = f"{gid} PENDING", PENDING_COLOR
            elif gid:
                id_txt, id_color = gid, BOX_COLOR
            elif istatus == "UNRESOLVED":
                id_txt, id_color = "unmatched", BOX_COLOR
            else:
                id_txt, id_color = "unmatched", BOX_COLOR
            label = f"{t.local_key} | {id_txt} {t.confidence:.2f}"
            if zone:
                label += f" | {zone}"
            cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, id_color, 2)
            # bottom-centre reference point
            cx, cy = (x1 + x2) // 2, y2
            cv2.circle(frame, (cx, cy), 4, BOX_COLOR, -1)
        if recent_events:
            y = 30
            for ev in recent_events[-4:]:
                txt = f"{ev.line_name} {ev.direction} {ev.local_key}"
                cv2.putText(frame, txt, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, EVENT_COLOR, 2)
                y += 28
        if recent_zone_events:
            y = frame.shape[0] - 80
            for ev in recent_zone_events[-2:]:
                txt = f"{ev.event_type} {ev.zone_id or ev.previous_zone_id} {ev.local_key}"
                cv2.putText(frame, txt, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, ZONE_EVENT_COLOR, 2)
                y += 28
        if status_text:
            cv2.putText(frame, status_text, (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame


class OutputWriter:
    """cv2.VideoWriter preserving the input's width/height/FPS."""

    def __init__(self, path: str, width: int, height: int, fps: float) -> None:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise IOError(
                f"Failed to open VideoWriter for: {path}. "
                "Check the output directory is writable and the codec is supported."
            )
        self.path = path

    def write(self, frame) -> None:
        self.writer.write(frame)

    def release(self) -> None:
        try:
            if self.writer is not None:
                self.writer.release()
        finally:
            self.writer = None  # type: ignore[assignment]
