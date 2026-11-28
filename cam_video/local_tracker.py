"""Independent multi-object tracking per camera (ByteTrack via Ultralytics).

Each camera gets its own LocalTracker instance (own YOLO model handle), so
local IDs are only meaningful together with the camera ID, e.g. ``cam1_T001``.
The ``track_key`` (camera_id + zero-padded tracker id) is globally unique
across camera-local tracks. This module never merges tracks across cameras.

NOTE: local IDs identify tracker trajectories, not permanent identities —
a track may fragment after occlusion and reappear under a new ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def format_track_key(camera_id: str, track_id: int) -> str:
    """Camera-scoped, globally unique track key, e.g. 'cam1_T001'."""
    return f"{camera_id}_T{int(track_id):03d}"


def parse_track_id(track_key: str) -> int:
    """Recover the numeric tracker id from a track key."""
    return int(track_key.split("_T")[-1])


@dataclass
class Track:
    track_id: int  # raw local tracker id (int)
    bbox: tuple[float, float, float, float]
    confidence: float
    camera_id: str

    @property
    def local_key(self) -> str:
        """Camera-scoped identity, e.g. 'cam1_T001'."""
        return format_track_key(self.camera_id, self.track_id)


@dataclass
class TrackEvent:
    kind: str  # "created" | "updated" | "terminated"
    local_key: str
    track_id: int
    camera_id: str
    frame_index: int


class LocalTracker:
    """Per-camera ByteTrack wrapper with history and lifecycle events."""

    def __init__(
        self,
        camera_id: str,
        model_path: str = "yolov8n.pt",
        tracker_config: str = "bytetrack.yaml",
        conf_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.camera_id = camera_id
        self.model_path = model_path
        self.tracker_config = tracker_config
        self.conf_threshold = conf_threshold
        self.device = device
        self._model = None
        self.histories: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._seen: set[str] = set()
        self._active: set[str] = set()
        self.events: list[TrackEvent] = []

    def _ensure_model(self):  # -> ultralytics.YOLO
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for tracking. "
                    "Install it with: pip install ultralytics"
                ) from exc
            try:
                self._model = YOLO(self.model_path)
            except Exception as exc:
                raise IOError(
                    f"[{self.camera_id}] Failed to load YOLO model "
                    f"'{self.model_path}': {exc}"
                ) from exc
        return self._model

    def update(self, frame, frame_index: int) -> list[Track]:
        """Run tracker on one frame; return active tracks for this camera."""
        model = self._ensure_model()
        try:
            results = model.track(
                frame,
                persist=True,
                tracker=self.tracker_config,
                classes=[0],
                conf=self.conf_threshold,
                verbose=False,
                device=self.device,
            )
        except Exception:
            return []
        if not results:
            return self._mark_all_terminated(frame_index)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return self._mark_all_terminated(frame_index)
        try:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
        except Exception:
            return []
        tracks: list[Track] = []
        current_keys: set[str] = set()
        for b, c, tid in zip(xyxy, conf, ids):
            x1, y1, x2, y2 = (float(v) for v in b)
            if x2 <= x1 or y2 <= y1:
                continue
            key = format_track_key(self.camera_id, int(tid))
            current_keys.add(key)
            tracks.append(
                Track(
                    track_id=int(tid),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(c),
                    camera_id=self.camera_id,
                )
            )
            self.histories.setdefault(key, []).append((frame_index, (x1, y1, x2, y2)))
            if key not in self._seen:
                self._seen.add(key)
                self.events.append(
                    TrackEvent("created", key, int(tid), self.camera_id, frame_index)
                )
            else:
                self.events.append(
                    TrackEvent("updated", key, int(tid), self.camera_id, frame_index)
                )
        # Termination: previously active keys that disappeared this frame.
        for key in sorted(self._active - current_keys):
            tid = parse_track_id(key)
            self.events.append(
                TrackEvent("terminated", key, tid, self.camera_id, frame_index)
            )
        self._active = current_keys
        return tracks

    def _mark_all_terminated(self, frame_index: int) -> list[Track]:
        for key in sorted(self._active):
            tid = parse_track_id(key)
            self.events.append(
                TrackEvent("terminated", key, tid, self.camera_id, frame_index)
            )
        self._active = set()
        return []

    def reset(self) -> None:
        """Forget tracker state (model persist state is re-created on demand)."""
        self._model = None
        self.histories.clear()
        self._seen.clear()
        self._active.clear()
        self.events.clear()

    # -- introspection helpers -------------------------------------------
    def known_local_keys(self) -> list[str]:
        return sorted(self._seen)

    def history(self, local_key: str):
        return self.histories.get(local_key, [])
