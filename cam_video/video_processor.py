"""Video opening, metadata reporting, and sequential frame reading."""
from __future__ import annotations

from dataclasses import dataclass

import cv2


@dataclass
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


class VideoReader:
    """Thin wrapper around cv2.VideoCapture with validation and cleanup."""

    def __init__(self, path: str, camera_id: str) -> None:
        self.path = path
        self.camera_id = camera_id
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(
                f"[{camera_id}] Cannot open video file: {path}. "
                "Check the file exists and is a readable video."
            )
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = count if count > 0 else 0
        self.duration_sec = (
            self.frame_count / self.fps if self.fps > 0 and self.frame_count else 0.0
        )
        self._frame_index = -1  # index of last *returned* frame
        self._finished = False

    # -- metadata -------------------------------------------------------
    def metadata(self) -> VideoMetadata:
        return VideoMetadata(
            path=self.path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            frame_count=self.frame_count,
            duration_sec=self.duration_sec,
        )

    def report(self) -> str:
        m = self.metadata()
        return (
            f"[{self.camera_id}] {m.path} | "
            f"{m.width}x{m.height} @ {m.fps:.2f}fps | "
            f"frames={m.frame_count} duration={m.duration_sec:.1f}s"
        )

    # -- reading --------------------------------------------------------
    def read(self) -> tuple[bool, object | None, int, float]:
        """Read the next frame.

        Returns (ok, frame, frame_index, timestamp_sec). When the video ends,
        ok is False and frame is None. Never raises StopIteration.
        """
        if self._finished:
            return False, None, self._frame_index, self.timestamp()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._finished = True
            return False, None, self._frame_index, self.timestamp()
        self._frame_index += 1
        return True, frame, self._frame_index, self.timestamp()

    def timestamp(self) -> float:
        """Timestamp (seconds) of the last returned frame."""
        if self._frame_index < 0:
            return 0.0
        return self._frame_index / self.fps if self.fps > 0 else 0.0

    @property
    def frame_index(self) -> int:
        return self._frame_index

    # -- cleanup --------------------------------------------------------
    def release(self) -> None:
        try:
            if self.cap is not None:
                self.cap.release()
        finally:
            self.cap = None  # type: ignore[assignment]

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.release()
