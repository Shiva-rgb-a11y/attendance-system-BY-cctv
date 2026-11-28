"""Person appearance embeddings (OSNet ReID with a transparent fallback).

Preferred path: pretrained OSNet via torch.hub
(``KaiyangZhou/deep-person-reid`` -> ``osnet_x1_0``). This downloads the
model code + weights once (needs internet) and runs on CUDA when available.

Fallback path: if torch.hub / weights are unavailable (offline machine, no
torchreid), a deterministic appearance descriptor is used instead: a
L2-normalized HSV colour histogram (8x8x8 = 512-D) over the person crop.
The fallback keeps the pipeline executable and is clearly flagged in the
tracklet metadata (``model='fallback-histogram-512'`` vs ``'osnet_x1_0'``).

The module NEVER creates a Global ID and NEVER claims embeddings uniquely
identify people. It only produces finite, normalized vectors plus quality
metadata; identity decisions happen in cross_camera_matcher.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class TrackletData:
    camera_id: str
    local_key: str  # e.g. 'cam1_T003'
    local_track_id: int
    embedding: np.ndarray  # L2-normalized, finite
    quality: float  # mean quality of aggregated frames, 0..1
    observation_count: int  # good-quality frames aggregated
    total_observations: int  # all frames seen for this local track
    first_timestamp_sec: float
    last_timestamp_sec: float
    model: str = "unknown"
    start_frame: int = -1
    end_frame: int = -1


class FeatureExtractor:
    """Extract + aggregate per-tracklet appearance embeddings."""

    def __init__(
        self,
        model_name: str = "osnet_x1_0",
        hub_source: str = "KaiyangZhou/deep-person-reid",
        pretrained: bool = True,
        device: str = "cpu",
        min_width: int = 24,
        min_height: int = 48,
        blur_threshold: float = 30.0,
        max_frames_per_tracklet: int = 30,
    ) -> None:
        self.model_name = model_name
        self.hub_source = hub_source
        self.pretrained = pretrained
        self.device = device
        self.min_width = min_width
        self.min_height = min_height
        self.blur_threshold = blur_threshold
        self.max_frames = max_frames_per_tracklet
        self._model = None
        self._model_kind = "uninitialized"  # 'osnet' | 'fallback-histogram-512'
        self._osnet_error: str | None = None

    # -- model loading (lazy) -------------------------------------------
    def _ensure_model(self) -> str:
        if self._model is not None:
            return self._model_kind
        if self.pretrained:
            try:
                import torch
                model = torch.hub.load(
                    self.hub_source, self.model_name, pretrained=True, verbose=False
                )
                model.eval()
                model.to(self.device)
                self._model = model
                self._model_kind = "osnet"
                return self._model_kind
            except Exception as exc:  # offline / no weights / hub failure
                self._osnet_error = str(exc)
        self._model = "fallback"
        self._model_kind = "fallback-histogram-512"
        return self._model_kind

    @property
    def active_model(self) -> str:
        return self._ensure_model()

    @property
    def osnet_error(self) -> str | None:
        self._ensure_model()
        return self._osnet_error

    # -- per-crop embedding ----------------------------------------------
    def _crop_is_valid(self, frame: np.ndarray, bbox) -> tuple[bool, np.ndarray | None]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return False, None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < self.min_width or y2 - y1 < self.min_height:
            return False, None
        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            return False, None
        return True, crop

    def _crop_quality(self, crop: np.ndarray) -> float:
        """Quality in [0, 1]; 0 rejects the crop (too small / too blurry)."""
        ch, cw = crop.shape[:2]
        if ch < self.min_height or cw < self.min_width:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur < self.blur_threshold:
            return 0.0
        size_score = min(1.0, (cw * ch) / (128.0 * 256.0))
        blur_score = min(1.0, blur / 300.0)
        return float(0.5 * size_score + 0.5 * blur_score)

    def extract_single(self, frame: np.ndarray, bbox) -> tuple[np.ndarray | None, float]:
        """Embed one crop. Returns (embedding or None, quality)."""
        kind = self._ensure_model()
        ok, crop = self._crop_is_valid(frame, bbox)
        if not ok or crop is None:
            return None, 0.0
        quality = self._crop_quality(crop)
        if quality <= 0.0:
            return None, 0.0
        if kind == "osnet":
            emb = self._osnet_embed(crop)
        else:
            emb = self._histogram_embed(crop)
        if emb is None or not np.all(np.isfinite(emb)):
            return None, 0.0
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-9 or not np.isfinite(norm):
            return None, 0.0
        return (emb / norm).astype(np.float32), quality

    def _osnet_embed(self, crop: np.ndarray) -> np.ndarray | None:
        try:
            import torch
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (128, 256))
            arr = rgb.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            tensor = tensor.to(self.device)
            with torch.no_grad():
                feats = self._model(tensor)
                if isinstance(feats, (tuple, list)):
                    feats = feats[0]
                emb = feats.detach().cpu().numpy().reshape(-1)
            return emb.astype(np.float32)
        except Exception:
            return None

    @staticmethod
    def _histogram_embed(crop: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        vec = hist.flatten().astype(np.float32)
        vec = np.sqrt(vec + 1e-9)  # Hellinger-style stabilization
        return vec  # normalized by caller

    # -- tracklet aggregation ---------------------------------------------
    def aggregate(
        self,
        camera_id: str,
        local_track_id: int,
        observations: list[tuple[np.ndarray, tuple, float]],
    ) -> TrackletData | None:
        """Aggregate good-quality frames into one representative embedding.

        observations: list of (frame, bbox, timestamp_sec).
        Returns None when there are no valid crops at all (caller decides
        whether the tracklet is eligible via MIN_VALID_TRACKLET_LENGTH).
        """
        local_key = f"{camera_id}_T{local_track_id}"
        embs: list[np.ndarray] = []
        quals: list[float] = []
        stamps: list[float] = []
        for frame, bbox, ts in observations[: self.max_frames * 4]:
            if len(embs) >= self.max_frames:
                break
            emb, q = self.extract_single(frame, bbox)
            if emb is not None and q > 0:
                embs.append(emb)
                quals.append(q)
                stamps.append(float(ts))
        total = len(observations)
        if not embs:
            return None
        stacked = np.stack(embs, axis=0)
        mean_emb = stacked.mean(axis=0)
        norm = float(np.linalg.norm(mean_emb))
        if norm <= 1e-9 or not np.all(np.isfinite(mean_emb)):
            return None
        mean_emb = (mean_emb / norm).astype(np.float32)
        return TrackletData(
            camera_id=camera_id,
            local_key=local_key,
            local_track_id=int(local_track_id),
            embedding=mean_emb,
            quality=float(np.mean(quals)),
            observation_count=len(embs),
            total_observations=total,
            first_timestamp_sec=float(min(stamps)),
            last_timestamp_sec=float(max(stamps)),
            model=self._ensure_model(),
        )
