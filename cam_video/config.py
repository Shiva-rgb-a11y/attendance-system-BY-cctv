"""Central configuration for the multi-camera person tracking system.

All tunable settings live here. No other module should hardcode paths,
line coordinates, model names, or thresholds.
"""
from __future__ import annotations

import os
import torch

# ---------------------------------------------------------------------------
# Pipeline and prepared dataset paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(os.path.dirname(BASE_DIR), "unified_dataset", "tracking",
                         "unlabelled", "multicam_session_001")

# ---------------------------------------------------------------------------
# Device selection: CUDA when available, otherwise CPU.
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Detector (Ultralytics YOLO) settings
# ---------------------------------------------------------------------------
# Ultralytics resolves "yolov8n.pt" by auto-downloading it on first use.
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")
PERSON_CLASS_ID = 0
PERSON_CONF_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Tracker (ByteTrack via Ultralytics) settings
# ---------------------------------------------------------------------------
TRACKER_CONFIG = "bytetrack.yaml"  # shipped with ultralytics
TRACKER_IOU_THRESHOLD = 0.3
TRACKER_CONF_THRESHOLD = PERSON_CONF_THRESHOLD

# ---------------------------------------------------------------------------
# ReID (OSNet) settings
# ---------------------------------------------------------------------------
# Preferred: OSNet pretrained weights through torchreid / torch.hub.
# Fallback (when weights or torchreid are unavailable) is a deterministic
# appearance descriptor — see feature_extractor.py.
OSNET_MODEL_NAME = "osnet_x1_0"
OSNET_SOURCE = "KaiyangZhou/deep-person-reid"  # torch.hub repo
OSNET_PRETRAINED = True
EMBEDDING_DIM_FALLBACK = 512  # used when OSNet weights are unavailable

# Embedding quality filtering
MIN_CROP_WIDTH = 24
MIN_CROP_HEIGHT = 48
MIN_CROP_AREA = MIN_CROP_WIDTH * MIN_CROP_HEIGHT
BLUR_THRESHOLD = 30.0  # Laplacian variance below this => blurred, rejected

# A tracklet is only eligible for cross-camera matching if it has at least
# this many good-quality observations.
MIN_VALID_TRACKLET_LENGTH = 5
# Max good frames aggregated per tracklet (keeps memory bounded).
MAX_FRAMES_PER_TRACKLET = 30

# ---------------------------------------------------------------------------
# Cross-camera matching settings
# ---------------------------------------------------------------------------
# Cosine-similarity threshold for a candidate to become a confirmed match.
# THIS THRESHOLD REQUIRES VALIDATION AGAINST LABELLED FOOTAGE. A high score
# suggests similar appearance, it never guarantees identity.
REID_SIMILARITY_THRESHOLD = 0.55
# Temporal window: two tracklets whose observation intervals are farther
# apart than this (seconds) are not considered plausible candidates,
# unless the views are known to be non-overlapping (see below).
TEMPORAL_MATCH_WINDOW_SEC = 600.0
# Camera transition constraints: set of allowed (cam_a, cam_b) pairs.
# None means "any camera pair is allowed".
ALLOWED_CAMERA_TRANSITIONS: set[tuple[str, str]] | None = {
    ("cam1", "cam4"),
    ("cam4", "cam1"),
}
# Whether the two views overlap in time (synchronized) or not. The matcher
# handles both, but logs the assumption for transparency.
CAMERAS_OVERLAPPING = True  # set False for non-overlapping views

# ---------------------------------------------------------------------------
# Virtual lines: names, colours (BGR), thickness.
# Each camera entry below references its own line coordinates; names and
# styles are shared so overlays stay comparable across cameras.
# ---------------------------------------------------------------------------
CAM1_LINE_1 = ((582, 149), (1199, 1068))
CAM1_LINE_2 = ((1584, 192), (4, 581))
LINE_NAMES = ("LINE_1", "LINE_2")
LINE_COLORS = {"LINE_1": (0, 0, 255), "LINE_2": (0, 255, 0)}  # BGR: red, green
LINE_THICKNESS = 2

# ---------------------------------------------------------------------------
# Department / block zones (polygonal regions of interest, per camera).
# ---------------------------------------------------------------------------
# A zone is a named polygon: {"zone_id": ..., "points": [(x, y), ...]}.
# Coordinates are pixels in the ORIGINAL frame (same system as the lines).
# NO zones are defined by default: two virtual lines do NOT automatically
# form a meaningful department boundary, so nothing is invented here.
# To enable zone entry/exit detection, add entries, e.g.:
#   ZONES = {
#       "cam1": [
#           {"zone_id": "DEPARTMENT_A", "points": [(100, 100), (800, 100),
#                                                 (800, 900), (100, 900)]},
#           {"zone_id": "BLOCK_1", "points": [(1000, 200), (1800, 200),
#                                             (1800, 950), (1000, 950)]},
#       ],
#       "cam4": [],
#   }
# Zone events (ENTER/EXIT) are then written to outputs/zone_events.csv.
ZONES: dict[str, list[dict]] = {
    "cam1": [],
    "cam4": [],
}
ZONE_COLORS = {"default": (255, 0, 255)}  # BGR magenta
ZONE_CONFIRM_FRAMES = 5  # consecutive frames inside a zone before ENTER fires
ZONE_EXIT_EVENTS = True  # also emit EXIT events when a person leaves a zone
ZONE_EXIT_CONFIRM_FRAMES = 5
# NOTE: cam4 lines are deliberately DIFFERENT from cam1 lines. Adjust them
# to your scene with the procedure described in README.md.
CAMERAS = [
    {
        "camera_id": "cam1",
        "video": os.path.join(VIDEO_DIR, "cam1.mp4"),
        "line1": CAM1_LINE_1,
        "line2": CAM1_LINE_2,
        "output_video": os.path.join(BASE_DIR, "outputs", "cam1_tracked.mp4"),
    },
    {
        "camera_id": "cam4",
        "video": os.path.join(VIDEO_DIR, "cam4.mp4"),
        "line1": ((320, 200), (980, 1000)),
        "line2": ((1620, 260), (120, 720)),
        "output_video": os.path.join(BASE_DIR, "outputs", "cam4_tracked.mp4"),
    },
]

# ---------------------------------------------------------------------------
# Runtime / output settings
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
OUTPUT_TRACKLETS_CSV = os.path.join(OUTPUT_DIR, "tracklets.csv")
OUTPUT_GLOBAL_IDS_CSV = os.path.join(OUTPUT_DIR, "global_id_assignments.csv")
OUTPUT_CROSSINGS_CSV = os.path.join(OUTPUT_DIR, "crossing_events.csv")
OUTPUT_ZONES_CSV = os.path.join(OUTPUT_DIR, "zone_events.csv")
OUTPUT_FRAME_TRACKS_CSV = os.path.join(OUTPUT_DIR, "frame_tracks.csv")
OUTPUT_CANDIDATES_CSV = os.path.join(OUTPUT_DIR, "matching_candidates.csv")
OUTPUT_EMBEDDINGS_NPZ = os.path.join(OUTPUT_DIR, "tracklet_embeddings.npz")
OUTPUT_SUMMARY_JSON = os.path.join(OUTPUT_DIR, "summary.json")
OUTPUT_RUN_LOG = os.path.join(OUTPUT_DIR, "run.log")
SHOW_PREVIEW = False
# Practicality knobs: None = process the whole video.
# Videos here are ~35 min @ 60fps (~125k frames); a full CPU run takes many
# hours. Execution setting below processes the opening segment of each video
# (1500 read frames at stride 5 = 300 processed frames covering ~125 s).
# For the full videos set MAX_FRAMES_PER_CAMERA = None and FRAME_STRIDE = 1.
MAX_FRAMES_PER_CAMERA: int | None = 1500
FRAME_STRIDE = 5  # process every Nth frame (1 = every frame)
# Extract ReID embeddings at most every Nth observation of each track
# (1 = every observation; larger = faster, slightly noisier tracklets).
EMBEDDING_SAMPLE_STRIDE = 3
LINE_CROSSING_COOLDOWN_SEC = 2.0
# Policy for tracklets with no reliable cross-camera match:
#   "provisional" — assign a unique provisional Global ID (status PROVISIONAL)
#   "unresolved"  — leave without any Global ID (listed in unmatched tracks)
UNMATCHED_POLICY = "provisional"


def _validate_line(
    line: tuple[tuple[int, int], tuple[int, int]],
    width: int,
    height: int,
    camera_id: str,
    line_name: str,
) -> None:
    """Raise ValueError with a clear message if a line is out of bounds."""
    (x1, y1), (x2, y2) = line
    for x, y in ((x1, y1), (x2, y2)):
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Invalid {line_name} for camera '{camera_id}': point ({x}, {y}) "
                f"is outside frame dimensions {width}x{height}. "
                f"Full line: {line}. Update config.py CAMERAS entry."
            )
    if (x1, y1) == (x2, y2):
        raise ValueError(
            f"Invalid {line_name} for camera '{camera_id}': degenerate "
            f"zero-length line {line}."
        )


def validate_lines_for_frame(
    camera_id: str,
    line1: tuple[tuple[int, int], tuple[int, int]],
    line2: tuple[tuple[int, int], tuple[int, int]],
    width: int,
    height: int,
) -> None:
    """Validate both virtual lines against actual frame dimensions."""
    _validate_line(line1, width, height, camera_id, "line1")
    _validate_line(line2, width, height, camera_id, "line2")


def validate_zones_for_frame(
    camera_id: str,
    zones: list[dict],
    width: int,
    height: int,
) -> None:
    """Validate zone polygon vertices. Raises ValueError with clear details."""
    seen: set[str] = set()
    for z in zones:
        zid = z.get("zone_id", "?")
        if zid in seen:
            raise ValueError(
                f"Duplicate zone_id '{zid}' for camera '{camera_id}'."
            )
        seen.add(zid)
        pts = z.get("points", [])
        if len(pts) < 3:
            raise ValueError(
                f"Zone '{zid}' for camera '{camera_id}' needs >=3 vertices, "
                f"got {len(pts)}."
            )
        for (x, y) in pts:
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(
                    f"Invalid vertex ({x}, {y}) of zone '{zid}' for camera "
                    f"'{camera_id}': outside frame {width}x{height}. "
                    f"Fix ZONES in config.py."
                )
