Current workspace: input videos are in ../unified_dataset/tracking/unlabelled/multicam_session_001/.
config.py uses these paths and the local yolov8n.pt. Old generated outputs and
preview videos are pending cleanup approval; outputs/ is recreated when needed. Historical
run results below describe the previous run, the next run.

# Multi-Camera Person Tracking and Global ID Assignment

Two-camera person tracking on `cam1.mp4` / `cam4.mp4`: YOLO person detection +
ByteTrack local tracking per camera, OSNet (or fallback) appearance embeddings,
tracklet-level cross-camera matching (Hungarian), provisional Global IDs,
line-crossing + zone events, annotated output videos, and structured CSV/JSON
exports. `cam1_lines.mp4` / `cam4_lines.mp4` are reference only — the pipeline
always reads the original videos.

## Environment

- Python 3.10+ (tested on 3.12, Windows; Linux works the same).
- CPU works; CUDA is used automatically when `torch.cuda.is_available()`.
- Install:

```bash
pip install -r requirements.txt
```

## Pretrained weights

- **YOLO** (`yolov8n.pt`, default in `config.py`): auto-downloaded by
  `ultralytics` on first run (needs internet once). To use another model, set
  `YOLO_MODEL_PATH` in `config.py` to a local `.pt` path.
- **OSNet** (`osnet_x1_0` via `torch.hub` repo `KaiyangZhou/deep-person-reid`):
  auto-downloaded on first run (needs internet once). If the download fails
  (offline machine, no torchreid), the pipeline logs a warning and uses the
  built-in `fallback-histogram-512` appearance backend so the run still
  completes — match scores from the fallback are weaker hints, re-run with
  OSNet when possible.

## Configuring line coordinates

Each camera has two virtual lines in `config.py` (`CAMERAS[i]["line1"/"line2"]`,
pixel coordinates in the ORIGINAL frame, origin top-left):

```python
{"camera_id": "cam1", "line1": ((582, 149), (1199, 1068)), ...}
```

1. Grab a frame: `python -c "import cv2; c=cv2.VideoCapture('cam1.mp4');
   _,f=c.read(); cv2.imwrite('frame.jpg',f)"`.
2. Read off `(x, y)` pixels for each line's endpoints (any image viewer /
   Paint / a frame inspection tool).
3. Edit `config.py` — `cam4` has its own independent coordinates, do not copy
   cam1's unless the scene really matches.
4. Lines are validated against actual frame size at startup; out-of-bounds
   coordinates raise a clear `ValueError`. Frames are never resized.
5. Line display names, colours (BGR), and thickness are set via `LINE_NAMES`,
   `LINE_COLORS`, `LINE_THICKNESS` in `config.py`.

## Configuring department / block zones

Zone entry/exit detection uses polygonal ROIs from `config.py` → `ZONES`
(per camera, pixel coordinates in the original frame). **No zones are defined
by default** — lines never imply zone geometry. To enable:

```python
ZONES = {
    "cam1": [
        {"zone_id": "DEPARTMENT_A", "points": [(100, 100), (800, 100),
                                               (800, 900), (100, 900)]},
    ],
    "cam4": [],
}
```

Zone vertices are validated like lines. Detection uses the bottom-centre
reference point with confirmation over `ZONE_CONFIRM_FRAMES` consecutive
observations (jitter suppression); `ZONE_EXIT_EVENTS` toggles EXIT events.
Zone events land in `outputs/zone_events.csv` with ENTER/EXIT type, zone and
previous-zone IDs, and the resolved Global ID (reconciled post-match, never
duplicated).

## Running

```bash
python main.py
```

Practical knobs in `config.py` (videos are ~35 min @ 60fps, full runs are slow
on CPU):

- `MAX_FRAMES_PER_CAMERA = 1500` + `FRAME_STRIDE = 5` for the executed run
  (300 processed frames covering ~125 s per camera);
  `None` / `1` for the full run.
- `EMBEDDING_SAMPLE_STRIDE` (ReID sampling per track), `SHOW_PREVIEW`,
  `UNMATCHED_POLICY` (`provisional` assigns each unmatched tracklet its own
  `PROVISIONAL` Global ID shown as `PENDING`; `unresolved` leaves it blank).
- `REID_SIMILARITY_THRESHOLD` (default 0.55), `TEMPORAL_MATCH_WINDOW_SEC`,
  `MIN_VALID_TRACKLET_LENGTH`, `ALLOWED_CAMERA_TRANSITIONS`.

Outputs (all under `outputs/`):

- `cam1_tracked.mp4`, `cam4_tracked.mp4` — same width/height/FPS as inputs,
  with boxes, `camX_T001` local IDs, Global IDs (`G0001`, or `G00xx PENDING`
  for provisional), confidence, zones + labels, both named lines, crossing and
  zone-event markers, match status. Videos are re-rendered after matching so
  Global IDs are never left blank.
- `frame_tracks.csv` — one row per person observation per frame (with
  `global_id`, `identity_status`, `track_status`, `zone_id`).
- `tracklets.csv` — one row per tracklet (intervals, frames, quality).
- `global_id_assignments.csv` — full association history incl. corrections.
- `crossing_events.csv` — debounced line crossings with direction + Global ID.
- `zone_events.csv` — ENTER/EXIT events (headers only until zones configured).
- `matching_candidates.csv` — every scored pair plus gated-out pairs with
  reasons (`below-threshold`, `not-selected-by-assignment`, `gated:…`).
- `tracklet_embeddings.npz` — representative embeddings keyed by track key
  (CSVs stay readable).
- `summary.json`, `run.log` — counts, timings, warnings, full log.

## GPU / CPU

Device is `cuda` iff `torch.cuda.is_available()`, else `cpu` (`config.DEVICE`).
YOLO + OSNet both follow it. CPU full-video runs are slow — use the smoke-test
knobs first.

## Known limitations

- ByteTrack IDs can fragment under long occlusions; fragments stay separate
  local tracklets (never force-merged).
- ReID threshold (0.55) is a starting point — it **requires validation
  against labelled footage**; appearance similarity alone never proves identity.
- Fallback histogram backend is much weaker than OSNet across viewpoints.
- No shared clock is assumed: matching uses per-video `frame_index / fps`
  timestamps plus a configurable temporal window.
- Uniforms / similar clothing cause false candidates — left `unmatched` unless
  clearly above threshold (conservative, Hungarian one-to-one).

## Validating matches manually

1. Note a confirmed pair from the summary, e.g. `cam1_T003 <-> cam4_T007 (G0001)`.
2. Open both output videos, seek to each tracklet's time range (printed
   intervals / visible in overlays) and compare clothing, gait, carried items.
3. True matches should agree in time (overlapping views) or plausible travel
   time (non-overlapping) AND appearance from multiple frames.
4. To tighten/loosen: adjust `REID_SIMILARITY_THRESHOLD` and re-run; pairs
   below threshold stay `unmatched` by design.

## Last executed run (audited)

- `python main.py` from `cam_video/`, CPU, 674 s.
- cam1: 1500 frames processed, 12937 detections, 301 local tracks, 68 crossings.
- cam4: 1500 frames processed, 13570 detections, 241 local tracks, 105 crossings.
- 309 valid tracklets → 23738 candidate pairs → 143 confirmed (Hungarian,
  threshold 0.55) → 166 Global IDs (23 provisional), 0 unresolved.
- 173 crossing events with Global IDs; 0 zone events (no zones configured).
- ReID backend was `fallback-histogram-512` (OSNet download blocked offline);
  fallback colour-histogram similarities run high, so several confirmed pairs
  need manual review — enable OSNet and re-run for trustworthy scores.

## Why a Global ID is not an employee ID

A Global ID (e.g. `G0001`) is a *hypothesis* that two camera-local tracklets
show the same physical person, based on spatio-temporal plausibility plus
appearance similarity. It is provisional, can be revised by later evidence
(audit trail in `global_id_manager.py`), and is never linked to HR records.
No face recognition, employee database, or attendance integration is included.
