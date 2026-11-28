# Best clear face from each video

Run the batch pipeline from PowerShell:

```powershell
.\.venv\Scripts\python.exe -B -u batch_run.py
```

It recursively reads videos in `data` and saves one highest-ranked accepted
face crop for each video:

```text
outputs/
  faces/
    1/best.jpg
    2/best.jpg
    ...
  results.json
```

`results.json` records completed videos, selected source frames/times, quality
scores, hashes, failures, and videos without a qualifying clear face. Completed
results are reused after checking the source and saved-image hashes. No blurry
or rejected face is saved just to fill a quota. Temporary per-track crops and
reports are removed after each video. The batch does not generate annotated
videos. Input videos are never modified.

## Pipeline files

- `batch_run.py`: batch processing and one-picture-per-video selection.
- `main.py`: single-video tracking, scoring, selection, and verification.
- `detector_tracker.py`: YOLO person detection and ByteTrack trajectories.
- `face_processor.py`: SCRFD face detection, pose/quality checks, and crops.
- `config.py`: model paths, thresholds, and processing settings.
- `models/`: required YOLO and SCRFD detection weights.
- `.venv/` and `requirements.txt`: Python environment and dependencies.
- `data/`: source videos; `outputs/`: saved results.

The batch processes every decoded frame for person tracking and checks faces
every third frame. It ranks accepted crops by sharpness, original resolution,
pose, lighting, and visibility. It chooses the highest-quality crop across
eligible local tracks for each video. Saved pictures are original padded face
crops, without enhancement. There is no recognition or identity matching.
The pose score uses five landmarks as a heuristic, not measured 3D head angles.
Quality settings are in `config.py`; small, blurred, badly lit, strongly turned,
or ambiguously assigned faces can be rejected. A video with no accepted face
is recorded as `no_clear_face` in `results.json`.

For a clean environment, create a Python virtual environment and install
`requirements.txt`. The prepared `.venv` already contains the dependencies.
CPU is supported; compatible CUDA installations are detected automatically.

`main.py --headless` also supports the single video configured in `config.py`
and retains its detailed reports and annotated-video behavior. Use
`batch_run.py` for the simplified face-only batch output above.

## Model sources

- `models/yolo11n.pt`: [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt), subject to Ultralytics AGPL-3.0/enterprise licensing.
- `models/buffalo_sc/det_500m.onnx`: SCRFD from the [InsightFace buffalo_sc release](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip). InsightFace pretrained weights are restricted to non-commercial research; obtain appropriate licensing for commercial use.

Processing is local. This workspace is inside OneDrive, so OS sync may copy
files independently. Configured retention is seven days; deletion is manual.
# Dashboard integration

The combined local interface is `image_matcher/app.py` (see its README).
Individual uploaded videos run in isolated processes using:

```powershell
python face_detection/main.py --headless --input path/to/video.mp4 --output outputs/my_run
```

Without these flags, existing configuration and batch behavior are preserved.
`photo_run.py --input photo.jpg --output outputs/photo_run` detects faces in
still images. Neither entry point performs face recognition or identity matching.

