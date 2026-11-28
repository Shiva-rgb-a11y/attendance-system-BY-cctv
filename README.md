# Atten - CCTV Attendance System Project

Python tools for multi-camera person tracking, face detection and quality
selection, dataset preparation, and a local Streamlit dashboard.

The current implementation is a computer-vision prototype. Cross-camera global
IDs are provisional tracking associations; the dashboard performs exact-file
lookup, not face recognition. Automated employee attendance integration is not
implemented.

## Project layout

| Directory | Purpose |
| --- | --- |
| `image_matcher/` | Streamlit dashboard and SQLite exact-file index |
| `face_detection/` | Photo/video face detection and best-face selection |
| `cam_video/` | Multi-camera tracking, global IDs, line crossings, and zones |
| `Code/` | Dataset preparation, auditing, validation, and video utilities |
| `docs/` | Project documents and research references |
| `unified_dataset/README.txt` | Local dataset layout and preparation notes |

## Dashboard setup

Use Python 3.10 or newer. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r image_matcher/requirements.txt
python -m pip install -r face_detection/requirements.txt
python -m streamlit run image_matcher/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. Configure the models described in
[face_detection/README.md](face_detection/README.md) before running detection.
Keep the dashboard local; it has no login system.

For exact-file lookup, restore your local dataset and manifests under
`unified_dataset/`, then run `python image_matcher/indexer.py`.
See [image_matcher/README.md](image_matcher/README.md) for full setup and usage.

## Multi-camera tracking

```powershell
python -m pip install -r cam_video/requirements.txt
cd cam_video
python main.py
```

Provide local videos and review the paths, camera lines, and processing limits
in `cam_video/config.py` first. See [cam_video/README.md](cam_video/README.md)
for model downloads and configuration.

## Local assets

Datasets, identity manifests, source footage, generated face crops and reports,
SQLite databases, virtual environments, downloaded model weights, and partial
downloads are excluded from Git. They remain in the original local workspace.
A fresh clone requires its own data and model setup. Model download sources and
license requirements are documented in the component READMEs.

The dataset preparation and validation utilities are in `Code/`; the expected
layout is documented in [unified_dataset/README.txt](unified_dataset/README.txt).
Some utilities retain paths specific to the original workspace; review those
paths before use.
