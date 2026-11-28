# Atten Detection Studio

The local dashboard combines the existing annotated demonstration, photo face
detection, video tracking/quality selection, and SQLite exact-file lookup.
It does not identify people from faces. A missing hash match is not evidence
that a person is absent from the dataset.

Run from the project root:

```powershell
python -m pip install -r image_matcher/requirements.txt
python -m streamlit run image_matcher/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

You can also start with `python image_matcher/app.py`, including an IDE's
Run Python File command. The script starts the Streamlit server automatically.
Open http://localhost:8501 and keep the terminal open. Press Ctrl+C to stop.
The old `missing ScriptRunContext` / session-state warnings occurred when the
script ran without a Streamlit server; direct launch now handles this correctly.
If port 8501 is already in use, open the existing dashboard or use
`python image_matcher/app.py --server.port 8502` and open http://localhost:8502.

Detection uses `face_detection/.venv/Scripts/python.exe` on Windows (or
`.venv/bin/python` on Unix), falling back to the dashboard interpreter. Install
`face_detection/requirements.txt` in that environment and keep the configured
model files in `face_detection/models`.

Update the index in the sidebar if needed. Upload a JPG/PNG or an MP4, MOV,
AVI, MKV, or WebM (maximum 200 MB), then select **Run analysis**. Processing
runs synchronously with live logs; keep the tab open until completion.
Photos display face boxes and look up the original file bytes. Videos run the
existing person tracker, face detector, and quality selection, then check each
selected crop's bytes against the index. Database labels are returned only for
identical stored files. Detection still works before the database is indexed.

Each analysis gets an isolated `outputs/dashboard_runs/<random-id>` folder
with logs, reports and detection outputs. Uploaded source files are removed
after processing; derived outputs persist until manually removed. Failed runs
retain their diagnostic logs. The original demo and dataset are preserved.
Browser playback uses a generated VP8 WebM sidecar because the pipeline's MP4V
codec is not supported by many browsers; original MP4s remain downloadable.
Run `python image_matcher/test_dashboard.py` for a real-model integration smoke
check (creates retained test runs). Automated UI checks do not replace a manual
browser review.

## Existing file-index architecture

Exact dataset-file lookup with a local Streamlit GUI. This application does not
recognize faces or identify people from new photographs. No CNN, embeddings,
approximate matching, or training is involved.

## Run (from the Atten project root)

```powershell
python -m pip install -r image_matcher/requirements.txt
python image_matcher/indexer.py
python -m streamlit run image_matcher/app.py --server.address 127.0.0.1 --server.port 8501 --theme.base dark --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. Keep the service local: it has no login system.
Uploads remain in memory and are not saved as image files.

For a clean installation, create and activate a virtual environment before the
install command (`python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`).
The existing machine environment runs this application but has pre-existing
Streamlit dependency conflicts (packaging, pandas, Pillow). The attempted pip
installation could not resolve these because package-network access was blocked.

## Architecture

Recognition files → validate JPEG/PNG → stream SHA-256 → SQLite hash index.
Uploaded file → validate → stream SHA-256 → indexed SQL lookup → all exact records.
The GUI previews the uploaded file and selected stored file, shows metadata and
statistics, and records each submitted search in `outputs/lookup_history.csv`.

The index is `outputs/image_index.db`; `outputs/index_report.json` records scan
counts and excluded files. Source images are never changed or copied. Hashes may
repeat across paths; every record is retained. A match proves identical bytes,
not identity. Modified files generally return NOT FOUND. Results reflect the last
index update; update after changing the dataset.

## Metadata and usernames

`unified_dataset/manifests/recognition.csv` supplies subject IDs and splits,
checked against `manifests/identity_splits.csv` and the directory structure.
New files in a registered `recognition/<split>/<subject_id>/` directory can also
be indexed. Files without trustworthy subject/split metadata are reported and
excluded. Usernames are never inferred from filenames or image appearance.

Optionally create `unified_dataset/metadata/usernames.csv` with explicit mappings:

```csv
subject_id,username
```

Add your actual subject ID and username pairs, then update the index. Without
that file, the GUI reports username unavailable and displays the stored subject ID.
Conflicting username mappings abort the update.

## Updating and errors

The default update skips decoding and hashing files whose size, modification
time, and change time are unchanged, while refreshing metadata. Use the GUI's
rehash checkbox or `python image_matcher/indexer.py --force` for a complete
integrity recheck. Deleted or invalid files are removed from the index.
Updates are atomic: unexpected failures roll back the entire update. An absent
recognition directory or missing required manifests aborts without removing data.
Individual corrupt, unsupported, or inconsistent files are listed in the report.
Only one image is decoded at a time; image bytes are never stored in SQLite.

Dataset splits are train, val, and test. They are all indexed because this is
file membership lookup, not a training/evaluation pipeline. SQLite and CSV contain
local dataset metadata; do not publish them. History appends are protected across
sessions in one GUI process; run only one GUI process against a history file.

## Validation

`outputs/validation_tests.json` records the executed checks. Duplicate, corrupt,
deleted-file, and explicit username tests use a temporary fixture copied from
one real dataset file, preserving the original dataset. Full-dataset searches
check real images against their manifest labels, an unrelated generated image,
and a resized dataset image. Streamlit AppTest checks result rendering; the
local server health endpoint checks service availability. These checks do not
replace a manual browser visual review.
