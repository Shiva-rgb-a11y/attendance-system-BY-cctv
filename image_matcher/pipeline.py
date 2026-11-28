"""Isolated detection processes and exact-file database integration."""
import csv
import json
import subprocess
import sys
import uuid
from pathlib import Path
from database import ROOT
from matcher import search

DETECTION = ROOT / 'face_detection'
RUNS = ROOT / 'outputs/dashboard_runs'
VIDEO_TYPES = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png'}
MAX_BYTES = 200 * 1024 * 1024


def browser_video(source):
    """Make a VP8 WebM preview without replacing the pipeline's original MP4."""
    import cv2
    source = Path(source)
    destination = source.with_name(source.stem + '_browser.webm')
    if destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
        return destination
    temporary = destination.with_name(uuid.uuid4().hex + '.webm')
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video preview')
        width, height = int(cap.get(3)), int(cap.get(4))
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'VP80'), cap.get(5) or 25, (width, height))
        if not writer.isOpened():
            raise RuntimeError('VP8 codec unavailable; use the MP4 download')
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            count += 1
        if not count:
            raise ValueError('Video has no decodable frames')
        writer.release()
        temporary.replace(destination)
    finally:
        cap.release()
        if writer:
            writer.release()
        temporary.unlink(missing_ok=True)
    return destination


def interpreter():
    local = DETECTION / '.venv' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    return str(local if local.exists() else Path(sys.executable))


def process_upload(upload, indexed, progress=lambda message: None):
    suffix = Path(upload.name).suffix.lower()
    if suffix not in VIDEO_TYPES | IMAGE_TYPES:
        raise ValueError('Unsupported file type')
    if upload.size > MAX_BYTES:
        raise ValueError('Upload must be 200 MB or smaller')
    folder = RUNS / uuid.uuid4().hex
    folder.mkdir(parents=True)
    source = folder / ('upload' + suffix)
    source.write_bytes(upload.getvalue())
    video = suffix in VIDEO_TYPES
    result = dict(kind='video' if video else 'photo', folder=str(folder), filename=upload.name)
    # Match original photo bytes, never the re-encoded annotated preview.
    output = folder / 'detection'
    command = [interpreter(), '-u', str(DETECTION / ('main.py' if video else 'photo_run.py')),
               '--input', str(source), '--output', str(output)]
    if video:
        command.append('--headless')
    try:
        if not video and indexed:
            with source.open('rb') as stream:
                result['lookup'] = search(stream, upload.name)
        with (folder / 'pipeline.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=str(DETECTION), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as child:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    progress(line.strip())
                if child.wait() != 0:
                    raise RuntimeError(f'Detection failed. Details: {folder / "pipeline.log"}')
        if video:
            result['summary'] = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            with (output / 'best_faces.csv').open(newline='', encoding='utf-8') as stream:
                result['faces'] = list(csv.DictReader(stream))
            for face in result['faces']:
                path = Path(face['image_path'])
                path = path if path.is_absolute() else DETECTION / path
                face['image_path'] = str(path)
                if indexed:
                    with path.open('rb') as stream:
                        face['lookup'] = search(stream, path.name, history_path=None)
        else:
            result['faces'] = json.loads((output / 'photo.json').read_text(encoding='utf-8'))
        result['status'] = 'complete'
    except Exception as exc:
        result.update(status='failed', error=str(exc))
    finally:
        source.unlink(missing_ok=True)
    (folder / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
