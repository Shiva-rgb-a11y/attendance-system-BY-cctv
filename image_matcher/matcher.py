"""Exact bytes only: no face recognition or approximate identity assignment."""
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import warnings

from PIL import Image
from database import ROOT, DEFAULT_DB, connect

HISTORY = ROOT / 'outputs/lookup_history.csv'
HISTORY_LOCK = Lock()
FIELDS = ['search_time', 'uploaded_filename', 'sha256_hash', 'match_status',
          'matched_image_count', 'matched_subject_ids', 'matching_method']


def fingerprint(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    stream.seek(0)
    return digest.hexdigest()


def validate_image(stream):
    stream.seek(0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(stream) as im:
            if im.format not in {'JPEG', 'PNG'}:
                raise ValueError('Only JPEG and PNG images are supported.')
            size = im.size
            im.verify()
        stream.seek(0)
        with Image.open(stream) as im:
            im.load()
    stream.seek(0)
    return size


def ensure_history(path=HISTORY):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_LOCK:
        if not path.exists() or path.stat().st_size == 0:
            with path.open('w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def search(stream, filename, db_path=DEFAULT_DB, history_path=HISTORY):
    dimensions = validate_image(stream)
    digest = fingerprint(stream)
    db = connect(db_path)
    try:
        if not db.execute("SELECT 1 FROM settings WHERE key='last_indexed_at'").fetchone():
            raise ValueError('Build the dataset index before searching.')
        matches = [dict(r) for r in db.execute('SELECT * FROM images WHERE sha256_hash=? ORDER BY image_path', (digest,))]
    finally:
        db.close()
    result = dict(status='FOUND' if matches else 'NOT FOUND', sha256_hash=digest,
                  matches=matches, dimensions=dimensions, method='SHA-256 exact file match')
    if history_path is not None:
        ensure_history(history_path)
        # Prevent spreadsheet formulas in untrusted uploaded filenames.
        safe_name = str(filename)
        if safe_name.lstrip().startswith(('=', '+', '-', '@')):
            safe_name = "'" + safe_name
        with HISTORY_LOCK, Path(history_path).open('a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(dict(
                search_time=datetime.now(timezone.utc).isoformat(), uploaded_filename=safe_name,
                sha256_hash=digest, match_status=result['status'], matched_image_count=len(matches),
                matched_subject_ids=';'.join(sorted({r['subject_id'] for r in matches if r['subject_id']})),
                matching_method=result['method']))
    return result
