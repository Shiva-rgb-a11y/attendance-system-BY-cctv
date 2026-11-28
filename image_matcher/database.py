"""Persistent local exact-file index. One row per dataset path."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / 'outputs/image_index.db'


def connect(path=DEFAULT_DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS images (
            image_id INTEGER PRIMARY KEY, sha256_hash TEXT NOT NULL,
            image_path TEXT NOT NULL UNIQUE, filename TEXT NOT NULL,
            subject_id TEXT, username TEXT, dataset_split TEXT,
            width INTEGER, height INTEGER, file_size INTEGER,
            indexed_at TEXT NOT NULL, extension TEXT, mtime_ns INTEGER,
            ctime_ns INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_images_hash ON images(sha256_hash);
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    ''')
    return db


def statistics(path=DEFAULT_DB):
    db = connect(path)
    try:
        result = dict(db.execute('''SELECT COUNT(*) AS total_images,
            COUNT(DISTINCT subject_id) AS unique_subject_ids,
            COUNT(username) AS images_with_usernames FROM images''').fetchone())
        result['splits'] = dict(db.execute('SELECT dataset_split, COUNT(*) FROM images GROUP BY dataset_split'))
        result['duplicate_hashes'] = db.execute('SELECT COUNT(*) FROM (SELECT sha256_hash FROM images GROUP BY sha256_hash HAVING COUNT(*) > 1)').fetchone()[0]
        row = db.execute("SELECT value FROM settings WHERE key='last_indexed_at'").fetchone()
        result['last_indexed_at'] = row[0] if row else None
        return result
    finally:
        db.close()
