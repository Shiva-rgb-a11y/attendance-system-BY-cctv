"""Scan recognition files without altering them; atomically update SQLite."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

from database import ROOT, DEFAULT_DB, connect, statistics
from matcher import fingerprint, validate_image, ensure_history


def build_index(dataset=ROOT / 'unified_dataset', db_path=DEFAULT_DB, force=False, progress=None):
    dataset = Path(dataset).resolve()
    base = dataset / 'recognition'
    if not base.is_dir():
        raise ValueError(f'Recognition directory is missing: {base}')
    with (dataset / 'manifests/recognition.csv').open(encoding='utf-8-sig', newline='') as f:
        records = {}
        for row in csv.DictReader(f):
            key = row['path'].replace('\\', '/')
            if key in records and records[key] != row:
                raise ValueError(f'Conflicting metadata for {key}')
            records[key] = row
    with (dataset / 'manifests/identity_splits.csv').open(encoding='utf-8-sig', newline='') as f:
        identities = {r['subject_id']: r['split'] for r in csv.DictReader(f)}
    usernames = {}
    mapping = dataset / 'metadata/usernames.csv'
    if mapping.exists():
        with mapping.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                subject, username = row['subject_id'].strip(), row['username'].strip()
                if subject in usernames and usernames[subject] != username:
                    raise ValueError(f'Conflicting username mapping: {subject}')
                usernames[subject] = username
    files = sorted(p for p in base.rglob('*') if p.is_file())
    report = dict(scanned=len(files), hashed=0, unchanged=0, errors=[], missing_manifest_files=0)
    actual = {p.relative_to(dataset).as_posix() for p in files}
    report['missing_manifest_files'] = len(set(records) - actual)
    now = datetime.now(timezone.utc).isoformat()
    db = connect(db_path)
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TEMP TABLE seen (image_path TEXT PRIMARY KEY)')
            for i, path in enumerate(files, 1):
                absolute = str(path.resolve())
                try:
                    if not path.resolve().is_relative_to(base.resolve()):
                        raise ValueError('File resolves outside recognition directory')
                    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                        raise ValueError('Unsupported extension')
                    rel = path.relative_to(dataset).as_posix()
                    parts = path.relative_to(base).parts
                    row = records.get(rel)
                    # Directory metadata is accepted only for a registered subject/split pair.
                    subject = row['subject_id'] if row else (parts[1] if len(parts) >= 3 else None)
                    split = row['split'] if row else parts[0]
                    if not subject or identities.get(subject) != split or parts[:2] != (split, subject):
                        raise ValueError('Missing or inconsistent subject/split metadata')
                    stat = path.stat()
                    old = db.execute('SELECT * FROM images WHERE image_path=?', (absolute,)).fetchone()
                    username = usernames.get(subject) or None
                    unchanged = old and not force and (old['file_size'], old['mtime_ns'], old['ctime_ns']) == (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    if unchanged:
                        db.execute('UPDATE images SET subject_id=?, username=?, dataset_split=? WHERE image_path=?', (subject, username, split, absolute))
                        report['unchanged'] += 1
                    else:
                        with path.open('rb') as f:
                            width, height = validate_image(f)
                            digest = fingerprint(f)
                        after = path.stat()
                        if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                            raise ValueError('File changed during indexing; retry update')
                        db.execute('''INSERT INTO images (sha256_hash,image_path,filename,subject_id,username,dataset_split,width,height,file_size,indexed_at,extension,mtime_ns,ctime_ns)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(image_path) DO UPDATE SET
                            sha256_hash=excluded.sha256_hash, filename=excluded.filename, subject_id=excluded.subject_id,
                            username=excluded.username,dataset_split=excluded.dataset_split,width=excluded.width,
                            height=excluded.height,file_size=excluded.file_size,indexed_at=excluded.indexed_at,
                            extension=excluded.extension,mtime_ns=excluded.mtime_ns,ctime_ns=excluded.ctime_ns''',
                            (digest,absolute,path.name,subject,username,split,width,height,stat.st_size,now,path.suffix.lower(),stat.st_mtime_ns,stat.st_ctime_ns))
                        report['hashed'] += 1
                    db.execute('INSERT INTO seen VALUES (?)', (absolute,))
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                    report['errors'].append({'path': str(path), 'error': str(exc)})
                if progress and (i % 100 == 0 or i == len(files)):
                    progress(i, len(files))
            report['removed'] = db.execute('DELETE FROM images WHERE image_path NOT IN (SELECT image_path FROM seen)').rowcount
            db.execute("INSERT OR REPLACE INTO settings VALUES ('last_indexed_at', ?)", (now,))
    finally:
        db.close()
    report['statistics'] = statistics(db_path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Validate and rehash every file')
    args = parser.parse_args()
    report = build_index(force=args.force, progress=lambda n, total: print(f'Indexed {n}/{total}', flush=True) if n % 1000 == 0 or n == total else None)
    ensure_history()
    output = ROOT / 'outputs/index_report.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
