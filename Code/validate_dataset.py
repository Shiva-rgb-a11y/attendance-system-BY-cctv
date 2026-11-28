"""Verify prepared files and split invariants before marking the dataset ready."""
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1] / 'unified_dataset'


def read(name):
    with (ROOT/'manifests'/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify(row):
    path = ROOT / row['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], path
    count = 0
    if row['label_path']:
        for line in (ROOT/row['label_path']).read_text().splitlines():
            cls, cx, cy, width, height = map(float, line.split())
            assert cls == 0 and 0 <= cx <= 1 and 0 <= cy <= 1
            assert 0 < width <= 1 and 0 < height <= 1
            assert cx-width/2 >= -1e-8 and cx+width/2 <= 1+1e-8
            assert cy-height/2 >= -1e-8 and cy+height/2 <= 1+1e-8
            count += 1
    return count


def main():
    summary_path = ROOT/'summary.json'
    if not summary_path.exists():
        summary_path = ROOT/'build_summary.json'
    summary = json.loads(summary_path.read_text())
    previous = json.loads((ROOT/'validation.json').read_text()) if (ROOT/'validation.json').exists() else {}
    rows = read('recognition.csv') + read('detection.csv')
    assert len(rows) == summary['retained_images']
    assert len({r['path'] for r in rows}) == len(rows)
    assert len({r['sha256'] for r in rows}) == len(rows), 'Exact duplicate retained'
    identity_splits = defaultdict(set)
    roles = defaultdict(Counter)
    for r in rows:
        if r['subject_id']:
            identity_splits[r['subject_id']].add(r['split'])
            roles[r['subject_id']][r['role']] += 1
    assert all(len(v)==1 for v in identity_splits.values()), 'Identity leakage'
    missing_gallery_probe = [identity for identity, splits in identity_splits.items()
        if splits != {'train'} and not (roles[identity]['gallery'] and roles[identity]['probe'])]
    assert not missing_gallery_probe, missing_gallery_probe
    boxes = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n,count in enumerate(pool.map(verify, rows),1):
            boxes += count
            if n % 5000 == 0:
                print(f'Verified {n}/{len(rows)} copied image hashes and labels', flush=True)
    videos = read('videos.csv')
    # Large copies are also byte-verified; streaming avoids reading 8 GB into RAM.
    def digest(p):
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024), b''):
                h.update(chunk)
        return h.hexdigest()
    video_hashes = {}
    for row in videos:
        print('Verifying video:',row['path'],flush=True)
        source = ROOT.parent/row['source_path']
        a = digest(source) if source.exists() else previous.get('video_sha256', {}).get(row['path'])
        assert a, f"No original or recorded checksum for {row['path']}"
        b = digest(ROOT/row['path'])
        assert a == b
        video_hashes[row['path']] = b
    assert summary['source_images'] == len(rows) + sum(summary['excluded_by_reason'].values())
    result = dict(passed=True, image_hashes_verified=len(rows), normalized_boxes_verified=boxes,
        exact_duplicate_images=0, identities_spanning_splits=0,
        held_out_identities_missing_gallery_or_probe=missing_gallery_probe,
        video_sha256=video_hashes)
    (ROOT/'validation.json').write_text(json.dumps(result,indent=2))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    (ROOT/'BUILD_IN_PROGRESS').unlink(missing_ok=True)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
