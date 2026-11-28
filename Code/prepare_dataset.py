"""Build an independent, deduplicated dataset; source files are never modified."""
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import random
import shutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'unified_dataset'
SEED = 20261120


def dump_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def inspect(row):
    p = ROOT / row['source_path']
    result = dict(row)
    try:
        result['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            im.load()
            result['width'], result['height'] = im.size
        result['error'] = ''
    except Exception as exc:
        result['error'] = str(exc)
    return result


def copy_checked(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if source.stat().st_size != target.stat().st_size:
        raise RuntimeError(f'Copy size mismatch: {target}')


def main():
    if (OUT / 'summary.json').exists():
        raise SystemExit('Completed dataset already exists; refusing to overwrite.')
    OUT.mkdir(exist_ok=True)
    (OUT / 'BUILD_IN_PROGRESS').write_text('Do not train until summary.json and validation.json exist.\n')
    rows = []
    ims = next((ROOT / 'data').glob('Indonesian*/Indonesian*/IMSFD'))
    for p in sorted(ims.rglob('*')):
        if p.is_file():
            variant, original_split, identity = p.relative_to(ims).parts[:3]
            rows.append(dict(task='recognition', source='IMSFD', variant=variant,
                original_split=original_split, subject_id='imsfd_' + identity,
                source_path=p.relative_to(ROOT).as_posix()))
    for split in ['train', 'val', 'test']:
        base = ROOT / f'data/WIDER_{split}/WIDER_{split}/images'
        for p in sorted(base.rglob('*.jpg')):
            rows.append(dict(task='detection', source='WIDER', variant='',
                original_split=split, subject_id='', source_path=p.relative_to(ROOT).as_posix(),
                wider_name=p.relative_to(base).as_posix()))
    # Append-only inspection cache makes interrupted builds resumable.
    cache_path = OUT / 'inspection_cache.jsonl'
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding='utf-8').splitlines():
            try:
                item = json.loads(line)
                cache[item['source_path']] = item
            except json.JSONDecodeError:
                pass
    missing = [r for r in rows if r['source_path'] not in cache]
    print(f'Inspecting {len(missing)} images with 8 workers', flush=True)
    with cache_path.open('a', encoding='utf-8') as log, ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(inspect, r) for r in missing]
        for n, future in enumerate(as_completed(futures), 1):
            item = future.result()
            cache[item['source_path']] = item
            log.write(json.dumps(item) + '\n')
            if n % 1000 == 0:
                log.flush()
                print(f'Inspected {n}/{len(missing)}', flush=True)
    rows = [cache[r['source_path']] for r in rows]
    ids = sorted({r['subject_id'] for r in rows if r['task'] == 'recognition'})
    random.Random(SEED).shuffle(ids)
    split_map = {identity: ('train' if i < 48 else 'val' if i < 58 else 'test')
                 for i, identity in enumerate(ids)}
    excluded, accepted = [], []
    grouped = defaultdict(list)
    for row in rows:
        if row['error']:
            excluded.append(dict(row, reason='image_decode_error', duplicate_of=''))
        else:
            grouped[row['sha256']].append(row)
    # A shared image in two identity classes is ambiguous, so quarantine all copies.
    # Validation gets priority for WIDER duplicates to avoid leaking into training.
    priority = {'val': 0, 'train': 1, 'test': 2, 'training': 0, 'testing': 1}
    for digest, group in sorted(grouped.items()):
        subjects = {r['subject_id'] for r in group if r['subject_id']}
        if len(subjects) > 1 or len({r['task'] for r in group}) > 1:
            for row in group:
                excluded.append(dict(row, reason='conflicting_identity_or_task', duplicate_of=''))
            continue
        group.sort(key=lambda r: (priority[r['original_split']], r['source_path']))
        winner = group[0]
        accepted.append(winner)
        for row in group[1:]:
            excluded.append(dict(row, reason='exact_duplicate', duplicate_of=winner['source_path']))
    ann = {}
    for split in ['train', 'val']:
        lines = (ROOT / f'data/wider_face_split/wider_face_split/wider_face_{split}_bbx_gt.txt').read_text().splitlines()
        i = 0
        while i < len(lines):
            name, count = lines[i].strip(), int(lines[i+1]); i += 2
            boxes = [list(map(int, lines[i+j].split())) for j in range(count)]
            i += count
            if count == 0 and i < len(lines) and not lines[i].endswith('.jpg'):
                i += 1
            ann[split, name] = boxes
    manifests = defaultdict(list)
    box_stats = Counter()
    jobs = []
    for row in accepted:
        src = ROOT / row['source_path']
        if row['task'] == 'recognition':
            split = split_map[row['subject_id']]
            rel = Path('recognition') / split / row['subject_id'] / (row['sha256'] + src.suffix.lower())
            label_path = ''
            role = 'train' if split == 'train' else ('gallery' if row['original_split'] == 'training' else 'probe')
        else:
            split = row['original_split']
            role = 'unlabelled' if split == 'test' else split
            split_dir = 'test_unlabelled' if split == 'test' else split
            rel = Path('detection/images') / split_dir / (row['sha256'] + '.jpg')
            label_path = ''
            if split != 'test':
                converted = []
                for box in ann[split, row['wider_name']]:
                    x,y,w,h = box[:4]
                    if box[7] or w <= 0 or h <= 0:
                        box_stats['invalid_or_nonpositive_removed'] += 1
                        continue
                    iw,ih = row['width'],row['height']
                    x1,y1,x2,y2 = max(0,x),max(0,y),min(iw,x+w),min(ih,y+h)
                    if x2 <= x1 or y2 <= y1:
                        box_stats['outside_image_removed'] += 1
                        continue
                    box_stats['clipped'] += (x1,y1,x2,y2) != (x,y,x+w,y+h)
                    converted.append(f'0 {(x1+x2)/2/iw:.10f} {(y1+y2)/2/ih:.10f} {(x2-x1)/iw:.10f} {(y2-y1)/ih:.10f}')
                label = Path('detection/labels') / split / (row['sha256'] + '.txt')
                (OUT/label).parent.mkdir(parents=True, exist_ok=True)
                (OUT/label).write_text('\n'.join(converted) + ('\n' if converted else ''))
                label_path = label.as_posix()
                box_stats['retained_' + split] += len(converted)
        record = dict(row, split=split, role=role, path=rel.as_posix(), label_path=label_path)
        manifests[row['task']].append(record)
        jobs.append((src, OUT/rel))
    print(f'Copying {len(jobs)} accepted images', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(copy_checked, a, b) for a,b in jobs]
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            if n % 5000 == 0:
                print(f'Copied {n}/{len(jobs)}', flush=True)
    fields = ['task','source','variant','original_split','split','role','subject_id','source_path','path','label_path','width','height','sha256']
    for task, records in manifests.items():
        dump_csv(OUT/'manifests'/f'{task}.csv', records, fields)
    dump_csv(OUT/'manifests/excluded.csv', excluded,
        ['task','source_path','subject_id','sha256','reason','duplicate_of','error'])
    dump_csv(OUT/'manifests/identity_splits.csv',
        [dict(subject_id=k, split=v) for k,v in sorted(split_map.items())], ['subject_id','split'])
    video_rows = []
    for src in [ROOT/'cam_video/cam1.mp4', ROOT/'cam_video/cam4.mp4', *sorted((ROOT/'videos').glob('getty*.mp4'))]:
        session = 'multicam_session_001' if src.parent.name == 'cam_video' else src.stem
        rel = Path('tracking/unlabelled') / session / src.name
        print('Copying video:', src.name, flush=True)
        copy_checked(src, OUT/rel)
        video_rows.append(dict(path=rel.as_posix(), source_path=src.relative_to(ROOT).as_posix(),
            session_id=session, split='unlabelled', ground_truth='unavailable', clock_offset_seconds=''))
    dump_csv(OUT/'manifests/videos.csv',video_rows,
        ['path','source_path','session_id','split','ground_truth','clock_offset_seconds'])
    # Preserve supplementary originals and annotation metadata, separate from splits.
    for p in sorted((ROOT/'videos').glob('*.jpg')):
        copy_checked(p,OUT/'supplementary/unlabelled_stills'/p.name)
    for p in (ROOT/'data/wider_face_split/wider_face_split').iterdir():
        if p.is_file():
            copy_checked(p, OUT/'metadata/wider_original'/p.name)
    (OUT/'detection/data.yaml').write_text('path: '+json.dumps((OUT/'detection').as_posix())+'\ntrain: images/train\nval: images/val\nnames:\n  0: face\n')
    summary = dict(seed=SEED, source_images=len(rows), retained_images=len(accepted),
        excluded_by_reason=dict(Counter(r['reason'] for r in excluded)),
        images_by_task_split={task:dict(Counter(r['split'] for r in records)) for task,records in manifests.items()},
        recognition_identities_by_split={s:len({r['subject_id'] for r in manifests['recognition'] if r['split']==s}) for s in ['train','val','test']},
        detection_boxes=dict(box_stats), video_files=len(video_rows),
        limitations=['No session metadata for IMSFD: gallery/probe independence beyond exact bytes is not established.',
            'No perceptual deduplication; near duplicates may remain within an identity split.',
            'Tracking recordings remain unlabelled and are not train/validation/test benchmarks.',
            'WIDER test images have no local detection labels.'])
    (OUT/'build_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2), flush=True)


if __name__ == '__main__':
    main()
