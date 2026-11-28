"""Read-only source audit; writes reproducible inventory under data_audit/."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import statistics
import argparse
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data_audit'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Decode/hash all IMSFD files and inspect all WIDER headers')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    report = {'scope': 'Full file/annotation inventory; video metadata only. ' + ('All IMSFD decoded/hashed and all WIDER headers checked.' if args.full else 'Integrity sample: first 30 sorted IMSFD images per variant/split; first 100 sorted WIDER headers per split. Duplicates reported only within sample.')}
    ims = next((ROOT / 'data').glob('Indonesian*/Indonesian*/IMSFD'))
    groups, identities, hashes = defaultdict(list), defaultdict(set), defaultdict(list)
    rows, bad = [], []
    checked = Counter()
    for p in sorted(ims.rglob('*')):
        if not p.is_file():
            continue
        variant, split, identity = p.relative_to(ims).parts[:3]
        inspect = args.full or checked[variant + '/' + split] < 30
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if inspect else ''
        width = height = None
        try:
            if inspect:
                checked[variant + '/' + split] += 1
                with Image.open(p) as im:
                    im.load()
                    width, height = im.size
        except Exception as exc:
            bad.append({'path': str(p.relative_to(ROOT)), 'error': str(exc)})
        row = dict(source='IMSFD', variant=variant, split=split,
                   subject_key='imsfd:' + identity, path=p.relative_to(ROOT).as_posix(),
                   width=width, height=height, sha256=digest)
        rows.append(row)
        groups[variant + '/' + split].append(row)
        identities[variant + '/' + split].add(identity)
        if digest:
            hashes[digest].append(row)
    with (OUT / 'imsfd_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    dup = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in dup if len({r['split'] for r in v}) > 1]
    report['imsfd'] = dict(images=len(rows), unique_folder_ids=len({r['subject_key'] for r in rows}),
        integrity_checked=sum(checked.values()), unique_byte_hashes_in_checked_files=len(hashes), duplicate_groups=len(dup),
        extra_duplicate_files=sum(len(v)-1 for v in dup),
        cross_train_test_duplicate_groups=len(cross), corrupt=bad,
        groups={k: dict(images=len(v), folder_ids=len(identities[k]),
            images_per_id_min=min(Counter(r['subject_key'] for r in v).values()),
            images_per_id_max=max(Counter(r['subject_key'] for r in v).values()),
            common_checked_sizes=Counter(f"{r['width']}x{r['height']}" for r in v if r['width']).most_common(5))
            for k, v in groups.items()},
        shared_ids_between_variants={a+'-'+b: len(set().union(*(v for k,v in identities.items() if k.startswith(a+'/'))) & set().union(*(v for k,v in identities.items() if k.startswith(b+'/')))) for a,b in [('A1','A2'),('A1','B1'),('A2','B1')]})
    (OUT / 'imsfd_duplicate_groups.json').write_text(json.dumps(dup, indent=2), encoding='utf-8')
    print('IMSFD audit complete', flush=True)
    report['wider'] = {}
    labels = ROOT / 'data/wider_face_split/wider_face_split'
    for split in ['train', 'val', 'test']:
        base = ROOT / f'data/WIDER_{split}/WIDER_{split}/images'
        files = {p.relative_to(base).as_posix(): p for p in base.rglob('*.jpg')}
        sizes, errors = {}, []
        for name, p in sorted(files.items())[:None if args.full else 100]:
            try:
                with Image.open(p) as im:
                    sizes[name] = im.size
            except Exception as exc:
                errors.append({'path': name, 'error': str(exc)})
        counts = Counter()
        names = []
        if split != 'test':
            lines = (labels / f'wider_face_{split}_bbx_gt.txt').read_text().splitlines()
            i = 0
            while i < len(lines):
                name = lines[i].strip()
                n = int(lines[i+1]); i += 2
                names.append(name)
                counts['declared_boxes'] += n
                # WIDER zero-face records may include one placeholder row.
                if n == 0:
                    counts['zero_face_images'] += 1
                    if i < len(lines) and not lines[i].endswith('.jpg'):
                        i += 1
                for _ in range(n):
                    values = list(map(int, lines[i].split())); i += 1
                    x,y,w,h,blur,expression,illumination,invalid,occlusion,pose = values
                    counts['invalid_flag'] += invalid == 1
                    counts['nonpositive_box'] += w <= 0 or h <= 0
                    counts['small_under_16px'] += min(w,h) < 16
                    counts['heavy_blur'] += blur == 2
                    counts['heavy_occlusion'] += occlusion == 2
                    if name in sizes:
                        iw,ih = sizes[name]
                        counts['out_of_bounds'] += x < 0 or y < 0 or x+w > iw or y+h > ih
                    counts['valid_flag_positive_size'] += invalid == 0 and w > 0 and h > 0
        else:
            names = (labels / 'wider_face_test_filelist.txt').read_text().splitlines()
        report['wider'][split] = dict(images=len(files), listed_images=len(names),
            missing_images=sorted(set(names)-set(files)), unlisted_images=sorted(set(files)-set(names)),
            headers_checked=len(sizes)+len(errors), header_errors=errors, **counts)
        print('WIDER', split, 'complete', flush=True)
    report['videos'] = []
    for p in [ROOT/'cam_video/cam1.mp4',ROOT/'cam_video/cam4.mp4', *sorted((ROOT/'videos').glob('getty*.mp4'))]:
        c = cv2.VideoCapture(str(p))
        fps = c.get(cv2.CAP_PROP_FPS)
        frames = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        report['videos'].append(dict(path=p.relative_to(ROOT).as_posix(), opened=c.isOpened(),
            width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps, frames=frames, duration_seconds=frames/fps if fps else None))
        c.release()
    (OUT/'inventory.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
