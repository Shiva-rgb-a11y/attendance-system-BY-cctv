"""Save one highest-quality accepted face per video in outputs/faces/<name>/best.jpg."""
import csv
import json
import re
import shutil
import traceback
from collections import Counter

import config as C
from main import run, sha256


def main():
    source = C.ROOT / 'data'
    extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.wmv', '.mts'}
    videos = sorted((p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in extensions),
                    key=lambda p: [int(s) if s.isdigit() else s.lower()
                                   for s in re.split(r'(\d+)', str(p.relative_to(source)))])
    if not videos:
        raise SystemExit(f'No videos found in {source}')
    destination = C.ROOT / 'outputs'
    destination.mkdir(exist_ok=True)
    report = destination / 'results.json'
    previous = json.loads(report.read_text(encoding='utf-8'))['results'] if report.exists() else []
    results = []
    names = Counter(p.stem.lower() for p in videos)
    C.SAVE_ANNOTATED_VIDEO = False
    C.MAX_BEST_FACES = 1
    for index, video in enumerate(videos, 1):
        relative = video.relative_to(source)
        name = video.stem if names[video.stem.lower()] == 1 else str(relative.with_suffix('')).replace('\\', '__').replace('/', '__') + video.suffix
        folder = destination / 'faces' / name
        cached = next((r for r in previous if r['input'] == str(relative)
                       and r['status'] in ('complete', 'no_clear_face')
                       and r.get('input_sha256') == sha256(video)
                       and (r['status'] == 'no_clear_face' or
                            ((C.ROOT / r['image']).is_file() and
                             sha256(C.ROOT / r['image']) == r.get('saved_file_sha256')))), None)
        print(f'\nBATCH {index}/{len(videos)}: {relative}', flush=True)
        if cached:
            results.append(cached)
            print('Already complete; verified and reused.', flush=True)
        else:
            C.VIDEO_PATH = video
            C.OUTPUT_DIR = destination / '.processing' / name
            C.OUTPUT_VIDEO = C.OUTPUT_DIR / 'annotated_video.mp4'
            C.FACES_DIR = C.OUTPUT_DIR / 'faces'
            try:
                output = run(['--headless'])
                summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
                with (output / 'best_faces.csv').open(newline='', encoding='utf-8') as stream:
                    choices = list(csv.DictReader(stream))
                result = dict(input=str(relative), input_sha256=summary['input_sha256'],
                              frames=summary['total_frames_processed'])
                if choices:
                    best = max(choices, key=lambda row: float(row['overall_quality_score']))
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / 'best.jpg'
                    shutil.copyfile(C.ROOT / best['image_path'], path)
                    result.update(status='complete', image=str(path.relative_to(C.ROOT)),
                                  saved_file_sha256=sha256(path),
                                  source_frame=int(best['source_frame_index']),
                                  timestamp_seconds=float(best['timestamp_seconds']),
                                  quality_score=float(best['overall_quality_score']))
                else:
                    result.update(status='no_clear_face', image=None)
                results.append(result)
            except Exception as exc:
                traceback.print_exc()
                results.append(dict(input=str(relative), status='failed', error=str(exc)))
        report.write_text(json.dumps(dict(total_videos=len(videos), processed=len(results),
                                         results=results), indent=2), encoding='utf-8')
        temporary = (destination / '.processing' / name).resolve()
        if temporary.is_relative_to(destination.resolve()) and temporary.exists():
            shutil.rmtree(temporary)
    temporary_root = destination / '.processing'
    if temporary_root.exists() and not any(temporary_root.iterdir()):
        temporary_root.rmdir()
    failures = sum(r['status'] == 'failed' for r in results)
    saved = sum(r['status'] == 'complete' for r in results)
    print(f'\nBATCH FINISHED: {len(results)-failures}/{len(videos)} processed; {saved} best face pictures saved.', flush=True)
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
