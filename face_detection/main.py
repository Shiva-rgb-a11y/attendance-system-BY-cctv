"""Run: python main.py [--preview] [--headless]. Outputs never replace an earlier run."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime

try:
    import cv2
    import numpy as np
    import config as C
    from detector_tracker import DetectorTracker
    from face_processor import FaceProcessor, evaluate, retain
except ImportError as exc:
    raise SystemExit(f'Missing dependency: {exc}. Activate .venv and run python -m pip install -r requirements.txt')

TRACK_FIELDS = ['frame_index','timestamp_seconds','local_track_id','person_bbox_x1','person_bbox_y1',
                'person_bbox_x2','person_bbox_y2','detection_confidence','face_detected','face_association_status']
FACE_FIELDS = ['local_track_id','frame_index','timestamp_seconds','face_bbox_x1','face_bbox_y1','face_bbox_x2',
               'face_bbox_y2','face_detection_confidence','sharpness_score','resolution_score','pose_score',
               'lighting_score','visibility_score','overall_quality_score','is_valid','rejection_reason',
               'association_status','possible_track_ids','laplacian_variance','brightness','clipped_fraction',
               'pose_asymmetry','roll_degrees']
BEST_FIELDS = ['local_track_id','image_filename','image_path','source_frame_index','timestamp_seconds',
               'face_width','face_height','overall_quality_score','quality_rank',
               'crop_x1','crop_y1','crop_x2','crop_y2','source_crop_sha256','saved_file_sha256']


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def label(frame, text, x, y, color):
    height, width = frame.shape[:2]
    scale = 0.42
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(int(x), width-tw-2)); y = max(th+2, min(int(y), height-baseline-2))
    cv2.rectangle(frame, (x,y-th-2), (min(width-1,x+tw+1),y+baseline), (25,25,25), -1)
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def validate_video(path, expected, width, height, fps):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f'Output video cannot be reopened: {path}')
    count = 0
    output_fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, image = cap.read()
            if not ok: break
            if image.shape[:2] != (height, width): raise RuntimeError('Output video dimensions changed.')
            count += 1
    finally: cap.release()
    if count != expected or abs(output_fps-fps) > 0.02:
        raise RuntimeError(f'Output validation failed: {count}/{expected} frames, FPS {output_fps}/{fps}')
    return dict(readable=True, decoded_frames=count, fps=output_fps, resolution=[width,height])


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--preview', action='store_true')
    display.add_argument('--headless', action='store_true')
    parser.add_argument('--input', type=Path, help='Video to process instead of configured input')
    parser.add_argument('--output', type=Path, help='Dedicated output directory for this run')
    args = parser.parse_args(argv)
    if args.input:
        C.VIDEO_PATH = args.input.resolve()
    if args.output:
        C.OUTPUT_DIR = args.output.resolve()
        C.OUTPUT_VIDEO = C.OUTPUT_DIR / 'annotated_video.mp4'
        C.FACES_DIR = C.OUTPUT_DIR / 'faces'
    preview = (C.SHOW_PREVIEW or args.preview) and not args.headless
    if not C.VIDEO_PATH.is_file(): raise FileNotFoundError(f'Input video not found: {C.VIDEO_PATH}')
    if C.IMAGE_FORMAT not in C.SUPPORTED_IMAGE_FORMATS: raise ValueError('Unsupported image format.')
    if C.FACE_SAMPLE_INTERVAL < 1 or C.MAX_BEST_FACES < 1 or C.CANDIDATE_BUFFER_SIZE < C.MAX_BEST_FACES:
        raise ValueError('Invalid sampling or candidate buffer settings.')
    started = time.perf_counter()
    original_hash = sha256(C.VIDEO_PATH)
    cap = cv2.VideoCapture(str(C.VIDEO_PATH))
    if not cap.isOpened(): raise RuntimeError('Cannot open input video. Check its codec and OpenCV installation.')
    warnings = [
        'Local IDs are tracker trajectories, not unique physical identities; ID switches and missed detections remain possible.',
        'Five-point pose/visibility checks are heuristics; masks, hands and occlusion cannot be reliably classified.',
        'Quality weights and thresholds are engineering defaults, not calibrated recognition confidence.',
        'SCRFD pretrained weights are non-commercial research only; YOLO is subject to Ultralytics license terms.',
        'VideoWriter output is video-only: original audio is not copied.',
        f'Local face images should be deleted after {C.RETENTION_DAYS} days; deletion is manual.']
    writer = None
    try:
        width, height = int(cap.get(3)), int(cap.get(4))
        fps = float(cap.get(5)); expected = int(cap.get(7))
        if not np.isfinite(fps) or fps <= 0:
            fps = C.FALLBACK_FPS
            warnings.append(f'Invalid source FPS; using {fps}.')
        if width <= 0 or height <= 0: raise RuntimeError('Invalid source dimensions.')
        tracker = DetectorTracker(fps)
        face_processor = FaceProcessor()
        output = C.OUTPUT_DIR
        if output.exists() and any(output.iterdir()):
            output = output / ('run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        output.mkdir(parents=True, exist_ok=True)
        faces_dir = output / C.FACES_DIR.relative_to(C.OUTPUT_DIR)
        video_path = output / C.OUTPUT_VIDEO.relative_to(C.OUTPUT_DIR)
        faces_dir.mkdir(parents=True, exist_ok=True)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        # Include the workspace owner when execution uses a sandbox account.
        if os.name == 'nt':
            account = subprocess.check_output(['whoami'], text=True).strip()
            quoted_root = str(C.ROOT).replace("'", "''")
            owner = subprocess.check_output(
                ['powershell', '-NoProfile', '-Command',
                 f"(Get-Acl -LiteralPath '{quoted_root}').Owner"], text=True).strip()
            if not owner:
                raise PermissionError('Cannot determine workspace owner for output access.')
            grants = [f'{name}:(OI)(CI)F' for name in sorted({account, owner})]
            result = subprocess.run(['icacls', str(output), '/inheritance:r', '/grant:r', *grants], capture_output=True, text=True)
            if result.returncode: raise PermissionError(f'Cannot restrict output access: {result.stderr}')
        else: output.chmod(0o700)
        if C.SAVE_ANNOTATED_VIDEO:
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*C.VIDEO_CODEC), fps, (width,height))
            if not writer.isOpened(): raise RuntimeError('Cannot create output video; check codec and folder permissions.')
        count = candidates = rejected = saved = folders = valid_tracks = 0
        states = {}
        unique_tracks = set()
        finalized_counts = dict(with_valid_face=0, without_valid_face=0)
        with ExitStack() as stack:
            def csv_writer(name, fields):
                handle = stack.enter_context(open(output/name, 'w', newline='', encoding='utf-8'))
                result = csv.DictWriter(handle, fieldnames=fields)
                result.writeheader()
                return result
            track_csv = csv_writer('tracks.csv', TRACK_FIELDS)
            face_csv = csv_writer('face_candidates.csv', FACE_FIELDS)
            best_csv = csv_writer('best_faces.csv', BEST_FIELDS)

            def finalize(track_id):
                nonlocal saved, folders, valid_tracks
                state = states.pop(track_id)
                has_valid = state['valid'] > 0
                finalized_counts['with_valid_face' if has_valid else 'without_valid_face'] += 1
                choices = state['buffer'][:C.MAX_BEST_FACES] if state['observations'] >= C.MIN_TRACK_OBSERVATIONS else []
                if choices: valid_tracks += 1
                if not choices or not C.SAVE_FACE_IMAGES: return
                folder = faces_dir/track_id
                folder.mkdir(exist_ok=False)
                folders += 1
                for rank, item in enumerate(choices, 1):
                    filename = f'best_{rank:02d}{C.IMAGE_FORMAT}'
                    path = folder/filename
                    parameters = [cv2.IMWRITE_JPEG_QUALITY,C.JPEG_QUALITY] if C.IMAGE_FORMAT == '.jpg' else []
                    success, encoded = cv2.imencode(C.IMAGE_FORMAT, item['image'], parameters)
                    if not success: raise RuntimeError(f'Cannot encode {path}')
                    path.write_bytes(encoded.tobytes())  # Unicode-safe Windows paths
                    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None or decoded.shape != item['image'].shape: raise RuntimeError(f'Invalid saved image: {path}')
                    row = item['row']; box = item['crop_box']
                    stored_path = str(path.relative_to(C.ROOT)) if path.is_relative_to(C.ROOT) else str(path)
                    best_csv.writerow(dict(local_track_id=track_id,image_filename=filename,image_path=stored_path,
                                           source_frame_index=row['frame_index'],timestamp_seconds=row['timestamp_seconds'],
                                           face_width=row['face_bbox_x2']-row['face_bbox_x1'],face_height=row['face_bbox_y2']-row['face_bbox_y1'],
                                           overall_quality_score=row['overall_quality_score'],quality_rank=rank,
                                           **dict(zip(['crop_x1','crop_y1','crop_x2','crop_y2'],box)),
                                           source_crop_sha256=hashlib.sha256(item['image'].tobytes()).hexdigest(),saved_file_sha256=sha256(path)))
                    saved += 1

            print(f'Processing {expected} frames, {width}x{height}, {fps:.3f} FPS on {tracker.device}', flush=True)
            while True:
                ok, frame = cap.read()
                if not ok: break
                frame_index = count
                tracks = tracker.update(frame)
                for track in tracks:
                    tid = track['id']; unique_tracks.add(tid)
                    state = states.setdefault(tid,dict(last=frame_index,observations=0,valid=0,buffer=[]))
                    state['last'] = frame_index; state['observations'] += 1
                sampled = frame_index % C.FACE_SAMPLE_INTERVAL == 0
                observations = face_processor.associate(frame,tracks) if sampled else []
                by_track = {}
                for face in observations:
                    row, candidate = evaluate(frame,face,frame_index,fps)
                    face_csv.writerow(row); candidates += 1; rejected += int(not row['is_valid'])
                    face['quality'] = row['overall_quality_score']; face['valid'] = row['is_valid']
                    for owner in face['owners']: by_track.setdefault(owner,[]).append(face)
                    if candidate:
                        state = states[face['track_id']]
                        state['valid'] += 1; state['buffer'] = retain(state['buffer'],candidate)
                annotated = frame.copy()
                for track in tracks:
                    tid = track['id']; box = track['bbox']
                    linked = by_track.get(tid,[])
                    associated = [f for f in linked if f['status'] == 'associated']
                    status = 'not_sampled' if not sampled else ('ambiguous' if any(f['status']=='ambiguous' for f in linked) else ('associated' if associated else 'not_detected'))
                    track_csv.writerow(dict(frame_index=frame_index,timestamp_seconds=frame_index/fps,local_track_id=tid,
                                             **dict(zip(TRACK_FIELDS[3:7],box)),detection_confidence=track['confidence'],
                                             face_detected=bool(associated),face_association_status=status))
                    color = tuple(int(v) for v in np.random.default_rng(int(tid[1:])).integers(90,256,3))
                    x1,y1,x2,y2 = box
                    cv2.rectangle(annotated,(x1,y1),(min(width-1,x2),min(height-1,y2)),color,2)
                    label(annotated,f'PERSON {tid}',x1,y1-6,color)
                    face_text = 'FACE: NOT SAMPLED' if not sampled else ('FACE: AMBIGUOUS' if status=='ambiguous' else ('FACE DETECTED' if associated else 'FACE: NOT AVAILABLE'))
                    label(annotated,face_text,x1,y1+16,color)
                    for face in associated:
                        b = np.rint(face['bbox']).astype(int)
                        b[[0,2]] = np.clip(b[[0,2]],0,width-1); b[[1,3]] = np.clip(b[[1,3]],0,height-1)
                        fc = (60,230,60) if face['valid'] else (0,160,255)
                        cv2.rectangle(annotated,tuple(b[:2]),tuple(b[2:]),fc,1)
                        label(annotated,f"QUALITY: {face['quality']:.0f} {'OK' if face['valid'] else 'REJECTED'}",b[0],b[3]+15,fc)
                if writer: writer.write(annotated)
                if preview:
                    try:
                        scale = min(1., C.PREVIEW_WIDTH/width)
                        cv2.imshow('Person tracking (Q hides preview; processing continues)',cv2.resize(annotated,None,fx=scale,fy=scale))
                        if cv2.waitKey(1)&0xff in (ord('q'),27):
                            preview = False; cv2.destroyAllWindows()
                    except cv2.error:
                        warnings.append('Preview unavailable; continued headlessly.'); preview=False
                for tid in list(states):
                    # Strictly longer than ByteTrack's lost-track retention, including removal frame.
                    if frame_index-states[tid]['last'] > tracker.max_lost_frames+2: finalize(tid)
                count += 1
                if count % 30 == 0: print(f'{count}/{expected} frames; {len(unique_tracks)} tracks; {candidates} face observations',flush=True)
            for tid in list(states): finalize(tid)
        cap.release()
        if writer: writer.release(); writer=None
        if count == 0 or (expected > 0 and count != expected):
            raise RuntimeError(f'Incomplete input decode: read {count}/{expected} frames. Outputs are partial.')
        verification = validate_video(video_path,count,width,height,fps) if C.SAVE_ANNOTATED_VIDEO else None
        if sha256(C.VIDEO_PATH) != original_hash: raise RuntimeError('Input video hash changed!')
        summary = dict(status='complete',input_filename=C.VIDEO_PATH.name,input_sha256=original_hash,
                       original_resolution=[width,height],fps=fps,duration_seconds=count/fps,total_frames_processed=count,
                       total_person_detections=tracker.total_detections,unique_local_ids=len(unique_tracks),
                       unique_physical_people=None,tracks_with_valid_face=finalized_counts['with_valid_face'],
                       tracks_without_valid_face=finalized_counts['without_valid_face'],tracks_eligible_for_selection=valid_tracks,
                       total_face_candidates=candidates,total_candidates_rejected=rejected,total_face_photographs_saved=saved,
                       output_folders_created=folders,output_video_path=str(video_path) if C.SAVE_ANNOTATED_VIDEO else None,
                       faces_path=str(faces_dir),processing_seconds=time.perf_counter()-started,
                       models=dict(person=str(C.PERSON_MODEL),person_sha256=sha256(C.PERSON_MODEL),
                                   face=str(C.FACE_MODEL),face_sha256=sha256(C.FACE_MODEL),tracker='ByteTrack',
                                   device=tracker.device,face_providers=face_processor.session.get_providers()),
                       versions={p:importlib.metadata.version(p) for p in ['ultralytics','torch','onnxruntime','numpy','opencv-python','lap']},
                       configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(C).items() if k.isupper()},
                       video_validation=verification,original_unchanged=True,warnings=warnings)
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f'COMPLETE: {count} frames; {len(unique_tracks)} local tracks; {valid_tracks} tracks with selectable faces; {saved} saved images.')
        print(f'Video: {video_path}\nFaces: {faces_dir}\nReports: {output}\nTime: {summary["processing_seconds"]:.1f} seconds')
        print('Limitations:\n- '+'\n- '.join(warnings))
        return output
    finally:
        cap.release()
        if writer: writer.release()
        try: cv2.destroyAllWindows()
        except cv2.error: pass


if __name__ == '__main__':
    try: run()
    except (Exception, KeyboardInterrupt) as exc:
        print(f'FAILED: {exc}\nAny outputs from this run may be partial; no success is claimed.',file=sys.stderr)
        sys.exit(1)
