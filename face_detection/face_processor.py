"""SCRFD ONNX decoding, conservative geometric association and original-crop ranking.

Supports the official InsightFace SCRFD 500M nine-output, five-landmark model.
No embeddings, identity matching, restoration, or recognition are performed.
"""
import cv2
import numpy as np
import onnxruntime as ort
import config as C


def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap / max(1., (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-overlap)


class FaceProcessor:
    def __init__(self):
        if not C.FACE_MODEL.is_file():
            raise FileNotFoundError(f'Missing SCRFD weights: {C.FACE_MODEL}. See README model setup.')
        options = ort.SessionOptions()
        options.intra_op_num_threads = C.INFERENCE_THREADS
        providers = ['CPUExecutionProvider']
        if C.DEVICE != 'cpu' and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')
        self.session = ort.InferenceSession(str(C.FACE_MODEL), sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        if len(self.session.get_outputs()) != 9:
            raise ValueError('Expected SCRFD with nine outputs (scores, boxes, five landmarks).')
        self.centers = {}
        for stride in (8, 16, 32):
            size = C.FACE_INPUT_SIZE // stride
            grid = np.stack(np.mgrid[:size, :size][::-1], axis=-1).reshape(-1, 2) * stride
            self.centers[stride] = np.repeat(grid, 2, axis=0)

    def detect(self, crop):
        h, w = crop.shape[:2]
        size = C.FACE_INPUT_SIZE
        scale = min(size / h, size / w)
        nw, nh = max(1, int(w*scale)), max(1, int(h*scale))
        padded = np.zeros((size, size, 3), dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(crop, (nw, nh))
        blob = cv2.dnn.blobFromImage(padded, 1/128., (size, size), (127.5,)*3, swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})
        faces = []
        for k, stride in enumerate((8, 16, 32)):
            scores = outputs[k].reshape(-1)
            indices = np.flatnonzero(scores >= C.FACE_DETECTION_CONFIDENCE)
            centers = self.centers[stride][indices]
            distances = outputs[k+3].reshape(-1, 4)[indices] * stride
            boxes = np.concatenate((centers-distances[:, :2], centers+distances[:, 2:]), axis=1)
            points = outputs[k+6].reshape(-1, 5, 2)[indices] * stride + centers[:, None, :]
            for index, box, landmarks in zip(indices, boxes, points):
                faces.append(dict(bbox=box / scale, landmarks=landmarks / scale, confidence=float(scores[index])))
        kept = []
        for face in sorted(faces, key=lambda f: -f['confidence']):
            if all(iou(face['bbox'], f['bbox']) < C.FACE_NMS_IOU for f in kept):
                kept.append(face)
        return kept

    def associate(self, frame, tracks):
        faces = []
        for track in tracks:
            x1, y1, x2, y2 = track['bbox']
            for face in self.detect(frame[y1:y2, x1:x2]):
                face['bbox'] += np.array([x1, y1, x1, y1])
                face['landmarks'] += np.array([x1, y1])
                face['source_bbox'] = track['bbox']
                faces.append(face)
        unique = []
        for face in sorted(faces, key=lambda f: -f['confidence']):
            if all(iou(face['bbox'], other['bbox']) < C.FACE_NMS_IOU for other in unique):
                unique.append(face)
        for face in unique:
            b = face['bbox']
            cx, cy = (b[:2]+b[2:])/2
            owners = []
            for track in tracks:
                x1, y1, x2, y2 = track['bbox']
                # Head must lie in upper 55% of the person, with face mostly contained.
                area = max(1, (b[2]-b[0])*(b[3]-b[1]))
                intersection = max(0, min(b[2], x2)-max(b[0], x1))*max(0, min(b[3], y2)-max(b[1], y1))
                if x1 <= cx <= x2 and y1 <= cy <= y1+0.55*(y2-y1) and intersection/area >= 0.85:
                    owners.append(track['id'])
            face['owners'] = owners
            face['track_id'] = owners[0] if len(owners) == 1 else ''
            face['status'] = 'associated' if len(owners) == 1 else ('ambiguous' if owners else 'unassigned')
        # Multiple distinct faces fitting one body are not assigned arbitrarily.
        for face in unique:
            owner = face['track_id']
            if owner and sum(owner in f['owners'] and len(f['owners']) == 1 for f in unique) > 1:
                face['status'] = 'ambiguous'
        return unique


def evaluate(frame, face, frame_index, fps):
    b = face['bbox']; h, w = frame.shape[:2]
    x1, y1 = np.floor(b[:2]).astype(int); x2, y2 = np.ceil(b[2:]).astype(int)
    width, height = x2-x1, y2-y1
    left, top, right, bottom = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    row = dict(local_track_id=face['track_id'], frame_index=frame_index, timestamp_seconds=frame_index/fps,
               face_bbox_x1=x1, face_bbox_y1=y1, face_bbox_x2=x2, face_bbox_y2=y2,
               face_detection_confidence=face['confidence'], association_status=face['status'],
               possible_track_ids='|'.join(face['owners']))
    reasons = []
    if face['status'] != 'associated': reasons.append(face['status'])
    if width < C.MIN_FACE_WIDTH or height < C.MIN_FACE_HEIGHT: reasons.append('too_small')
    if right <= left or bottom <= top:
        row.update({name+'_score': 0. for name in C.QUALITY_WEIGHTS})
        row.update(overall_quality_score=0., is_valid=False, rejection_reason='empty_box')
        return row, None
    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    normalized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(normalized, cv2.CV_64F).var())
    brightness = float(gray.mean())
    clipped = float(np.mean((gray < 10) | (gray > 245)))
    landmarks = face['landmarks']
    eye_mid = landmarks[:2].mean(axis=0)
    eye_distance = max(1., float(np.linalg.norm(landmarks[1]-landmarks[0])))
    asymmetry = abs(float(landmarks[2, 0]-eye_mid[0])) / (eye_distance/2)
    roll = abs(float(np.degrees(np.arctan2(*(landmarks[1]-landmarks[0])[::-1]))))
    contained = np.mean((landmarks[:, 0] >= left) & (landmarks[:, 0] < right) &
                        (landmarks[:, 1] >= top) & (landmarks[:, 1] < bottom))
    source = face['source_bbox']
    visible_area = max(0, min(x2, source[2], w)-max(x1, source[0], 0))*max(0, min(y2, source[3], h)-max(y1, source[1], 0))
    visibility = min(1., visible_area/max(1, width*height))*float(contained)
    geometry_ok = eye_mid[1] < landmarks[2, 1] < landmarks[3:, 1].mean() and eye_distance > width*0.15
    if sharpness < C.MIN_SHARPNESS: reasons.append('blur')
    if not C.MIN_BRIGHTNESS <= brightness <= C.MAX_BRIGHTNESS or clipped > C.MAX_CLIPPED_FRACTION: reasons.append('lighting')
    if visibility < C.MIN_FACE_VISIBILITY or not geometry_ok: reasons.append('visibility_or_landmarks')
    if asymmetry > C.MAX_POSE_ASYMMETRY or roll > C.MAX_ROLL_DEGREES: reasons.append('pose')
    components = dict(sharpness=min(1., np.log1p(sharpness)/np.log1p(C.SHARPNESS_REFERENCE)),
                      resolution=min(1., min(width, height)/C.RESOLUTION_REFERENCE),
                      pose=max(0., 1-asymmetry)*max(0., 1-roll/90),
                      lighting=max(0., 1-abs(brightness-128)/128)*(1-clipped), visibility=visibility)
    row.update({key+'_score': float(value*100) for key, value in components.items()})
    row.update(overall_quality_score=float(100*sum(components[k]*v for k,v in C.QUALITY_WEIGHTS.items())/sum(C.QUALITY_WEIGHTS.values())),
               is_valid=not reasons, rejection_reason=';'.join(reasons), laplacian_variance=sharpness,
               brightness=brightness, clipped_fraction=clipped, pose_asymmetry=asymmetry, roll_degrees=roll)
    if reasons: return row, None
    px, py = int(width*C.FACE_CROP_PADDING), int(height*C.FACE_CROP_PADDING)
    crop_box = (max(0,left-px), max(0,top-py), min(w,right+px), min(h,bottom+py))
    a,b,c,d = crop_box
    original = frame[b:d, a:c].copy()
    thumb = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    signature = (thumb[:, 1:] > thumb[:, :-1]).flatten()
    return row, dict(row=row, image=original, signature=signature, crop_box=crop_box)


def distinct(a, b):
    return (abs(a['row']['timestamp_seconds']-b['row']['timestamp_seconds']) >= C.MIN_IMAGE_TIME_GAP
            and np.count_nonzero(a['signature'] != b['signature']) >= C.MIN_HASH_DISTANCE)


def retain(buffer, candidate):
    """Keep bounded, quality-first diverse candidates; discard redundant pixels early."""
    ranked = sorted(buffer+[candidate], key=lambda c: -c['row']['overall_quality_score'])
    selected = []
    for item in ranked:
        if all(distinct(item, other) for other in selected):
            selected.append(item)
        if len(selected) >= C.CANDIDATE_BUFFER_SIZE: break
    return selected
