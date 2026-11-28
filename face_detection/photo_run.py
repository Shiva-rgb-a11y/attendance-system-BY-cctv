"""Detect faces in a photograph; no identity inference."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from face_processor import FaceProcessor


def detect_photo(frame, detector):
    """Retry tight portraits at a smaller relative scale, keeping the cutoff."""
    faces = detector.detect(frame)
    if faces:
        return faces
    height, width = frame.shape[:2]
    top, left = max(1, height // 2), max(1, width // 2)
    padded = cv2.copyMakeBorder(frame, top, top, left, left,
                                cv2.BORDER_CONSTANT, value=(127, 127, 127))
    result = []
    for face in detector.detect(padded):
        box = face['bbox'] - np.array([left, top, left, top])
        cx, cy = (box[:2] + box[2:]) / 2
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        face = dict(face)
        face['bbox'] = box
        face['landmarks'] = face['landmarks'] - np.array([left, top])
        result.append(face)
    return result


def run(source, output):
    frame = cv2.imdecode(np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Cannot decode uploaded image')
    faces = detect_photo(frame, FaceProcessor())
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for face in faces:
        box = np.rint(face['bbox']).astype(int)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, frame.shape[1] - 1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, frame.shape[0] - 1)
        cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), (80, 220, 100), 2)
        records.append(dict(bbox=box.tolist(), detection_score=face['confidence']))
    ok, encoded = cv2.imencode('.jpg', frame)
    if not ok:
        raise RuntimeError('Cannot encode detection preview')
    (output / 'detected.jpg').write_bytes(encoded.tobytes())
    (output / 'photo.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Detected {len(records)} face(s)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.output)
