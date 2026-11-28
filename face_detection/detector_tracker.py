"""YOLO person detections and one persistent, camera-local ByteTrack instance."""
from types import SimpleNamespace
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
import config as C


class DetectorTracker:
    def __init__(self, fps):
        if not C.PERSON_MODEL.is_file():
            raise FileNotFoundError(f'Missing YOLO weights: {C.PERSON_MODEL}. See README model setup.')
        torch.set_num_threads(C.INFERENCE_THREADS)
        self.device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if C.DEVICE == 'auto' else C.DEVICE
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            print('CUDA unavailable; falling back to CPU.')
            self.device = 'cpu'
        self.model = YOLO(str(C.PERSON_MODEL))
        args = YAML.load(check_yaml(C.TRACKER_CONFIG))
        args.update(track_high_thresh=C.PERSON_CONFIDENCE, new_track_thresh=C.PERSON_CONFIDENCE,
                    track_low_thresh=C.TRACK_LOW_THRESHOLD, track_buffer=C.TRACK_BUFFER)
        self.tracker = BYTETracker(SimpleNamespace(**args))
        self.max_lost_frames = self.tracker.max_frames_lost
        self.total_detections = 0

    def update(self, frame):
        with torch.inference_mode():
            result = self.model.predict(frame, classes=[0], conf=C.TRACK_LOW_THRESHOLD,
                                        imgsz=C.PERSON_INPUT_SIZE, device=self.device, verbose=False)[0]
        boxes = result.boxes.cpu().numpy()
        self.total_detections += int(np.sum(boxes.conf >= C.PERSON_CONFIDENCE))
        # Feed low-confidence detections to ByteTrack's second association stage too.
        rows = self.tracker.update(boxes, frame)
        h, w = frame.shape[:2]
        tracks = []
        for row in rows:
            x1, y1, x2, y2 = row[:4]
            box = (max(0, int(x1)), max(0, int(y1)), min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2))))
            if box[2] > box[0] and box[3] > box[1]:
                tracks.append(dict(id=f'T{int(row[4]):03d}', bbox=box, confidence=float(row[5])))
        if len({t['id'] for t in tracks}) != len(tracks):
            raise RuntimeError('Tracker returned duplicate simultaneous IDs.')
        return tracks
