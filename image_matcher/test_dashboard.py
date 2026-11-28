"""Integration smoke check using real local models and an isolated short clip."""
import io
import json
import sys
import tempfile
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from database import ROOT, connect
from matcher import search
from pipeline import process_upload, browser_video

class Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name
        self.size = len(data)

def main():
    db = connect()
    row = db.execute('SELECT image_path FROM images LIMIT 1').fetchone()
    db.close()
    if row:
        photo = Path(row['image_path'])
        with photo.open('rb') as stream:
            assert search(stream, photo.name, history_path=None)['status'] == 'FOUND'
        result = process_upload(Upload(photo.read_bytes(), photo.name), False)
        assert result['status'] == 'complete', result
        assert not list(Path(result['folder']).glob('upload.*'))
    with tempfile.TemporaryDirectory(dir=ROOT / 'outputs') as directory:
        clip = Path(directory) / 'short.mp4'
        cap = cv2.VideoCapture(str(ROOT / 'face_detection/outputs/annotated_video.mp4'))
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), 25, (int(cap.get(3)), int(cap.get(4))))
        assert writer.isOpened()
        for _ in range(9):
            ok, frame = cap.read()
            assert ok
            writer.write(frame)
        writer.release()
        cap.release()
        result = process_upload(Upload(clip.read_bytes(), 'short.mp4'), True)
        assert result['status'] == 'complete', result
        assert result['summary']['total_frames_processed'] == 9
        preview = browser_video(result['summary']['output_video_path'])
        cap = cv2.VideoCapture(str(preview))
        assert cap.read()[0]
        cap.release()
        assert not list(Path(result['folder']).glob('upload.*'))
        bad = process_upload(Upload(b'not a video', 'bad.mp4'), False)
        assert bad['status'] == 'failed'
        assert not list(Path(bad['folder']).glob('upload.*'))
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / 'image_matcher/app.py')).run(timeout=90)
    assert not app.exception, app.exception
    app.session_state['result'] = result
    app.run(timeout=30)
    assert not app.exception, app.exception
    print('PASS: exact lookup, photo detection, video pipeline, browser preview, corrupt upload, cleanup, UI results')

if __name__ == '__main__':
    main()
