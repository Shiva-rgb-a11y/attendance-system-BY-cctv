import cv2
import json
from ultralytics import YOLO

VIDEO = r"C:\Users\SHIVA\OneDrive\文件\Hypotenuse\Atten\videos\gettyimages-1496213093-640_adpp.mp4"
OUTPUT = r"C:\Users\SHIVA\OneDrive\文件\Hypotenuse\Atten\videos\output_count.mp4"
RESULT = r"C:\Users\SHIVA\OneDrive\文件\Hypotenuse\Atten\Code\result.json"

LINE_Y = 180

model = YOLO("yolo26m.pt")

cap = cv2.VideoCapture(VIDEO)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

out = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

prev = {}
in_time = {}
events = []
count = 0
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    t = frame_idx / fps

    res = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)[0]

    if res.boxes is not None and res.boxes.id is not None:
        for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.cpu().numpy().astype(int)):
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            side = "above" if cy < LINE_Y else "below"

            if tid in prev and prev[tid] != side:
                count += 1
                if side == "below":
                    in_time[tid] = t
                    events.append({"track_id": int(tid), "event": "in", "frame": frame_idx, "time_sec": round(t, 2)})
                    print(f"ID {tid} IN frame {frame_idx} t={t:.2f}s")
                else:
                    t_in = in_time.pop(tid, None)
                    events.append({"track_id": int(tid), "event": "out", "frame": frame_idx, "time_sec": round(t, 2),
                                   "in_time_sec": round(t_in, 2) if t_in else None,
                                   "duration_sec": round(t - t_in, 2) if t_in else None})
                    print(f"ID {tid} OUT frame {frame_idx} t={t:.2f}s")
            prev[tid] = side

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {tid}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.line(frame, (0, LINE_Y), (width - 1, LINE_Y), (0, 0, 255), 2)
    cv2.putText(frame, f"Count:{count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    out.write(frame)
    cv2.imshow("count", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

with open(RESULT, "w") as f:
    json.dump({"line_y": LINE_Y, "total": count, "events": events}, f, indent=2)

print(f"Saved {OUTPUT}")
print(f"Saved {RESULT} total={count}")
