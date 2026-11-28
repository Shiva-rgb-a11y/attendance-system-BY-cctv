
import cv2
import os

VIDEO_PATH = "cam4.mp4"
OUTPUT_PATH = "cam4_lines.mp4"

line1 = [(582, 149), (1199, 1068)]
line2 = [(1584, 192), (4, 581)]

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Save output in the same directory
output_path = os.path.join(
    os.path.dirname(os.path.abspath(VIDEO_PATH)),
    OUTPUT_PATH
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    output_path, fourcc, fps, (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # First line: red
    cv2.line(frame, line1[0], line1[1], (0, 0, 255), 3)

    # Second line: green
    cv2.line(frame, line2[0], line2[1], (0, 255, 0), 3)

    # Mark all four points
    for point in line1 + line2:
        cv2.circle(frame, point, 6, (255, 0, 0), -1)

    out.write(frame)

    cv2.imshow("Video with Lines", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Video saved successfully: {output_path}")
