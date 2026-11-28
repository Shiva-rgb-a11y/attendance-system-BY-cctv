import cv2
import os

video_folder = r"C:\Users\SHIVA\OneDrive\文件\Hypotenuse\Atten\videos"
video_path = os.path.join(video_folder, "gettyimages-1496213093-640_adpp.mp4")
output_path = os.path.join(video_folder, "output_horizontal_336_180.mp4")

# clicked coordinate
x_click, y_click = 336, 180

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {video_path}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps == 0:
    fps = 25.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # draw horizontal RED line through y=180 across full width
    cv2.line(frame, (0, y_click), (width - 1, y_click), (0, 0, 255), 2)
    # mark clicked point
    cv2.circle(frame, (x_click, y_click), 5, (0, 0, 255), -1)

    out.write(frame)
    cv2.imshow("Video Player", frame)

    if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved output video to: {output_path}")
