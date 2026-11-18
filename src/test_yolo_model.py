"""Test YOLO26 detection and other functionalities pre-integration."""

import os
import cv2
import sys
from ultralytics import YOLO

sys.path.append(os.path.abspath(".."))   
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH, OUTPUT_RUNS_PATH
SHOW_PEOPLE = True
SHOW_BALL = True

# model = YOLO('yolov8m.pt')
# model = YOLO('yolov8x.pt')
# model = YOLO('yolo11m.pt')
# model = YOLO('yolo11x.pt')
# model = YOLO('yolo26m.pt')

model = YOLO('models/yolo26m.pt')

results = model.track(
    source=INPUT_VIDEO_PATH,
    project=OUTPUT_RUNS_PATH,                            # save results to project/name
    classes=[0, 32],                                     # person + ball (prevents detection of false positives)
    tracker="botsort.yaml",                              # use the Botsort 
    persist=True,                                        # persist tracks across frames
    conf=0.05,                                           # low confidence threshold to detect small objects  
    imgsz=1280,                                          # increase image size for better small object detection
    save=True,                                           # saves output video 
)

print(results[0].boxes)
for box in results[0].boxes:
    print(box) 

def sanitize(results):
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    h, w = results[0].orig_shape
    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for r in results:
        frame = r.orig_img.copy()
        boxes = r.boxes
        cls = boxes.cls.int().cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(cls)

        for b, k, i in zip(xyxy, cls, ids):
            x1, y1, x2, y2 = b.astype(int)
            if k == 0 and SHOW_PEOPLE:
                cv2.putText(frame, f"PID: {i}", (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            elif k == 32 and SHOW_BALL:
                cv2.putText(frame, f"SBID: {i}", (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        writer.write(frame)

    writer.release()

sanitize(results)
