"""Test fine-tuned model detection and other functionalities pre-integration."""

import os
import cv2
import sys
from ultralytics import YOLO

sys.path.append(os.path.abspath(".."))   
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH, OUTPUT_RUNS_PATH
from configs.classes import CLASS_LABELS

model = YOLO('models/best_model.pt')
print(model.names)
CLASS_IDS = {i: CLASS_LABELS[n.lower()] for i, n in model.names.items() if n.lower() in CLASS_LABELS}
assert CLASS_IDS, f"class names not found in model.names: {model.names}"
print("class ids:", CLASS_IDS)

results = model.track(
    source=INPUT_VIDEO_PATH,
    project=OUTPUT_RUNS_PATH,                            # save results to project/name
    classes=list(CLASS_IDS),                             # person + ball (prevents detection of false positives)
    tracker="botsort.yaml",                              # use the Botsort 
    persist=True,                                        # persist tracks across frames
    conf=0.25,                                           # low confidence threshold to detect small objects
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
            x1, y1, _, _ = b.astype(int)
            label = CLASS_IDS[k]

            if label == "BID":
                color = (0, 0, 255)        # red
            elif label == "GKID":
                color = (255, 0, 0)        # blue
            elif label == "GPID":
                color = (0, 255, 255)      # yellow
            elif label == "PID":
                color = (0, 255, 0)        # green
            elif label == "RID":
                color = (255, 0, 255)      # magenta
            else:
                color = (255, 255, 255)    # white (as fallback)

            cv2.putText(frame, f"{label}: {i}", (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        writer.write(frame)

    writer.release()

sanitize(results)
