"""Test fine-tuned model detection and other functionalities pre-integration."""

import os
import cv2
from ultralytics import YOLO

# SAMPLE VIDEOS (Clipped from YouTube Tactical Cam videos)
# -------------------------------------------------------------------------------------------------------------------------------
# VIDEO_NAME = "2026 World Cup_ Argentina 3-0 Algeria - Full Match Tactical Cam_1026_1033.mp4" # SHORTEST
# VIDEO_NAME = "24-25 Real Madrid vs FC Barcelona Tactical Cam_6175_6187.mp4"
VIDEO_NAME = "England v Iran _ FIFA World Cup 2022 _ Tactical Camera_1985_1994.mp4"
# VIDEO_NAME = "FULL MATCH _ Brazil v Mexico _ World Cup 2018 _ Exclusive Tactical Camera HD 1080p __3249_3262.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 1-1 Czechia _ VIP Tactical Camera _ EURO 2020 __3131_3141.mp4"
# VIDEO_NAME = "FULL MATCH _ Croatia 3-5 Spain _ VIP Tactical Camera _ EURO 2020 __3513_3526.mp4"
# VIDEO_NAME = "FULL MATCH _ Czechia 0-1 England _ VIP Tactical Camera _ EURO 2020 __690_708.mp4" # LONGEST
# VIDEO_NAME = "France vs United States - Tactical Cam 6-28-19 (Women'\''s World Cup 2019)_5055_5070.mp4"
# VIDEO_NAME = "Liverpool 3-2 PSG _ VIP Tactical Camera _ 2018 __2235_2245.mp4"
# VIDEO_NAME = "WC-2018. FRANCE - CROATIA (Tactical camera) __ ЧМ-2018. Франция - Хорватия (тактическая камера)_4610_4627.mp4"
VIDEO_PATH = f"../data/input/{VIDEO_NAME}"
# OUTPUT_PATH = f"../data/output/sanitized_tracking_{VIDEO_NAME}"
OUTPUT_PATH = f"../data/output/sanitized_tracking_custom.mp4"
# -------------------------------------------------------------------------------------------------------------------------------

# CONFIGS
# -------------------------------------------------------------------------------------------------------------------------------
CLASS_LABELS = {
    "ball": "BID",
    "goalkeeper": "GKID",
    "goalpost": "GPID",
    "player": "PID",
    "referee": "RID"
}
# -------------------------------------------------------------------------------------------------------------------------------

model = YOLO('models/best_model.pt')

print(model.names)
CLASS_IDS = {i: CLASS_LABELS[n.lower()] for i, n in model.names.items() if n.lower() in CLASS_LABELS}
assert CLASS_IDS, f"class names not found in model.names: {model.names}"
print("class ids:", CLASS_IDS)

results = model.track(
    source=VIDEO_PATH,
    classes=list(CLASS_IDS),                                     # person + ball (prevents detection of false positives)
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
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    h, w = results[0].orig_shape
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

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
