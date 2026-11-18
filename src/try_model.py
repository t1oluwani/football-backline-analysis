"""Tests YOLO26 (pretrained) or fine-tuned model detection and tracking pre-integration, on test clips in input.

Usage:
    python try_model.py pretrained
    python try_model.py finetuned
"""

import os
import sys
import cv2
from ultralytics import YOLO

sys.path.append(os.path.abspath(".."))
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR, RUNS_DIR
from configs.classes import CLASS_LABELS, LABEL_COLORS, FALLBACK_COLOR

MODE_ALIASES = {
    "p": "pretrained", 
    "pre": "pretrained",
    "pretrained": "pretrained",
    "y": "pretrained",
    "yolo": "pretrained",
    "f": "finetuned",
    "fine": "finetuned", 
    "finetuned": "finetuned",
    "c": "finetuned",
    "custom": "finetuned"
}

arg = sys.argv[1].lower() if len(sys.argv) > 1 else "pretrained"
if arg not in MODE_ALIASES: raise SystemExit(f"Unknown mode '{arg}'. Use p/pretrained or f/finetuned.")
MODE = MODE_ALIASES[arg]

# Pretrained-mode toggles
SHOW_PEOPLE = True
SHOW_BALL = True

PRETRAINED_WEIGHTS = "models/yolo26m.pt"
FINETUNED_WEIGHTS = "models/best_model.pt"

if MODE == "pretrained":
    model = YOLO(PRETRAINED_WEIGHTS)
    
    CLASS_IDS = {}
    if SHOW_PEOPLE: CLASS_IDS[0] = "PID"
    if SHOW_BALL: CLASS_IDS[32] = "BID"
    track_kwargs = dict(conf=0.05)
    
elif MODE == "finetuned":
    model = YOLO(FINETUNED_WEIGHTS)
    
    CLASS_IDS = {i: CLASS_LABELS[n.lower()] for i, n in model.names.items() if n.lower() in CLASS_LABELS}
    assert CLASS_IDS, f"class names not found in model.names: {model.names}"
    track_kwargs = dict(conf=0.25)
    
else:
    raise SystemExit(f"Unknown mode '{MODE}'. Use 'pretrained' or 'finetuned'.")

RUNS_DIR = os.path.abspath(RUNS_DIR)
os.makedirs(RUNS_DIR, exist_ok=True)
print("Saving runs to:", RUNS_DIR) # kept saving it to where I do labs whenever I SSH in CSIL GPU's to train

results = model.track(
    project=RUNS_DIR,             # save results to project/name
    name=MODE,                    # <RUNS_DIR>/pretrained or <RUNS_DIR>/finetuned
    source=INPUT_VIDEO_PATH,      # get video from input path
    classes=list(CLASS_IDS),      # restrict classes (prevents false positives)
    tracker="botsort.yaml",       # use BoT-SORT
    persist=True,                 # persist tracks across frames
    imgsz=1280,                   # made image size larger for small object detection
    save=True,                    # saves output video
    **track_kwargs,               # conf=0.05 for pretrained, conf=0.25 for finetuned
    )

print("Results:", results[0].boxes)
for box in results[0].boxes:
    print(box)

def create_unique_path(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(f"{root}({n}){ext}"):
        n += 1
    return f"{root}({n}){ext}"


def sanitize(results):
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    h, w = results[0].orig_shape
    os.makedirs(os.path.dirname(OUTPUT_DIR), exist_ok=True)
    out_path = create_unique_path(os.path.join(OUTPUT_DIR, f"sanitized_tracking_{MODE}.mp4"))
    print("Writing sanitized video to:", os.path.abspath(out_path))
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    for r in results:
        frame = r.orig_img.copy()
        boxes = r.boxes
        cls = boxes.cls.int().cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        ids = (
            boxes.id.int().cpu().numpy()
            if boxes.id is not None
            else [None] * len(cls)
        )

        for b, k, i in zip(xyxy, cls, ids):
            label = CLASS_IDS.get(int(k))
            if label is None:
                continue

            x1, y1, _, _ = b.astype(int)
            color = LABEL_COLORS.get(label, FALLBACK_COLOR)
            cv2.putText(
                frame, f"{label}: {i}", (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
            )

        writer.write(frame)
    writer.release()
sanitize(results)