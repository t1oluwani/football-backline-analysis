"""Tests YOLO26 (pretrained), a fine-tuned model, or the pitch landmark model pre-integration, on test clips in input.

Usage:
    python try_model.py pretrained   (or p | pre | y | yolo)
    python try_model.py finetuned    (or f | fine | c | custom)
    python try_model.py landmark     (or l | lm | landmark | landmarks)
"""

import os
import sys
import cv2
from ultralytics import YOLO

sys.path.append(os.path.abspath("../.."))
from vis import overlay
from configs.classes import CLASS_LABELS
from configs.model import MY_BOTSORT_PATH, MODE_ALIASES
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR, RUNS_DIR

arg = sys.argv[1].lower() if len(sys.argv) > 1 else "pretrained"
if arg not in MODE_ALIASES:
    raise SystemExit(f"Unknown mode '{arg}'. Use p/pretrained, f/finetuned or l/landmark.")
MODE = MODE_ALIASES[arg]

PRETRAINED_WEIGHTS = "../models/yolo26m.pt"
FINETUNED_WEIGHTS = "../models/best_football_model.pt"
# LANDMARK_WEIGHTS = "../models/yolo26m-pose.pt"
LANDMARK_WEIGHTS = "../models/best_landmark_model.pt"

CLASS_IDS = {}

if MODE == "pretrained":
    model = YOLO(PRETRAINED_WEIGHTS)
    CLASS_IDS = {0: "PID", 32: "BID"}
    kwargs = {"conf": 0.25, "imgsz": 1280}

elif MODE == "finetuned":
    model = YOLO(FINETUNED_WEIGHTS)
    CLASS_IDS = {i: CLASS_LABELS[n.lower()] for i, n in model.names.items() if n.lower() in CLASS_LABELS}
    assert CLASS_IDS, f"class names not found in model.names: {model.names}"
    kwargs = {"conf": 0.20, "imgsz": 1280}

elif MODE == "landmark":
    model = YOLO(LANDMARK_WEIGHTS)
    kwargs = {"conf": 0.05, "imgsz": 1280, "max_det": 1}

RUNS_DIR = os.path.abspath(RUNS_DIR)
os.makedirs(RUNS_DIR, exist_ok=True)
print("Saving runs to:", RUNS_DIR)  # kept saving it to where I do labs whenever I SSH in CSIL GPU's to train

original_size = cv2.VideoCapture(INPUT_VIDEO_PATH)
original_size = (int(original_size.get(cv2.CAP_PROP_FRAME_WIDTH)), int(original_size.get(cv2.CAP_PROP_FRAME_HEIGHT)))
original_w, original_h = original_size

def resize_to_square(video_path, size=1280):
    """The landmark model was trained on frames stretched to square, so stretch the clip the same way."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path = os.path.join(RUNS_DIR, "stretched_input.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (size, size)))
    cap.release()
    writer.release()
    return out_path

def resize_original(video_path, original_w, original_h):
    """Resize the stretched square video back to original dimensions."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path = os.path.join(OUTPUT_DIR, "reverted_output.mp4")
    
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (original_w, original_h),
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (original_w, original_h))
        writer.write(frame)
    cap.release()
    writer.release()
    return out_path

common = dict(
    project=RUNS_DIR,
    name=MODE,
    source=resize_to_square(INPUT_VIDEO_PATH) if MODE == "landmark" else INPUT_VIDEO_PATH,
    save=True,
)

if MODE == "landmark":
    results = model.predict(**common, **kwargs)
else:
    results = model.track(
        classes=list(CLASS_IDS),   # restrict classes (prevents false positives)
        # tracker=MY_BOTSORT_PATH,   # BoT-SORT (slightly modified)
        tracker="botsort.yaml",    # BoT-SORT (unmodified, from ultralytics)
        persist=True,              # persist tracks across frames
        **common,
        **kwargs,
    )

if MODE == "landmark":
    print("Results:", results[0].keypoints)
else:
    print("Results:", results[0].boxes)
    for box in results[0].boxes:
        print(box)


def create_unique_name(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(f"{root}_{n}{ext}"):
        n += 1
    return f"{root}_{n}{ext}"

def sanitize(results):
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    h, w = results[0].orig_shape
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = create_unique_name(os.path.join(OUTPUT_DIR, f"sanitized_tracking_{MODE}.mp4"))
    print("Writing sanitized video to:", os.path.abspath(out_path))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for r in results:
        if MODE == "landmark":
            writer.write(overlay.annotate_landmarks(r))
        else:
            writer.write(overlay.annotate_features(r, CLASS_IDS))
    writer.release()
    
    if MODE == "landmark":
        # Revert the resized video back to its original dimensions
        reverted_path = resize_original(out_path, original_w, original_h)
        print("Reverted stretched video to original dimensions:", reverted_path)


sanitize(results)

