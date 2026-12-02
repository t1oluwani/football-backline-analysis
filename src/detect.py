"""Player and ball detection, tracking, and team assignment.

Runs YOLO26 on each frame to find players and the ball, uses BoT-SORT to keep
a consistent ID per player across frames, and clusters jersey colors to assign
each player to a team. Saves a table of per-frame boxes with track ID and team
so later steps can be rerun without repeating this step.

Input:  video clip
Output: per-frame boxes with track_id and team

Usage:
    detect_ft = Detector.features()           
    ft_results = detect_ft.track(video_path)
    records = detect_ft.to_records(ft_results)    

    detect_lm = Detector.landmarks()
    lm_results = detect_lm.predict(video_path)
    pitch_points = detect_lm.to_keypoints(lm_results, video_path)

Debug only:
    save_annotated_video(detect_ft, ft_results, video_path)
    save_annotated_video(detect_lm, lm_results, video_path)
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.append(os.path.abspath(".."))
from configs.classes import CLASS_LABELS
from configs.model import WEIGHTS
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR # For debug only
from overlay import annotate_landmarks, annotate_result
from utils import *


DEFAULT_IMGSZ = 1280 
TRACKER = "botsort.yaml"  

class Detector:
    def __init__(self, kind, **predict_kwargs):
        self.kind = kind
        self.model = YOLO(WEIGHTS[kind])
        self.kwargs = predict_kwargs
        self.tracker = TRACKER

        if kind == "landmarks":
            self.class_ids = {}  # keypoints, not classes
        else:
            self.class_ids = map_class_ids(self.model, CLASS_LABELS)

    @classmethod
    def features(cls, **overrides):
        kwargs = {"conf": 0.20, "imgsz": 1280, **overrides}
        return cls("features", **kwargs)

    @classmethod
    def landmarks(cls, **overrides):
        kwargs = {"conf": 0.05, "imgsz": 1280, "max_det": 1, **overrides}
        return cls("landmarks", **kwargs)

    def _require(self, method, *kinds):
        if self.kind not in kinds:
            raise TypeError(f"{method}() is for Detector.{'/'.join(kinds)}(), not Detector.{self.kind}()")

    # GET TRACKED OBJECTS (players, referees, ball, etc.)
    def track(self, video_path, save=False):
        self._require("track", "features")
        self.model.predictor = None
        return self.model.track(
            source=video_path,
            project=get_runs_dir() if save else None,
            name=self.kind,
            save=save,
            classes=list(self.class_ids),
            tracker=self.tracker,
            persist=True,                  
            **self.kwargs,
        )

    def to_records(self, results):
        self._require("to_records", "features")
        records = []
        for frame_idx, r in enumerate(results):
            boxes = r.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            for xyxy, conf, cls, track_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids
            ):
                records.append({
                    "frame": frame_idx,
                    "track_id": track_id,
                    "label": self.class_ids[cls],
                    "conf": conf,
                    "xyxy": xyxy,
                })
        return records

    # GET PITCH LANDMARKS
    def predict(self, video_path, save=False):
        self._require("predict", "landmarks")
        stretched = resize_video(
            video_path,
            os.path.join(get_runs_dir(), "stretched_input.mp4"),
            (DEFAULT_IMGSZ, DEFAULT_IMGSZ),
        )
        return self.model.predict(
            source=stretched,
            project=get_runs_dir() if save else None,
            name=self.kind,
            save=save,
            **self.kwargs,
        )

    def to_keypoints(self, results, video_path):
        self._require("to_keypoints", "landmarks")
        w, h, _ = get_video_info(video_path)
        scale = np.array([w, h])
        out = []
        for r in results:
            if r.keypoints is None or len(r.keypoints) == 0:
                out.append(None)
            else:
                out.append(r.keypoints.xyn[0].cpu().numpy() * scale)
        return out


# DEBUG OUTPUT
def save_annotated_video(detector, results, in_path, out_dir):

    is_landmarks = (detector.kind == "landmarks")
    orig_w, orig_h, fps = get_video_info(in_path)
    h, w = results[0].orig_shape
    
    os.makedirs(out_dir, exist_ok=True)
    out_path = create_unique_name(os.path.join(out_dir, f"sanitized_{detector.kind}.mp4"))
    
    print(f"\n Writing sanitized {detector.kind} video to: {os.path.abspath(out_path)} \n")

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for r in results:
        writer.write(annotate_landmarks(r) if is_landmarks else annotate_result(r, detector.class_ids))
    writer.release()

    if is_landmarks:
        reverted_path = create_unique_name(os.path.join(out_dir, f"reverted_{detector.kind}.mp4"))
        out_path = resize_video(out_path, reverted_path, (orig_w, orig_h))
        
        print(f"Reverted stretched landmark video to original dimensions: {out_path}")
    return out_path

# DEBUG MAIN
if __name__ == "__main__":
    in_path = INPUT_VIDEO_PATH
    out_dir = OUTPUT_DIR
    
    # Feature detection and tracking
    detect_ft = Detector.features()
    ft_results = detect_ft.track(in_path)
    records = detect_ft.to_records(ft_results)
    save_annotated_video(detect_ft, ft_results, in_path, out_dir)
    # print(records)
    
    # Landmark detection
    detect_lm = Detector.landmarks()
    lm_results = detect_lm.predict(in_path)
    pitch_points = detect_lm.to_keypoints(lm_results, in_path)
    save_annotated_video(detect_lm, lm_results, in_path, out_dir)
    # print(pitch_points)
    