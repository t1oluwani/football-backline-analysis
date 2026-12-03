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
from configs.model import WEIGHTS, TRACKER
from configs.videos import DEFAULT_IMGSZ
from overlay import annotate_landmarks, annotate_features
from utils import *

KPT_CONF = 0.5
 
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
                continue
            xy = r.keypoints.xyn[0].cpu().numpy() * scale
            if r.keypoints.conf is not None:
                xy[r.keypoints.conf[0].cpu().numpy() < KPT_CONF] = 0   # (0, 0) = undetected, which the homography skips
            out.append(xy)
        return out

    def save_annotated(self, results, in_path, out_dir):
        orig_w, orig_h, fps = get_video_info(in_path)

        os.makedirs(out_dir, exist_ok=True)
        out_path = create_unique_name(os.path.join(out_dir, f"sanitized_{self.kind}.mp4"))
        print(f"\n Writing sanitized {self.kind} video to: {os.path.abspath(out_path)} \n")

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (orig_w, orig_h))

        if self.kind == "landmarks":
            cap = cv2.VideoCapture(in_path)         
            for r in results:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(annotate_landmarks(frame, r))
            cap.release()
        else:
            for r in results:
                writer.write(annotate_features(r.orig_img, r, self.class_ids))

        writer.release()
        return out_path
