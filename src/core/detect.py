"""Player and ball detection, tracking, and team assignment.

Runs YOLO26 on each frame to find players and the ball, uses BoT-SORT to keep
a consistent ID per player across frames, and clusters jersey colors to assign
each player to a team. Saves a table of per-frame boxes with track ID and team
so later steps can be rerun without repeating this step.

Pitch landmarks are detected on every Nth frame only (default 3) and linearly
interpolated for the frames in between, so the output is still one entry per
frame and the homography step downstream doesn't need to change.

Input:  video clip
Output: per-frame boxes with track_id and team

Example usage:
    detect_ft = Detector.features()
    ft_results = detect_ft.track(video_path)
    records = detect_ft.to_records(ft_results)

    detect_lm = Detector.landmarks()              # uses LANDMARK_FRAME_SKIPS; or pass frame_skips=N
    lm_results = detect_lm.predict(video_path)
    pitch_points = detect_lm.to_keypoints(lm_results, video_path)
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
from vis.overlay import annotate_landmarks, annotate_features
from core.utils import *

KPT_CONF = 0.5
LANDMARK_BATCH = 16       # frames per model call for landmarks (lower if GPU runs out of memory)
LANDMARK_FRAME_SKIPS = 3   # run landmark detection on every Nth frame (1 = every frame)


class Detector:
    def __init__(self, kind, frame_skips=1, **predict_kwargs):
        if frame_skips < 1:
            raise ValueError("frame_skips must be >= 1")
        self.kind = kind
        self.model = YOLO(WEIGHTS[kind])
        self.kwargs = predict_kwargs
        self.tracker = TRACKER
        self.frame_skips = frame_skips          # landmarks only; features always run every frame

        # set by predict(), used by to_keypoints()
        self._n_frames = None
        self._keyframes = None

        if kind == "landmarks":
            self.class_ids = {}  # keypoints, not classes
        else:
            self.class_ids = map_class_ids(self.model, CLASS_LABELS)

    @classmethod
    def features(cls, **overrides):
        kwargs = {"conf": 0.15, "imgsz": 1280, **overrides}
        return cls("features", **kwargs)

    @classmethod
    def landmarks(cls, frame_skips=LANDMARK_FRAME_SKIPS, **overrides):
        kwargs = {"conf": 0.10, "imgsz": 1280, "max_det": 1, **overrides}
        return cls("landmarks", frame_skips=frame_skips, **kwargs)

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
    def predict(self, video_path, save=False, frame_skips=None, batch_size=LANDMARK_BATCH):
        """Run the landmark model on every `frame_skips`-th frame.

        Pass frame_skips to override the value set at construction; it is
        remembered so to_keypoints() and save_annotated() use the same one.

        Sampled frames are stretched to (DEFAULT_IMGSZ, DEFAULT_IMGSZ) and sent
        to the model `batch_size` at a time, so GPU and RAM use stay flat no
        matter how long the clip is. (Passing the whole list at once makes
        Ultralytics run it as a single batch, which runs out of GPU memory.)

        `save` is accepted for compatibility but ignored here; use
        save_annotated() to write the overlay video.
        """
        self._require("predict", "landmarks")
        if frame_skips is not None:
            if frame_skips < 1:
                raise ValueError("frame_skips must be >= 1")
            self.frame_skips = frame_skips

        cap = cv2.VideoCapture(video_path)
        results, chunk, keyframes = [], [], []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % self.frame_skips == 0:
                chunk.append(cv2.resize(frame, (DEFAULT_IMGSZ, DEFAULT_IMGSZ)))
                keyframes.append(i)
                if len(chunk) == batch_size:
                    results.extend(self.model.predict(source=chunk, save=False, verbose=False, **self.kwargs))
                    chunk = []
            i += 1
        cap.release()
        if chunk:
            results.extend(self.model.predict(source=chunk, save=False, verbose=False, **self.kwargs))

        self._n_frames = i
        self._keyframes = keyframes
        return results

    def to_keypoints(self, results, video_path):
        """Return one (N, 2) array (or None) per video frame, in original pixels.

        (0, 0) = undetected, which the homography skips.
        """
        self._require("to_keypoints", "landmarks")
        if self._keyframes is None:
            raise RuntimeError("to_keypoints() must be called after predict()")

        w, h, _ = get_video_info(video_path)
        scale = np.array([w, h])

        sparse = []
        for r in results:
            if r.keypoints is None or len(r.keypoints) == 0:
                sparse.append(None)
                continue
            xy = r.keypoints.xyn[0].cpu().numpy() * scale
            if r.keypoints.conf is not None:
                xy[r.keypoints.conf[0].cpu().numpy() < KPT_CONF] = 0
            sparse.append(xy)

        if self.frame_skips == 1:
            return sparse
        return self._interpolate(sparse, self._keyframes, self._n_frames)

    @staticmethod
    def _interpolate(sparse, keyframes, n_frames):
        """Fill the frames between detections.

        - Both neighbouring keyframes detected: linear interpolation, but only
          for points seen (non-zero) at both ends; others stay (0, 0).
        - Only the earlier keyframe detected (or the tail of the clip): hold it.
        - Earlier keyframe missing: leave None.
        """
        out = [None] * n_frames
        for f, kp in zip(keyframes, sparse):
            out[f] = kp

        for i, a in enumerate(keyframes):
            has_next = i + 1 < len(keyframes)
            b = keyframes[i + 1] if has_next else None
            end = b if has_next else n_frames
            ka = out[a]
            kb = out[b] if has_next else None

            if ka is None:
                continue
            for f in range(a + 1, end):
                if kb is None:
                    out[f] = ka.copy()
                    continue
                t = (f - a) / (b - a)
                kp = ka * (1 - t) + kb * t
                valid = (ka != 0).any(axis=1) & (kb != 0).any(axis=1)
                kp[~valid] = 0
                out[f] = kp
        return out

    @staticmethod
    def _draw_keypoints(frame, kp, color=(0, 255, 0)):
        """Draw numbered keypoints; (0, 0) means undetected and is skipped."""
        if kp is None:
            return frame
        for idx, (x, y) in enumerate(kp):
            if x == 0 and y == 0:
                continue
            c = (int(x), int(y))
            cv2.circle(frame, c, 6, color, -1)
            cv2.putText(frame, str(idx), (c[0] + 8, c[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    def save_annotated(self, results, in_path, out_dir):
        orig_w, orig_h, fps = get_video_info(in_path)

        os.makedirs(out_dir, exist_ok=True)
        out_path = create_unique_name(os.path.join(out_dir, f"{self.kind}.mp4"))
        print(f"\n Writing sanitized {self.kind} video to: {os.path.abspath(out_path)} \n")

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (orig_w, orig_h))

        if self.kind == "landmarks":
            # draw the interpolated per-frame keypoints (same ones the homography
            # gets), so the overlay tracks the camera instead of freezing between detections
            kps = self.to_keypoints(results, in_path)
            cap = cv2.VideoCapture(in_path)
            for kp in kps:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(self._draw_keypoints(frame, kp))
            cap.release()
        else:
            for r in results:
                writer.write(annotate_features(r.orig_img, r, self.class_ids))

        writer.release()
        return out_path