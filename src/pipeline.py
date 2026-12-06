"""Pipeline glue: runs the stages in order, stops where you ask, saves each stage.

Features:   raw -> sanitize -> contextualize
Landmarks:  raw keypoints (smoothing happens on the homography, in the board step)
Board:      projected -> cleaned -> contextualized

When save_dir is given, the output of the stage you stop at is saved as JSON (save="final", the default;
"all" keeps every stage, "none" nothing). Read one back with load_json. Detectors are passed in, so the pipeline never loads
weights itself and you can reuse one Detector across clips.

Usage:
    feats = Detector.features()
    lms = Detector.landmarks()
    out = run(in_path, out_dir, feats, lms,
              features_until="contextualize", board_until="contextualized")

    # stop early and look at the raw output only
    records = run_features(in_path, feats, stop_after="raw", save_dir="data/output/clip1")
"""
import json
import os

import cv2
import numpy as np

import board as bd
import processing as pr

FEATURE_STAGES = ["raw", "sanitize", "contextualize"]
BOARD_STAGES = ["projected", "cleaned", "contextualized"]

BALL_LABEL = "BID"      # must match configs.classes.CLASS_LABELS


# HELPERS
def get_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return fps


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"can't save {type(obj)}")


def save_json(obj, save_dir, name):
    """Write obj to save_dir/name.json (no-op if save_dir is None). Returns the path."""
    if save_dir is None:
        return None
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, default=_jsonable)
    print(f"[pipeline] saved {path}")
    return path


def load_json(save_dir, name):
    """Read a stage back, e.g. load_json(dir, "features_sanitize") to resume from there."""
    with open(os.path.join(save_dir, f"{name}.json")) as f:
        return json.load(f)


def _stop_index(stages, stop_after):
    if stop_after not in stages:
        raise ValueError(f"unknown stage '{stop_after}', choose from {stages}")
    return stages.index(stop_after)


SAVE_MODES = ("final", "all", "none")


def _keep(name, stop_name, save):
    """Whether to write the stage called name: "final" = only the stage we stop at, "all" = every stage."""
    if save not in SAVE_MODES:
        raise ValueError(f"save must be one of {SAVE_MODES}, got '{save}'")
    return save == "all" or (save == "final" and name == stop_name)


# FEATURES STAGES
def sanitize(records, min_conf=0.0, min_size=2.0):
    """Remove records that are junk before anything interprets them.

    Drops: boxes under min_conf, boxes smaller than min_size pixels either way, and duplicate
    track IDs within a frame (keeps the most confident). Nothing is changed or invented.
    """
    kept = []
    for r in records:
        x1, y1, x2, y2 = r["xyxy"]
        if r["conf"] is not None and r["conf"] < min_conf:
            continue
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        kept.append(r)

    best = {}
    for r in kept:
        if r["track_id"] is not None and r["label"] != BALL_LABEL:
            k = (r["frame"], r["track_id"])
            if k not in best or r["conf"] > best[k]["conf"]:
                best[k] = r
    return [r for r in kept
            if r["track_id"] is None or r["label"] == BALL_LABEL or best[(r["frame"], r["track_id"])] is r]


def run_features(in_path, detector, stop_after="contextualize", save_dir=None, save="final"):
    """Features detector -> records, applying stages up to and including stop_after.

    save: "final" writes only the stop_after stage's JSON, "all" writes every stage, "none" writes nothing.
    """
    stop = _stop_index(FEATURE_STAGES, stop_after)
    records = detector.to_records(detector.track(in_path))
    if _keep("raw", stop_after, save):
        save_json(records, save_dir, "features_raw")

    steps = {
        "sanitize": lambda recs: sanitize(recs),
        "contextualize": lambda recs: pr.assign_teams(recs, in_path),   # teams; attack/defend needs meters, see board
    }
    for name in FEATURE_STAGES[1:stop + 1]:
        records = steps[name](records)
        if _keep(name, stop_after, save):
            save_json(records, save_dir, f"features_{name}")
    return records


# LANDMARKS
def run_landmarks(in_path, detector, save_dir=None, video_dir=None):
    """Landmark detector -> per-frame keypoints in the original video's pixels.

    save_dir: where to write landmarks_raw.json (None = don't).
    video_dir: where to write the annotated landmark video (None = don't), via detector.save_annotated.

    There is no smoothing stage here on purpose: the camera moves, so smoothing keypoints in pixels
    fights the pan. The board step smooths the homography instead, which is stable.
    """
    results = detector.predict(in_path)
    keypoints = detector.to_keypoints(results, in_path)
    save_json(keypoints, save_dir, "landmarks_raw")
    if video_dir is not None:
        detector.save_annotated(results, in_path, video_dir)
    return keypoints


# BOARD STAGES
def run_board(records, keypoints, fps, stop_after="contextualized", save_dir=None, save="final",
              save_homographies=False):
    """Records + keypoints -> board rows in meters. Returns (rows, info, homographies).

    save: "final" writes only the stop_after stage's JSON (plus board_info.json for "contextualized"),
    "all" writes every stage and the homographies, "none" writes nothing.
    save_homographies: write homographies.json whatever `save` is (one 3x3 matrix per frame, image px -> meters).
    """
    stop = _stop_index(BOARD_STAGES, stop_after)

    rows, Hs = bd.build_board(records, keypoints, fps)
    if _keep("projected", stop_after, save):
        save_json(rows, save_dir, "board_projected")
    if save == "all" or save_homographies:
        save_json([None if H is None else H.tolist() for H in Hs], save_dir, "homographies")
    info = None
    if stop >= 1:
        rows = bd.clean_board(rows, fps)
        if _keep("cleaned", stop_after, save):
            save_json(rows, save_dir, "board_cleaned")
    if stop >= 2:
        info = bd.infer_defending_team(rows, fps)
        rows = bd.apply_sides(rows, info)
        if _keep("contextualized", stop_after, save):
            save_json(rows, save_dir, "board_contextualized")
            save_json(info, save_dir, "board_info")
    return rows, info, Hs


# EVERYTHING
def run(in_path, out_dir, features_detector, landmark_detector,
        features_until="contextualize", board_until="contextualized",
        layers=None, render_board=True, **board_draw_kwargs):
    """Run the whole thing on one clip. Outputs go to out_dir/<clip name>/.

    layers: optional overlay layers (see overlay.render_video); when given, writes the features video.
    board_draw_kwargs: passed to the board renderer, e.g. show_ids=False.
    """
    stem = os.path.splitext(os.path.basename(in_path))[0]
    save_dir = os.path.join(out_dir, stem)
    fps = get_fps(in_path)

    records = run_features(in_path, features_detector, features_until, save_dir, save="all")
    keypoints = run_landmarks(in_path, landmark_detector, save_dir, video_dir=save_dir)
    rows, info, Hs = run_board(records, keypoints, fps, board_until, save_dir, save="all")

    if layers:
        import overlay                                    # only needed when drawing the video
        overlay.render_video(in_path, os.path.join(save_dir, "features.mp4"), records, layers,
                             ctx={"homographies": Hs, "info": info})
    if render_board:
        bd.render_board_video(rows, os.path.join(save_dir, "board.mp4"), fps,
                              n_frames=len(keypoints), info=info, **board_draw_kwargs)
    return {"records": records, "keypoints": keypoints, "rows": rows, "info": info, "homographies": Hs}
