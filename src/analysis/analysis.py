"""One-call analysis API: video in, structured results out.

This is the layer the frontend talks to. It reuses the existing pipeline stages
(pipeline.py), then adds the tactical interpretation on top: metrics (metrics.py),
fault rules and the BREAKDOWN / BREAKTHROUGH label (faults.py), the defensive
structure overlay (overlay.annotate_defense) and the tactical board video.

Input:  a video clip path (10-20 s build-up ending at the shot)
Output: a plain-dict result (also saved as results.json) with paths to the rendered
        videos and every number the UI shows, so the frontend never recomputes anything.
"""
import json
import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_SRC)   
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import vis.board as bd
import analysis.faults as fl
import analysis.metrics as mt
import vis.overlay as ov
import core.pipeline as pl
from configs.model import WEIGHTS
from configs.classes import BALL_LABEL
from core.utils import get_video_info, reencode_for_web

def weights_available():
    """{kind: path} of any missing model weights ({} when everything is in place)."""
    return {kind: path for kind, path in WEIGHTS.items() if not os.path.exists(path)}


def build_defense_ctx(rows, metric_frames, thresholds=fl.THRESHOLDS, info=None):
    """Per-frame drawing data shared by the video overlay and the tactical board.

    Positions come from the board rows (pitch meters), matched to each metric frame's
    back line by track_id, so both visualizations agree exactly. Each frame carries the
    metric values and their live breach flags, so renderers never recompute anything.
    """
    gap_thr = thresholds["line_gap"]["value"]
    press_thr = thresholds["unpressured_ball"]["value"]
    lag_thr = thresholds["delayed_shift"]["value"]
    gs_thr = thresholds["numerical_deficit"]["value"]

    pos = {}   # (frame, track_id) -> (x, y)
    ball = {}  # frame -> (x, y)
    for r in rows:
        if r.get("x") is None or r.get("y") is None:
            continue 
        if r["label"] == BALL_LABEL:
            ball[r["frame"]] = (r["x"], r["y"])
        elif r["track_id"] is not None:
            pos[(r["frame"], r["track_id"])] = (r["x"], r["y"])

    goal_x = info["goal_x"] if info else None
    defense = {}
    for m in metric_frames:
        f = m["frame"]
        line = [pos[(f, tid)] for tid in m["backline"] if (f, tid) in pos]
        if len(line) < 2:
            continue
        # back-line median depth as a pitch x (for the line-depth marker)
        line_x = None
        if goal_x is not None:
            line_x = m["line_depth"] if goal_x == 0 else 105.0 - m["line_depth"]
        defense[f] = {
            "line": line,
            "gaps": m["gaps"],
            "max_gap": m["max_gap"],
            "gap_thr": gap_thr,
            "gap_breach": m["max_gap"] is not None and m["max_gap"] > gap_thr,
            "ball": ball.get(f),
            "pressure_dist": m["pressure_dist"],
            "press_thr": press_thr,
            "unpressured": m["pressure_dist"] is not None and m["pressure_dist"] > press_thr,
            "lateral_lag": m["lateral_lag"],
            "lag_thr": lag_thr,
            "lag_breach": m["lateral_lag"] is not None and m["lateral_lag"] > lag_thr,
            "goal_side": m["goal_side"],
            "gs_breach": m["goal_side"] is not None and m["goal_side"] < gs_thr,
            "line_x": line_x,
            "radius_m": 3.0,
        }
    return defense


def build_summary(classification, metrics_summary, info):
    """Short, plain-language summary of the clip from the computed results only."""
    lines = [classification["reason"]]
    s = metrics_summary
    if s.get("max_gap_peak") is not None:
        lines.append(f"The widest gap between adjacent back-line defenders reached "
                     f"{s['max_gap_peak']:.1f} m (average largest gap {s['max_gap_mean']:.1f} m).")
    if s.get("line_depth_mean") is not None:
        lines.append(f"The back line defended on average {s['line_depth_mean']:.1f} m from its own goal.")
    if s.get("pressure_dist_peak") is not None:
        lines.append(f"The ball's nearest defender was on average {s['pressure_dist_mean']:.1f} m away "
                     f"(furthest {s['pressure_dist_peak']:.1f} m).")
    if s.get("goal_side_min") is not None:
        lines.append(f"At its thinnest, the defense had {s['goal_side_min']:.0f} outfield players goal-side of the ball.")
    for e in classification["faults"][:3]:
        lines.append(f"At {e['start_t']:.1f}-{e['end_t']:.1f} s: {e['description']}")
    if classification["coverage"] < 0.75 and classification["label"] != "INCONCLUSIVE":
        lines.append(f"Note: only {classification['coverage']:.0%} of the critical window had usable "
                     "tracking, so treat the call with some care.")
    return lines


def analyze(video_path, out_dir, progress=None, window_s=fl.CRITICAL_WINDOW_S,
            thresholds=fl.THRESHOLDS):
    """Run the full analysis on one clip. Returns the result dict (also saved as results.json).

    progress: optional callable taking a status string (used by the UI's spinner).
    """
    def step(msg):
        if progress:
            progress(msg)

    missing = weights_available()
    if missing:
        raise FileNotFoundError(
            "Model weights missing: " + ", ".join(missing.values()) +
            ". Place the fine-tuned YOLO weights in src/models/ (see README)."
        )

    stem = os.path.splitext(os.path.basename(video_path))[0]
    save_dir = os.path.join(out_dir, stem)
    os.makedirs(save_dir, exist_ok=True)
    _, _, fps = get_video_info(video_path)

    from core.detect import Detector     # lazy: pulls in ultralytics/torch

    step("Detecting and tracking players and ball…")
    feats = Detector.features()
    records = pl.run_features(video_path, feats, "contextualize", save_dir)

    step("Detecting pitch landmarks…")
    lms = Detector.landmarks()
    keypoints = pl.run_landmarks(video_path, lms, save_dir)

    step("Projecting to pitch coordinates and building the board…")
    rows, info, Hs = pl.run_board(records, keypoints, fps, "contextualized", save_dir)

    step("Computing defensive metrics…")
    metric_frames = mt.compute_metrics(rows, info, fps) if info else []
    metrics_summary = mt.summarize(metric_frames)

    step("Applying fault rules and labeling…")
    classification = fl.classify(metric_frames, fps, window_s, thresholds, clip_end_t=(len(keypoints) - 1) / fps)

    step("Rendering the annotated video…")
    defense = build_defense_ctx(rows, metric_frames, thresholds, info)
    annotated_path = os.path.join(save_dir, "annotated.mp4")
    ov.render_video(video_path, annotated_path, records,
                    layers=[ov.annotate_features, ov.annotate_defense],
                    ctx={"homographies": Hs, "info": info, "defense": defense})

    step("Rendering the tactical board…")
    board_path = os.path.join(save_dir, "board.mp4")
    bd.render_board_video(rows, board_path, fps, n_frames=len(keypoints), info=info,
                          defense=defense)

    step("Re-encoding videos for the browser…")
    annotated_web = reencode_for_web(annotated_path)
    board_web = reencode_for_web(board_path)

    result = {
        "video": os.path.abspath(video_path),
        "save_dir": os.path.abspath(save_dir),
        "fps": fps,
        "annotated_video": os.path.abspath(annotated_web),
        "board_video": os.path.abspath(board_web),
        "info": info,
        "classification": classification,
        "metrics_summary": metrics_summary,
        "metric_frames": metric_frames,
        "summary": build_summary(classification, metrics_summary, info),
        "mock": False,
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    step("Done.")
    return result
