"""Entry point for the defensive backline analysis.

Runs the full pipeline on a clip: 
detection and tracking, pitch coordinates, metrics, fault rules, and overlay. 
Reads thresholds from configs/config.yaml and writes all results to outputs/.

Usage:
    python -m src.run --clip data/input/clip1.mp4
        OR
    python run.py --clip data/input/clip1.mp4 (from src/ directory)
"""
import os
import sys

sys.path.append(os.path.abspath(".."))
from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR
from detect import Detector

from overlay import render_video, annotate_features
from utils import create_unique_name, get_video_info
from board import build_board, clean_board, render_board_video, infer_defending_team, apply_sides

from processing import assign_teams

if __name__ == "__main__":
    in_path = INPUT_VIDEO_PATH
    out_dir = OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    
    # Feature detection and tracking
    detect_ft = Detector.features()
    ft_results = detect_ft.track(in_path)
    
    records = detect_ft.to_records(ft_results)
    records = assign_teams(records, in_path)
    
    # records = to_pitch_coordinates(records, in_path)
    # records = interpolate_tracks(records)
    # records = smooth_tracks(records)
    
    out_path = create_unique_name(os.path.join(out_dir, "sanitized_features.mp4"))
    render_video(in_path, out_path, records, layers=[annotate_features])\
    
    # # Landmark detection
    detect_lm = Detector.landmarks()
    lm_results = detect_lm.predict(in_path)
    keypoints = detect_lm.to_keypoints(lm_results, in_path)

    _, _, fps = get_video_info(in_path)
    rows, Hs = build_board(records, keypoints, fps)
    rows = clean_board(rows, fps)
    info = infer_defending_team(rows, fps)
    print("defending:", info)
    rows = apply_sides(rows, info)
    render_board_video(rows, create_unique_name(os.path.join(out_dir, "board.mp4")),
                   fps, n_frames=len(keypoints), info=info)
    