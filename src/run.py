"""Entry point for the defensive backline analysis.

Runs the pipeline on one clip and stops at the stage you ask for. Every stage is saved to
<output dir>/<clip name>/ as JSON, next to the videos, so you can inspect each one.

Usage (from the src/ directory):
    python run.py --raw             detection + tracking only (unprocessed boxes)
    python run.py --sanitize        + remove junk boxes
    python run.py --contextualize   + team assignment
    python run.py --project         + pitch landmarks, positions in meters
    python run.py --clean           + outliers removed, gaps filled, jitter smoothed
    python run.py --sides           + defending / attacking team, tactical board  (default)

    python run.py --clip path/to/clip.mp4 --out some/dir      override the clip / output folder

The first three need only the features model. The last three also run the landmark model,
so PITCH_POINTS in homography.py has to be filled in.
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(".."))

# CLI flag -> pipeline stage name
FEATURE_FLAGS = {"raw": "raw", "sanitize": "sanitize", "contextualize": "contextualize"}
BOARD_FLAGS = {"project": "projected", "clean": "cleaned", "sides": "contextualized"}

HELP = {
    "raw": "stop after detection + tracking",
    "sanitize": "stop after removing junk boxes",
    "contextualize": "stop after team assignment",
    "project": "also run landmarks and project to pitch meters, then stop",
    "clean": "also clean the board (outliers, gaps, smoothing), then stop",
    "sides": "everything: defending/attacking team and the tactical board (default)",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Defensive backline analysis: run the pipeline up to a stage.",
                                     allow_abbrev=False)
    stages = parser.add_mutually_exclusive_group()
    for flag in list(FEATURE_FLAGS) + list(BOARD_FLAGS):
        stages.add_argument(f"--{flag}", dest="stage", action="store_const", const=flag, help=HELP[flag])
    parser.add_argument("--clip", help="video to process (default: INPUT_VIDEO_PATH in configs/videos.py)")
    parser.add_argument("--out", help="output folder (default: OUTPUT_DIR in configs/videos.py)")
    args = parser.parse_args(argv)
    args.stage = args.stage or "sides"
    return args


def main(argv=None):
    args = parse_args(argv)

    # heavy imports after parsing, so --help and typos are instant
    from configs.videos import INPUT_VIDEO_PATH, OUTPUT_DIR
    from detect import Detector
    from overlay import render_video, annotate_features
    from pipeline import run_features, run_landmarks, run_board, get_fps
    from board import render_board_video
    from utils import create_unique_name

    in_path = args.clip or INPUT_VIDEO_PATH
    out_dir = args.out or OUTPUT_DIR
    if not os.path.isfile(in_path):
        sys.exit(f"clip not found: {in_path}")
    save_dir = os.path.join(out_dir, os.path.splitext(os.path.basename(in_path))[0])
    print(f"[run] clip: {in_path}\n[run] stage: --{args.stage}\n[run] saving to: {os.path.abspath(save_dir)}")

    # features: raw -> sanitize -> contextualize
    features_stop = FEATURE_FLAGS.get(args.stage, "contextualize")
    records = run_features(in_path, Detector.features(), features_stop, save_dir)

    video = create_unique_name(os.path.join(save_dir, "features.mp4"))
    render_video(in_path, video, records, layers=[annotate_features])
    print(f"[run] wrote {video}")

    if args.stage in FEATURE_FLAGS:
        return records

    # landmarks + board: project -> clean -> sides
    keypoints = run_landmarks(in_path, Detector.landmarks(), save_dir)
    fps = get_fps(in_path)
    rows, info, _ = run_board(records, keypoints, fps, BOARD_FLAGS[args.stage], save_dir)

    board_video = create_unique_name(os.path.join(save_dir, "board.mp4"))
    render_board_video(rows, board_video, fps, n_frames=len(keypoints), info=info)
    print(f"[run] wrote {board_video}")
    print(f"[run] board rows: {len(rows)} | defending/attacking: {info}")
    return rows


if __name__ == "__main__":
    main()